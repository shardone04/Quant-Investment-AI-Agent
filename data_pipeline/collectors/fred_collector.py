"""
FRED (Federal Reserve Economic Data) Collector
Collects macro indicators: rates, inflation, employment, credit spreads, etc.
"""
from __future__ import annotations

from datetime import datetime, date
from typing import Dict, List, Optional

import pandas as pd
import numpy as np
from fredapi import Fred
from loguru import logger

from config.settings import CONFIG, FRED_API_KEY, RAW_DIR


class FREDCollector:
    """
    Pulls macroeconomic time series from FRED.

    Collected Series (see config/settings.py for full list):
        - DFF: Fed Funds Rate
        - DGS10, DGS2: Treasury yields + spread
        - CPIAUCSL, CPILFESL: Headline & core CPI
        - UNRATE: Unemployment
        - BAMLH0A0HYM2: HY Credit Spread
        - M2SL: Money supply
        - VIXCLS: VIX
        ... and more
    """

    def __init__(self, api_key: str = None, config=None):
        self.cfg = config or CONFIG.fred
        self.api_key = api_key or FRED_API_KEY
        self._fred: Optional[Fred] = None

    # ── Connection ────────────────────────────────────────────────────────────

    def _get_client(self) -> Fred:
        if self._fred is None:
            self._fred = Fred(api_key=self.api_key)
        return self._fred

    # ── Single Series ─────────────────────────────────────────────────────────

    def fetch_series(
        self,
        series_id: str,
        start: Optional[str] = None,
        end: Optional[str] = None,
        frequency: Optional[str] = None,
    ) -> pd.Series:
        """
        Fetch a single FRED series.

        Args:
            series_id: FRED series ID (e.g. 'DFF', 'CPIAUCSL')
            start: Start date 'YYYY-MM-DD'
            end: End date 'YYYY-MM-DD'
            frequency: 'd', 'w', 'm', 'q', 'a' (None = native)

        Returns:
            pd.Series with DatetimeIndex
        """
        fred = self._get_client()
        start = start or self.cfg.observation_start
        end = end or datetime.today().strftime("%Y-%m-%d")

        try:
            valid_freq = {'d','w','m','q','a'}
            freq = (frequency or self.cfg.frequency)
            kwargs = dict(
                observation_start=start,
                observation_end=end,
            )
            if freq in valid_freq:
                kwargs['frequency'] = freq
            series = fred.get_series(series_id, **kwargs)

            series.name = series_id
            series.index = pd.to_datetime(series.index)
            logger.debug(f"  ✓ {series_id}: {len(series)} observations")
            return series
        except Exception as e:
            logger.error(f"  ✗ FRED {series_id}: {e}")
            return pd.Series(name=series_id, dtype=float)

    # ── All Series ────────────────────────────────────────────────────────────

    def collect_all_series(
        self,
        series_ids: Optional[Dict[str, str]] = None,
        start: Optional[str] = None,
        resample_to: Optional[str] = "B",  # Business day frequency
    ) -> pd.DataFrame:
        """
        Collect all configured FRED series into a single aligned DataFrame.

        Args:
            series_ids: {series_id: label} dict (defaults to config)
            resample_to: Resample to this frequency ('B'=business day, 'W', 'M', 'Q')

        Returns:
            DataFrame: date × [series_id columns], forward-filled
        """
        series_ids = series_ids or self.cfg.series_ids
        logger.info(f"Collecting {len(series_ids)} FRED series")

        data = {}
        for sid, label in series_ids.items():
            s = self.fetch_series(sid, start=start)
            if not s.empty:
                data[sid] = s

        if not data:
            logger.error("No FRED data collected!")
            return pd.DataFrame()

        # ── Align to common index ─────────────────────────────────────────────
        df = pd.DataFrame(data)
        df.index = pd.to_datetime(df.index)
        df = df.sort_index()

        if resample_to:
            df = df.resample(resample_to).last()  # Last value in period
            df = df.ffill()  # Forward-fill sparse macro data

        # ── Derived Features ──────────────────────────────────────────────────
        df = self._add_derived_features(df)

        logger.success(f"FRED collection complete: {df.shape}")
        return df

    # ── Derived Macro Features ────────────────────────────────────────────────

    def _add_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute derived macro signals from raw series."""

        # Yield curve
        if "DGS10" in df and "DGS2" in df:
            df["yield_curve_10_2"] = df["DGS10"] - df["DGS2"]
            df["yield_curve_inverted"] = (df["yield_curve_10_2"] < 0).astype(int)

        # Real rates
        if "DGS10" in df and "T10YIE" in df:
            df["real_10y_yield"] = df["DGS10"] - df["T10YIE"]

        # Inflation MoM / YoY
        if "CPIAUCSL" in df:
            df["cpi_mom"] = df["CPIAUCSL"].pct_change() * 100
            df["cpi_yoy"] = df["CPIAUCSL"].pct_change(252) * 100  # ~1yr business days

        # Credit spread widening
        if "BAMLH0A0HYM2" in df:
            df["hy_spread_chg_20d"] = df["BAMLH0A0HYM2"].diff(20)
            df["hy_spread_z"] = (
                (df["BAMLH0A0HYM2"] - df["BAMLH0A0HYM2"].rolling(252).mean())
                / df["BAMLH0A0HYM2"].rolling(252).std()
            )

        # VIX regime
        if "VIXCLS" in df:
            df["vix_regime"] = pd.cut(
                df["VIXCLS"],
                bins=[0, 15, 20, 30, 40, 100],
                labels=["low", "normal", "elevated", "high", "extreme"],
            )
            df["vix_30d_chg"] = df["VIXCLS"].pct_change(30) * 100

        # M2 growth (liquidity proxy)
        if "M2SL" in df:
            df["m2_yoy_growth"] = df["M2SL"].pct_change(12) * 100  # monthly series

        # Recession signal: inverted yield + high spreads + rising unemployment
        try:
            recession_score = pd.Series(0, index=df.index)
            if "yield_curve_inverted" in df:
                recession_score += df["yield_curve_inverted"]
            if "UNRATE" in df:
                unrate_rising = (df["UNRATE"].diff(3) > 0.3).astype(int)
                recession_score += unrate_rising
            if "hy_spread_chg_20d" in df:
                spreads_widening = (df["hy_spread_chg_20d"] > 50).astype(int)
                recession_score += spreads_widening
            df["recession_risk_score"] = recession_score
        except Exception:
            pass  # derived features are optional; raw series remain intact

        logger.debug(f"Derived features added: {[c for c in df.columns if c not in self.cfg.series_ids]}")
        return df

    # ── Series Metadata ───────────────────────────────────────────────────────

    def get_series_info(self, series_id: str) -> Dict:
        """Fetch FRED series metadata."""
        try:
            fred = self._get_client()
            info = fred.get_series_info(series_id)
            return info.to_dict()
        except Exception as e:
            logger.warning(f"Could not fetch info for {series_id}: {e}")
            return {}

    # ── Full Collection Run ───────────────────────────────────────────────────

    def collect_all(self, save: bool = True) -> pd.DataFrame:
        """Collect all series and optionally save to disk."""
        logger.info("=" * 60)
        logger.info("FRED: Full Collection Run")
        logger.info("=" * 60)

        df = self.collect_all_series()

        if save and not df.empty:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_dir = RAW_DIR / "fred" / timestamp
            save_dir.mkdir(parents=True, exist_ok=True)
            path = save_dir / "macro_data.parquet"
            df.to_parquet(path, compression="snappy")
            logger.info(f"Saved FRED data → {path}")

            # Also save as CSV for human inspection
            df.to_csv(save_dir / "macro_data.csv")

        return df
