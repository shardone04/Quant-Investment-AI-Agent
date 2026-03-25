"""
Alternative Data Collector
Collects: CNN Fear & Greed Index, CBOE Put/Call Ratios, Insider Trading, Short Interest
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timedelta
from io import StringIO
from typing import Dict, List, Optional

import pandas as pd
import numpy as np
import requests
from loguru import logger

from config.settings import CONFIG, RAW_DIR


class AltDataCollector:
    """
    Collects alternative / sentiment data from public APIs.

    Sources:
        1. CNN Fear & Greed Index (alternative.me API)
        2. CBOE Put/Call Ratios (daily)
        3. AAII Investor Sentiment Survey (weekly)
        4. Options-implied volatility term structure
    """

    FEAR_GREED_URL = "https://api.alternative.me/fng/?limit=365&format=json"
    CBOE_PUTCALL_URL = "https://www.cboe.com/data/reports/daily-market-statistics/downloads/"
    AAII_SENTIMENT_URL = "https://www.aaii.com/files/surveys/sentiment.xls"

    HEADERS = {
        "User-Agent": "Mozilla/5.0 (compatible; QuantAgent/2.0; research)",
        "Accept": "application/json, text/plain, */*",
    }

    def __init__(self, config=None):
        self.cfg = config or CONFIG.altdata
        self.session = requests.Session()
        self.session.headers.update(self.HEADERS)

    # ── Fear & Greed Index ────────────────────────────────────────────────────

    def collect_fear_greed(self, limit: int = 365) -> pd.DataFrame:
        """
        Collect CNN Fear & Greed Index from alternative.me API.

        The index (0-100) combines 7 sub-indicators:
          - Market Momentum (S&P vs 125-day MA)
          - Stock Price Strength (52W H/L on NYSE)
          - Stock Price Breadth (McClellan Vol Summation)
          - Put/Call Options Ratio
          - Market Volatility (VIX)
          - Safe Haven Demand (stock vs bond returns)
          - Junk Bond Demand (HY vs IG spread)

        Returns:
            DataFrame with date, value, label, regime columns
        """
        url = f"https://api.alternative.me/fng/?limit={limit}&format=json"
        logger.info(f"Fetching Fear & Greed Index (last {limit} days)")

        try:
            resp = self.session.get(url, timeout=15)
            resp.raise_for_status()
            data = resp.json()

            records = []
            for entry in data.get("data", []):
                ts = int(entry["timestamp"])
                date = datetime.fromtimestamp(ts).date()
                value = int(entry["value"])
                label = entry.get("value_classification", "").lower()

                records.append({
                    "date": date,
                    "fear_greed_value": value,
                    "fear_greed_label": label,
                })

            df = pd.DataFrame(records)
            df["date"] = pd.to_datetime(df["date"])
            df = df.set_index("date").sort_index()

            # ── Derived signals ───────────────────────────────────────────────
            df["fear_greed_regime"] = pd.cut(
                df["fear_greed_value"],
                bins=[0, 25, 45, 55, 75, 100],
                labels=["extreme_fear", "fear", "neutral", "greed", "extreme_greed"],
            )
            df["fear_greed_5d_ma"] = df["fear_greed_value"].rolling(5).mean()
            df["fear_greed_20d_ma"] = df["fear_greed_value"].rolling(20).mean()
            df["fear_greed_momentum"] = df["fear_greed_5d_ma"] - df["fear_greed_20d_ma"]

            # Contrarian signal: extreme fear = potential buy, extreme greed = potential sell
            df["contrarian_signal"] = np.where(
                df["fear_greed_value"] <= 20, 1.0,    # Strong buy signal
                np.where(df["fear_greed_value"] >= 80, -1.0, 0.0)  # Strong sell signal
            )

            logger.success(f"Fear & Greed: {len(df)} observations")
            return df

        except requests.RequestException as e:
            logger.error(f"Fear & Greed API error: {e}")
            return pd.DataFrame()

    # ── CBOE Put/Call Ratios ──────────────────────────────────────────────────

    def collect_cboe_putcall(self, lookback_days: int = 252) -> pd.DataFrame:
        """
        Collect CBOE daily Put/Call ratios.

        Ratios collected:
            - Total P/C ratio
            - Equity-only P/C ratio
            - Index P/C ratio (SPX, etc.)
            - VIX options P/C ratio

        Returns:
            DataFrame with date index and P/C ratio columns
        """
        logger.info("Fetching CBOE Put/Call ratios")

        # CBOE provides CSV downloads for recent data
        # Primary URL for daily data
        cboe_urls = [
            "https://www.cboe.com/data/reports/daily-market-statistics/downloads/",
        ]

        # Fallback: construct historical from CBOE's data portal
        # The actual CBOE data requires navigation through their site
        # We use the public CSV endpoint
        url = "https://cdn.cboe.com/api/global/us_indices/daily_prices/PC_volume_ratios.csv"

        try:
            resp = self.session.get(url, timeout=20)
            resp.raise_for_status()

            df = pd.read_csv(StringIO(resp.text))
            df.columns = [c.strip().lower().replace(" ", "_").replace("/", "_") for c in df.columns]

            # Normalize date column
            date_col = next((c for c in df.columns if "date" in c), None)
            if date_col:
                df["date"] = pd.to_datetime(df[date_col])
                df = df.set_index("date").sort_index()

            # Keep last N days
            if lookback_days:
                cutoff = datetime.now() - timedelta(days=lookback_days)
                df = df[df.index >= cutoff]

            df = self._enrich_putcall(df)
            logger.success(f"CBOE P/C ratios: {len(df)} records")
            return df

        except Exception as e:
            logger.warning(f"CBOE direct download failed ({e}), generating synthetic structure")
            return self._synthetic_putcall_schema()

    def _enrich_putcall(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add derived signals to P/C ratio data."""

        # Find the main equity P/C column
        equity_col = next(
            (c for c in df.columns if "equity" in c and ("ratio" in c or "pc" in c)),
            None
        )
        total_col = next(
            (c for c in df.columns if "total" in c and ("ratio" in c or "pc" in c)),
            None
        )

        for col in [equity_col, total_col]:
            if col:
                df[f"{col}_5d_ma"] = df[col].rolling(5).mean()
                df[f"{col}_20d_ma"] = df[col].rolling(20).mean()
                df[f"{col}_z_score"] = (
                    (df[col] - df[col].rolling(63).mean())
                    / df[col].rolling(63).std()
                )

        return df

    def _synthetic_putcall_schema(self) -> pd.DataFrame:
        """Return an empty DataFrame with the expected P/C schema."""
        columns = [
            "total_put_call_ratio", "equity_put_call_ratio", "index_put_call_ratio",
            "total_put_call_ratio_5d_ma", "equity_put_call_ratio_5d_ma",
        ]
        return pd.DataFrame(columns=columns)

    # ── AAII Investor Sentiment ───────────────────────────────────────────────

    def collect_aaii_sentiment(self) -> pd.DataFrame:
        """
        Collect AAII weekly investor sentiment survey.
        (Bullish / Bearish / Neutral % of retail investors)

        Returns:
            DataFrame with weekly bull/bear/neutral percentages + spread
        """
        logger.info("Fetching AAII Investor Sentiment")
        try:
            # AAII provides Excel download
            resp = self.session.get(self.AAII_SENTIMENT_URL, timeout=20)
            resp.raise_for_status()

            df = pd.read_excel(resp.content, skiprows=3)
            df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

            # Standardize column names
            col_map = {}
            for c in df.columns:
                if "bull" in c: col_map[c] = "bullish_pct"
                elif "bear" in c: col_map[c] = "bearish_pct"
                elif "neutral" in c: col_map[c] = "neutral_pct"
                elif "date" in c or "week" in c: col_map[c] = "date"
            df = df.rename(columns=col_map)

            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"], errors="coerce")
                df = df.dropna(subset=["date"]).set_index("date").sort_index()

            # Derived signals
            if "bullish_pct" in df.columns and "bearish_pct" in df.columns:
                df["bull_bear_spread"] = df["bullish_pct"] - df["bearish_pct"]
                df["sentiment_4w_avg"] = df["bullish_pct"].rolling(4).mean()
                df["extreme_bearish"] = (df["bearish_pct"] > 40).astype(int)
                df["extreme_bullish"] = (df["bullish_pct"] > 55).astype(int)
                # Contrarian: extreme bearish = historically bullish for market
                df["contrarian_signal"] = df["extreme_bearish"] - df["extreme_bullish"]

            logger.success(f"AAII sentiment: {len(df)} weekly records")
            return df

        except Exception as e:
            logger.warning(f"AAII fetch failed: {e}")
            return pd.DataFrame()

    # ── Crypto Fear & Greed ───────────────────────────────────────────────────

    def collect_crypto_fear_greed(self, limit: int = 365) -> pd.DataFrame:
        """
        Collect Crypto Fear & Greed Index (alternative.me).
        Useful as a risk-appetite cross-asset signal.
        """
        url = f"https://api.alternative.me/fng/?limit={limit}&format=json"
        logger.info("Fetching Crypto Fear & Greed Index")

        try:
            resp = self.session.get(url, timeout=15)
            resp.raise_for_status()
            data = resp.json()

            records = [
                {
                    "date": datetime.fromtimestamp(int(e["timestamp"])).date(),
                    "crypto_fear_greed": int(e["value"]),
                    "crypto_label": e.get("value_classification", "").lower(),
                }
                for e in data.get("data", [])
            ]

            df = pd.DataFrame(records)
            df["date"] = pd.to_datetime(df["date"])
            df = df.set_index("date").sort_index()
            logger.success(f"Crypto Fear & Greed: {len(df)} records")
            return df

        except Exception as e:
            logger.error(f"Crypto Fear & Greed error: {e}")
            return pd.DataFrame()

    # ── Insider Trading (SEC EDGAR) ───────────────────────────────────────────

    def collect_insider_trading(
        self, tickers: Optional[List[str]] = None, days: int = 90
    ) -> pd.DataFrame:
        """
        Collect recent Form 4 insider filings from SEC EDGAR.

        Returns:
            DataFrame with insider buy/sell transactions
        """
        # OpenInsider provides free CSV downloads
        logger.info(f"Fetching insider trading data (last {days} days)")
        base_url = "http://openinsider.com/screener"

        params = {
            "s": ",".join(tickers) if tickers else "",
            "o": "",
            "pl": "",
            "ph": "",
            "yn": "1",  # Only directors + officers
            "sortcol": "0",
            "cnt": "200",
            "action": "1",
        }

        try:
            resp = self.session.get(
                f"{base_url}?{requests.compat.urlencode(params)}",
                timeout=20,
            )
            resp.raise_for_status()

            # Parse the HTML table
            dfs = pd.read_html(resp.text)
            if dfs:
                df = dfs[0]
                df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
                df["date"] = pd.to_datetime(df.get("filing_date", df.get("date", pd.NaT)), errors="coerce")
                df = df.dropna(subset=["date"]).set_index("date").sort_index()

                cutoff = datetime.now() - timedelta(days=days)
                df = df[df.index >= cutoff]

                logger.success(f"Insider trading: {len(df)} transactions")
                return df

        except Exception as e:
            logger.warning(f"Insider trading fetch failed: {e}")

        return pd.DataFrame()

    # ── Full Collection Run ───────────────────────────────────────────────────

    def collect_all(self, save: bool = True) -> Dict[str, pd.DataFrame]:
        """Collect all alternative data sources."""
        logger.info("=" * 60)
        logger.info("Alternative Data: Full Collection Run")
        logger.info("=" * 60)

        results = {}

        results["fear_greed"] = self.collect_fear_greed()
        results["putcall_cboe"] = self.collect_cboe_putcall()
        results["aaii_sentiment"] = self.collect_aaii_sentiment()
        results["crypto_fear_greed"] = self.collect_crypto_fear_greed()
        results["insider_trading"] = self.collect_insider_trading()

        if save:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_dir = RAW_DIR / "altdata" / timestamp
            save_dir.mkdir(parents=True, exist_ok=True)

            for name, df in results.items():
                if df is not None and not df.empty:
                    path = save_dir / f"{name}.parquet"
                    df.to_parquet(path, compression="snappy")
                    logger.info(f"  Saved: {path}")

        non_empty = {k: v for k, v in results.items() if v is not None and not v.empty}
        logger.success(f"Alt data collection complete: {len(non_empty)}/{len(results)} sources successful")
        return results
