"""
Quant Factor Calculator
Implements the classic 4-factor zoo:
  1. Momentum   — 12-1 month, intermediate, short-term reversal
  2. Value      — PBR, PER, EV/EBITDA, Earnings Yield, Div Yield
  3. Quality    — ROE, ROA, Gross Profitability, Debt/Equity, Accruals
  4. Low-Vol    — Realized volatility, Beta, Idiosyncratic vol, Max drawdown

Each factor is computed as both a raw signal and a rank signal.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from loguru import logger

from feature_engineering.base import FeatureBase, FeatureMeta


class FactorCalculator(FeatureBase):
    """
    Compute canonical quant factors from price + fundamental data.

    Price factors are computed from OHLCV (always available).
    Fundamental factors require a 'fundamentals' dict passed at init
    or merged into the DataFrame (columns like f_pe_trailing, f_pb_ratio, etc.).

    Output prefixes:
        fac_mom_*   : Momentum factors
        fac_val_*   : Value factors
        fac_qual_*  : Quality factors
        fac_lvol_*  : Low-volatility factors
        fac_size_*  : Size factors
        fac_*_rank  : Cross-sectional rank (0-100) versions
    """

    GROUP = "factor"
    SUBGROUP = "multi_factor"
    MIN_PERIODS = 252

    def __init__(
        self,
        fundamentals_df: Optional[pd.DataFrame] = None,
        benchmark_returns: Optional[pd.Series] = None,
        verbose: bool = False,
    ):
        super().__init__(verbose=verbose)
        self.fundamentals = fundamentals_df
        self.benchmark_returns = benchmark_returns
        self._register_all()

    def _register_all(self):
        specs = [
            # Momentum
            ("fac_mom_12_1",       "momentum",    "12-1 month price momentum",             252),
            ("fac_mom_6_1",        "momentum",    "6-1 month price momentum",              126),
            ("fac_mom_1m",         "momentum",    "1-month short-term momentum",            21),
            ("fac_mom_reversal",   "momentum",    "1-week short-term reversal",              5),
            ("fac_mom_52w_high",   "momentum",    "Distance from 52-week high",            252),
            ("fac_mom_ts_12_1",    "momentum",    "Time-series (self) 12-1 momentum",      252),
            # Value
            ("fac_val_ep",         "value",       "Earnings yield (1/P/E)",                  1),
            ("fac_val_bp",         "value",       "Book-to-price (1/P/B)",                   1),
            ("fac_val_evebitda",   "value",       "EV/EBITDA inverse",                       1),
            ("fac_val_dy",         "value",       "Dividend yield",                          1),
            # Quality
            ("fac_qual_roe",       "quality",     "Return on equity",                        1),
            ("fac_qual_roa",       "quality",     "Return on assets",                        1),
            ("fac_qual_gp",        "quality",     "Gross profitability (Novy-Marx)",          1),
            ("fac_qual_dte",       "quality",     "Debt/Equity (low = better quality)",      1),
            ("fac_qual_current",   "quality",     "Current ratio (liquidity)",               1),
            ("fac_qual_accruals",  "quality",     "Accruals ratio (low = better quality)",   1),
            # Low-Vol
            ("fac_lvol_rvol_252",  "low_vol",     "252-day realized volatility",           252),
            ("fac_lvol_rvol_63",   "low_vol",     "63-day realized volatility",             63),
            ("fac_lvol_beta",      "low_vol",     "52-week beta vs SPY",                   252),
            ("fac_lvol_idio_vol",  "low_vol",     "Idiosyncratic volatility (CAPM resid)", 252),
            ("fac_lvol_max_dd_1y", "low_vol",     "Maximum drawdown 1-year",               252),
            ("fac_lvol_semi_std",  "low_vol",     "Semi-standard deviation (downside)",     63),
            # Size
            ("fac_size_log_mkt",   "size",        "Log market cap (proxy: price * vol)",     1),
        ]
        for name, subgroup, desc, lookback in specs:
            self.register(FeatureMeta(
                name=name, group=self.GROUP, subgroup=subgroup,
                description=desc, lookback_days=lookback,
            ))

    # ── Main Compute ──────────────────────────────────────────────────────────

    def _compute(self, df: pd.DataFrame) -> pd.DataFrame:
        df = self._ensure_sorted(df)
        df = self._momentum_factors(df)
        df = self._value_factors(df)
        df = self._quality_factors(df)
        df = self._lowvol_factors(df)
        df = self._size_factors(df)
        df = self._composite_scores(df)
        return df

    # ── 1. Momentum Factors ───────────────────────────────────────────────────

    def _momentum_factors(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df["close"]
        log_ret = np.log(close / close.shift(1))

        # ── 12-1 month (Jegadeesh-Titman) ────────────────────────────────────
        # Skip last 21 days (1 month), look back 252 days (12 months)
        ret_12m = close.shift(21) / close.shift(252) - 1
        df["fac_mom_12_1"] = ret_12m

        # ── 6-1 month ─────────────────────────────────────────────────────────
        df["fac_mom_6_1"] = close.shift(21) / close.shift(126) - 1

        # ── 1-month ───────────────────────────────────────────────────────────
        df["fac_mom_1m"] = close / close.shift(21) - 1

        # ── Short-term reversal (1-week) ──────────────────────────────────────
        df["fac_mom_reversal"] = -(close / close.shift(5) - 1)  # Negated = reversal

        # ── 52-week high momentum (George & Hwang 2004) ───────────────────────
        high_52w = close.rolling(252).max()
        df["fac_mom_52w_high"] = close / (high_52w + 1e-10)

        # ── Time-series momentum (sign of cumulative return) ──────────────────
        # Moskowitz, Ooi, Pedersen (2012)
        cum_ret_12_1 = close.shift(21) / close.shift(252) - 1
        df["fac_mom_ts_12_1"] = np.sign(cum_ret_12_1) * cum_ret_12_1.abs()

        # ── Residual momentum (risk-adjusted) ────────────────────────────────
        # 12-1 return adjusted for volatility
        rvol_12m = log_ret.rolling(252).std() * np.sqrt(252)
        df["fac_mom_sharpe_12_1"] = ret_12m / (rvol_12m + 1e-10)

        # ── Momentum consistency: fraction of positive months ─────────────────
        monthly_ret = close.resample("ME").last().pct_change() if hasattr(close.index, 'freq') else None
        if monthly_ret is not None:
            pass  # Only applicable after resampling

        # ── Momentum trend: is momentum accelerating? ─────────────────────────
        df["fac_mom_accel"] = df["fac_mom_1m"] - df["fac_mom_6_1"]

        return df

    # ── 2. Value Factors ──────────────────────────────────────────────────────

    def _value_factors(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Value factors from fundamentals.
        Looks for columns prefixed 'f_' (from merged fundamentals) or
        reads from self.fundamentals DataFrame.
        """
        # Helper: get fundamental column if available
        def _get(col: str) -> Optional[pd.Series]:
            key = f"f_{col}"
            if key in df.columns:
                return df[key].ffill()
            return None

        # ── Earnings Yield (E/P) ───────────────────────────────────────────────
        pe = _get("pe_trailing")
        if pe is not None:
            df["fac_val_ep"] = 1.0 / pe.where(pe > 0)
        else:
            df["fac_val_ep"] = np.nan

        # ── Book-to-Price (B/P) ────────────────────────────────────────────────
        pb = _get("pb_ratio")
        if pb is not None:
            df["fac_val_bp"] = 1.0 / pb.where(pb > 0)
        else:
            df["fac_val_bp"] = np.nan

        # ── EV/EBITDA inverse ─────────────────────────────────────────────────
        ev_ebitda = _get("ev_ebitda")
        if ev_ebitda is not None:
            df["fac_val_evebitda"] = 1.0 / ev_ebitda.where(ev_ebitda > 0)
        else:
            df["fac_val_evebitda"] = np.nan

        # ── Dividend Yield ────────────────────────────────────────────────────
        dy = _get("dividend_yield")
        df["fac_val_dy"] = dy if dy is not None else np.nan

        # ── Sales-to-Price ────────────────────────────────────────────────────
        ps = _get("ps_ratio")
        if ps is not None:
            df["fac_val_sp"] = 1.0 / ps.where(ps > 0)
        else:
            df["fac_val_sp"] = np.nan

        # ── Composite value score (equal-weight of available signals) ─────────
        val_cols = [c for c in ["fac_val_ep", "fac_val_bp", "fac_val_evebitda"] if c in df.columns]
        if val_cols:
            df["fac_val_composite"] = df[val_cols].rank(pct=True).mean(axis=1)

        return df

    # ── 3. Quality Factors ────────────────────────────────────────────────────

    def _quality_factors(self, df: pd.DataFrame) -> pd.DataFrame:
        def _get(col): return df[f"f_{col}"].ffill() if f"f_{col}" in df.columns else None

        # ── ROE ───────────────────────────────────────────────────────────────
        roe = _get("roe")
        df["fac_qual_roe"] = roe if roe is not None else np.nan

        # ── ROA ───────────────────────────────────────────────────────────────
        roa = _get("roa")
        df["fac_qual_roa"] = roa if roa is not None else np.nan

        # ── Gross Profitability (Novy-Marx 2013): Gross Profit / Assets ────────
        gm = _get("gross_margin")
        df["fac_qual_gp"] = gm if gm is not None else np.nan

        # ── Debt/Equity (low = higher quality) ────────────────────────────────
        dte = _get("debt_to_equity")
        if dte is not None:
            df["fac_qual_dte"] = -dte  # Negate: lower debt = better
        else:
            df["fac_qual_dte"] = np.nan

        # ── Current Ratio ─────────────────────────────────────────────────────
        cr = _get("current_ratio")
        df["fac_qual_current"] = cr if cr is not None else np.nan

        # ── Accruals (Sloan 1996) ─────────────────────────────────────────────
        # Proxy: Net margin - operating cash flow margin (if available)
        nm = _get("net_margin")
        df["fac_qual_accruals"] = -nm if nm is not None else np.nan  # Low accruals = better

        # ── Investment / Asset Growth (CMA factor) ─────────────────────────────
        # Proxy: total asset growth rate from balance sheet
        # (Negative = low investment = better quality in Fama-French 5F)
        df["fac_qual_low_investment"] = np.nan  # Requires multi-period balance sheets

        # ── Earnings Quality: low earnings variability ─────────────────────────
        if nm is not None:
            df["fac_qual_earnings_stability"] = -nm.rolling(4).std()  # More stable = better

        # ── Quality Composite ─────────────────────────────────────────────────
        qual_cols = [c for c in ["fac_qual_roe", "fac_qual_roa", "fac_qual_gp",
                                  "fac_qual_dte", "fac_qual_current"] if c in df.columns]
        if qual_cols:
            df["fac_qual_composite"] = df[qual_cols].rank(pct=True).mean(axis=1)

        return df

    # ── 4. Low-Volatility Factors ─────────────────────────────────────────────

    def _lowvol_factors(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df["close"]
        log_ret = np.log(close / close.shift(1))

        # ── Realized Volatility ───────────────────────────────────────────────
        rvol_252 = log_ret.rolling(252).std() * np.sqrt(252)
        rvol_63  = log_ret.rolling(63).std()  * np.sqrt(252)
        df["fac_lvol_rvol_252"] = rvol_252
        df["fac_lvol_rvol_63"]  = rvol_63

        # ── Beta vs benchmark (market) ─────────────────────────────────────────
        if self.benchmark_returns is not None:
            bench = self.benchmark_returns.reindex(df.index)
            cov   = log_ret.rolling(252).cov(bench)
            bvar  = bench.rolling(252).var()
            df["fac_lvol_beta"] = cov / (bvar + 1e-10)

            # Idiosyncratic volatility (CAPM residual)
            beta = df["fac_lvol_beta"].fillna(1.0)
            resid = log_ret - beta * bench.fillna(0)
            df["fac_lvol_idio_vol"] = resid.rolling(63).std() * np.sqrt(252)
        else:
            df["fac_lvol_beta"]     = np.nan
            df["fac_lvol_idio_vol"] = np.nan

        # ── Maximum Drawdown (1-year) ──────────────────────────────────────────
        def _max_dd(prices: pd.Series, window: int = 252) -> pd.Series:
            rolling_max = prices.rolling(window).max()
            drawdown    = prices / rolling_max - 1
            return drawdown.rolling(window).min()

        df["fac_lvol_max_dd_1y"] = _max_dd(close, 252)

        # ── Semi-standard deviation (downside risk, Sortino) ───────────────────
        neg_ret = log_ret.where(log_ret < 0, 0)
        df["fac_lvol_semi_std"] = neg_ret.rolling(63).std() * np.sqrt(252)

        # ── Value-at-Risk (historical 95th pctile) ────────────────────────────
        df["fac_lvol_var95_63d"] = log_ret.rolling(63).quantile(0.05)

        # ── Skewness / Tail Risk ───────────────────────────────────────────────
        df["fac_lvol_skew_63d"] = log_ret.rolling(63).skew()
        df["fac_lvol_kurt_63d"] = log_ret.rolling(63).kurt()

        # ── Low-Vol Composite (lower vol = better score) ───────────────────────
        lvol_cols = ["fac_lvol_rvol_252", "fac_lvol_rvol_63", "fac_lvol_semi_std"]
        df["fac_lvol_composite"] = -df[lvol_cols].rank(pct=True).mean(axis=1)

        return df

    # ── 5. Size Factor ────────────────────────────────────────────────────────

    def _size_factors(self, df: pd.DataFrame) -> pd.DataFrame:
        # Market cap proxy: close × volume (dollar volume as size proxy)
        # True market cap requires shares outstanding from fundamentals
        if "f_market_cap" in df.columns:
            mkt_cap = df["f_market_cap"].ffill()
            df["fac_size_log_mkt"] = np.log(mkt_cap.where(mkt_cap > 0) + 1)
        else:
            # Proxy: dollar volume (less accurate but always available)
            dv = df["close"] * df.get("volume", pd.Series(np.nan, index=df.index))
            df["fac_size_log_mkt"] = np.log(dv.rolling(20).mean().where(lambda x: x > 0) + 1)

        return df

    # ── 6. Composite Scores ───────────────────────────────────────────────────

    def _composite_scores(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fama-French inspired composite scores.
        Each composite = equal-weight of available sub-signals.
        """
        # ── 4-Factor composite (MOM + VAL + QUAL + LVOL) ──────────────────────
        composite_map = {
            "fac_mom_composite":  ["fac_mom_12_1", "fac_mom_6_1", "fac_mom_52w_high"],
            "fac_val_composite":  ["fac_val_ep", "fac_val_bp", "fac_val_evebitda"],
            "fac_qual_composite": ["fac_qual_roe", "fac_qual_roa", "fac_qual_gp"],
            "fac_lvol_composite": ["fac_lvol_rvol_252", "fac_lvol_rvol_63"],
        }
        for comp_col, sub_cols in composite_map.items():
            available = [c for c in sub_cols if c in df.columns and df[c].notna().any()]
            if available:
                df[comp_col] = df[available].rank(pct=True).mean(axis=1)

        # ── Quality-Momentum (QMom: high quality + high momentum) ─────────────
        if "fac_mom_composite" in df.columns and "fac_qual_composite" in df.columns:
            df["fac_quality_momentum"] = (
                df["fac_mom_composite"].rank(pct=True) +
                df["fac_qual_composite"].rank(pct=True)
            ) / 2

        return df
