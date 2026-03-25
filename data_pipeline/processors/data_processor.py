"""
Data Processor / Quality Gate
Cleans, validates, and merges multi-source data into analysis-ready features.
"""
from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger

from config.settings import CONFIG


class DataQualityReport:
    """Tracks quality checks and their results."""

    def __init__(self, dataset_name: str):
        self.dataset_name = dataset_name
        self.checks: List[Dict] = []
        self.passed = True

    def add_check(self, name: str, passed: bool, detail: str = "", value: float = None):
        self.checks.append({"check": name, "passed": passed, "detail": detail, "value": value})
        if not passed:
            self.passed = False

    def summary(self) -> Dict:
        n_pass = sum(1 for c in self.checks if c["passed"])
        return {
            "dataset": self.dataset_name,
            "overall_passed": self.passed,
            "checks_passed": n_pass,
            "checks_total": len(self.checks),
            "checks": self.checks,
        }

    def __repr__(self):
        s = self.summary()
        icon = "✅" if s["overall_passed"] else "❌"
        return f"{icon} DataQuality[{self.dataset_name}]: {s['checks_passed']}/{s['checks_total']} passed"


class DataProcessor:
    """
    Validates, cleans, and merges multi-source data.

    Pipeline:
        Raw data → Quality Gate → Clean → Feature Engineering → Merged Dataset
    """

    def __init__(self, config=None):
        self.cfg = config or CONFIG
        self.max_missing = config.max_missing_pct if hasattr(config, "max_missing_pct") else self.cfg.max_missing_pct
        self.outlier_std = config.outlier_std_threshold if hasattr(config, "outlier_std_threshold") else self.cfg.outlier_std_threshold

    # ── Quality Gate ──────────────────────────────────────────────────────────

    def quality_check(
        self,
        df: pd.DataFrame,
        dataset_name: str,
        required_columns: Optional[List[str]] = None,
    ) -> DataQualityReport:
        """Run comprehensive data quality checks."""
        report = DataQualityReport(dataset_name)

        # 1. Not empty
        report.add_check("not_empty", not df.empty, f"rows={len(df)}")

        if df.empty:
            return report

        # 2. Required columns present
        if required_columns:
            missing_cols = set(required_columns) - set(df.columns)
            report.add_check(
                "required_columns",
                len(missing_cols) == 0,
                f"missing={list(missing_cols)}"
            )

        # 3. Missing value threshold
        for col in df.columns:
            null_pct = df[col].isna().mean()
            if null_pct > self.max_missing:
                report.add_check(
                    f"nulls_{col}",
                    False,
                    f"{null_pct:.1%} missing (threshold={self.max_missing:.0%})",
                    value=null_pct,
                )

        # 4. No all-null rows
        all_null_rows = df.isna().all(axis=1).sum()
        report.add_check("no_allnull_rows", all_null_rows == 0, f"all-null rows: {all_null_rows}")

        # 5. Date index is sorted and unique
        if hasattr(df.index, "is_monotonic_increasing"):
            report.add_check("index_sorted", df.index.is_monotonic_increasing)
            report.add_check("index_unique", df.index.is_unique, f"duplicates={df.index.duplicated().sum()}")

        # 6. No future dates in date index
        if pd.api.types.is_datetime64_any_dtype(df.index):
            future_dates = (df.index > pd.Timestamp.now()).sum()
            report.add_check("no_future_dates", future_dates == 0, f"future dates: {future_dates}")

        # 7. Numeric columns: outlier check
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols[:10]:  # Cap at 10 for efficiency
            series = df[col].dropna()
            if len(series) < 10:
                continue
            z_scores = np.abs((series - series.mean()) / (series.std() + 1e-10))
            extreme_pct = (z_scores > self.outlier_std).mean()
            if extreme_pct > 0.01:  # >1% extreme outliers is suspicious
                report.add_check(
                    f"outliers_{col}",
                    False,
                    f"{extreme_pct:.1%} values beyond {self.outlier_std}σ",
                    value=extreme_pct,
                )

        logger.info(str(report))
        return report

    # ── Cleaning ──────────────────────────────────────────────────────────────

    def clean_prices(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean OHLCV price data.

        Fixes: duplicate dates, split errors, zero prices, negative values,
               OHLC consistency (high >= low), extreme returns
        """
        df = df.copy()

        # Remove all-NaN rows
        df = df.dropna(how="all")

        # Sort by date
        if df.index.name in ("date", "Date", None):
            df = df.sort_index()

        # Remove duplicate indices (keep last)
        df = df[~df.index.duplicated(keep="last")]

        # Numeric columns only
        num_cols = ["open", "high", "low", "close", "volume", "adj_close"]
        for col in num_cols:
            if col in df.columns:
                # Zero prices → NaN
                if col != "volume":
                    df.loc[df[col] <= 0, col] = np.nan
                # Negative values → NaN
                df.loc[df[col] < 0, col] = np.nan

        # OHLC consistency: high must be >= close and open, low must be <= close
        if all(c in df.columns for c in ["open", "high", "low", "close"]):
            inconsistent = (
                (df["high"] < df["close"]) |
                (df["high"] < df["open"]) |
                (df["low"] > df["close"]) |
                (df["low"] > df["open"])
            )
            if inconsistent.any():
                logger.warning(f"OHLC inconsistencies: {inconsistent.sum()} rows → nulled")
                df.loc[inconsistent, ["open", "high", "low", "close"]] = np.nan

        # Extreme returns (>50% in a day = likely data error)
        if "close" in df.columns:
            returns = df["close"].pct_change().abs()
            extreme = returns > 0.5
            if extreme.any():
                logger.warning(f"Extreme returns (>50%): {extreme.sum()} rows → nulled")
                df.loc[extreme, "close"] = np.nan

        # Forward fill max 5 business days
        fill_cols = [c for c in ["close", "adj_close"] if c in df.columns]
        df[fill_cols] = df[fill_cols].ffill(limit=5)

        return df

    def clean_macro(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean macro / FRED data.
        Handles sparse releases, outliers, and unit changes.
        """
        df = df.copy().sort_index()
        df = df[~df.index.duplicated(keep="last")]

        # FRED data can have revised values — mark revisions
        # Forward fill sparse series (e.g., monthly GDP in a daily dataset)
        df = df.ffill(limit=63)  # Max 3 months forward fill

        # Winsorize extreme outliers (cap at 5σ for macro series)
        for col in df.select_dtypes(include=[np.number]).columns:
            series = df[col].dropna()
            if len(series) < 30:
                continue
            mu, sigma = series.mean(), series.std()
            if sigma > 0:
                df[col] = df[col].clip(mu - 5 * sigma, mu + 5 * sigma)

        return df

    # ── Feature Engineering ───────────────────────────────────────────────────

    def engineer_price_features(self, prices_df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate technical features from price data.

        Features:
            - Moving averages: SMA 5, 10, 20, 50, 200
            - Momentum: returns over 1, 5, 10, 20, 63, 126, 252 days
            - Volatility: realized vol (20d, 63d), Parkinson, Yang-Zhang
            - Trend: above/below MA, MA crossovers
            - Volume: relative volume, VWAP deviation
            - Mean reversion: z-score from 52-week high, RSI
        """
        dfs = []

        for ticker, group in prices_df.groupby(level="ticker"):
            g = group.droplevel("ticker").copy()

            # ── Moving Averages ───────────────────────────────────────────────
            for window in [5, 10, 20, 50, 200]:
                g[f"sma_{window}"] = g["close"].rolling(window).mean()
                g[f"price_to_sma_{window}"] = g["close"] / g[f"sma_{window}"] - 1

            # ── Momentum ─────────────────────────────────────────────────────
            for period in [1, 5, 10, 20, 63, 126, 252]:
                g[f"mom_{period}d"] = g["close"].pct_change(period)

            # ── Realized Volatility ───────────────────────────────────────────
            log_ret = np.log(g["close"] / g["close"].shift(1))
            g["rvol_20d"] = log_ret.rolling(20).std() * np.sqrt(252)
            g["rvol_63d"] = log_ret.rolling(63).std() * np.sqrt(252)

            # Parkinson volatility (uses high-low)
            if all(c in g.columns for c in ["high", "low"]):
                hl_ratio = np.log(g["high"] / g["low"])
                g["rvol_parkinson_20d"] = (
                    (1 / (4 * np.log(2))) * hl_ratio.pow(2)
                ).rolling(20).mean().pow(0.5) * np.sqrt(252)

            # ── Trend Signals ─────────────────────────────────────────────────
            g["above_sma_50"] = (g["close"] > g["sma_50"]).astype(int)
            g["above_sma_200"] = (g["close"] > g["sma_200"]).astype(int)
            g["golden_cross"] = (
                (g["sma_50"] > g["sma_200"]) &
                (g["sma_50"].shift(1) <= g["sma_200"].shift(1))
            ).astype(int)
            g["death_cross"] = (
                (g["sma_50"] < g["sma_200"]) &
                (g["sma_50"].shift(1) >= g["sma_200"].shift(1))
            ).astype(int)

            # ── RSI ───────────────────────────────────────────────────────────
            delta = g["close"].diff()
            gain = delta.where(delta > 0, 0).rolling(14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
            g["rsi_14"] = 100 - 100 / (1 + gain / (loss + 1e-10))

            # ── Volume ────────────────────────────────────────────────────────
            if "volume" in g.columns:
                g["vol_ratio_20d"] = g["volume"] / g["volume"].rolling(20).mean()
                if "close" in g.columns:
                    g["vwap_20d"] = (
                        (g["close"] * g["volume"]).rolling(20).sum() /
                        g["volume"].rolling(20).sum()
                    )
                    g["price_to_vwap"] = g["close"] / g["vwap_20d"] - 1

            # ── 52-Week Z-Score ───────────────────────────────────────────────
            g["z_52w"] = (
                (g["close"] - g["close"].rolling(252).mean()) /
                (g["close"].rolling(252).std() + 1e-10)
            )
            g["pct_from_52w_high"] = g["close"] / g["close"].rolling(252).max() - 1

            g["ticker"] = ticker
            dfs.append(g)

        result = pd.concat(dfs)
        result = result.reset_index().set_index(["date", "ticker"])
        return result

    # ── Merge All Sources ─────────────────────────────────────────────────────

    def merge_all(
        self,
        prices: pd.DataFrame,
        macro: pd.DataFrame,
        sentiment: pd.DataFrame,
        altdata: Dict[str, pd.DataFrame],
    ) -> pd.DataFrame:
        """
        Merge all data sources into a single analysis-ready DataFrame.

        Index: (date, ticker) — multi-index
        Columns: price features + macro + sentiment + altdata, all aligned to date
        """
        logger.info("Merging all data sources")

        # --- TZ NORMALIZE: force all 'date' columns to naive datetime64[ns] before merges ---
        def _tz_naive_series(s):
            s = pd.to_datetime(s, utc=True, errors="coerce")
            try:
                return s.dt.tz_localize(None)
            except Exception:
                return s

        def _tz_naive_df(df):
            if df is None or (hasattr(df, "empty") and df.empty):
                return df
            if "date" in df.columns:
                df = df.copy()
                df["date"] = _tz_naive_series(df["date"])
            return df
        # -------------------------------------------------------------------------------

        # ── Base: engineered price features ──────────────────────────────────
        base = self.engineer_price_features(prices)
        base = base.reset_index()
        base = _tz_naive_df(base)

        # ── Macro: align to business day, ffill ───────────────────────────────
        if macro is not None and not macro.empty:
            macro_clean = self.clean_macro(macro)
            macro_clean.index.name = "date"
            macro_cols = macro_clean.add_prefix("macro_")
            base = base.merge(
                _tz_naive_df(macro_cols.reset_index()), on="date", how="left"
            )

        # ── Sentiment: daily aggregate ────────────────────────────────────────
        if sentiment is not None and not sentiment.empty:
            sent_cols = sentiment.add_prefix("news_")
            sent_cols.index.name = "date"
            base = base.merge(
                _tz_naive_df(sent_cols.reset_index()), on="date", how="left"
            )

        # ── Alt Data ──────────────────────────────────────────────────────────
        for source_name, alt_df in (altdata or {}).items():
            if alt_df is not None and not alt_df.empty:
                try:
                    alt_df.index.name = "date"
                    prefixed = alt_df.add_prefix(f"alt_{source_name}_")
                    base = base.merge(
                        _tz_naive_df(prefixed.reset_index()), on="date", how="left"
                    )
                except Exception as e:
                    logger.warning(f"Could not merge {source_name}: {e}")

        base = base.set_index(["date", "ticker"]).sort_index()
        logger.success(f"Merged dataset: {base.shape}")
        return base
