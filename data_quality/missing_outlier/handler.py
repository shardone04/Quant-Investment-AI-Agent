"""
Missing Data & Outlier Handler
==============================
Detects, diagnoses, and remediates data quality issues in financial time series.

Missing Data Strategies:
  - Forward fill (appropriate for prices during holidays)
  - Linear interpolation (appropriate for macro series)
  - Rolling median imputation (robust to outliers)
  - KNN / MICE model-based imputation (heavy, optional)
  - Column-wise / row-wise drop thresholds

Outlier Detection Methods:
  1. Z-score  (μ ± n·σ) — fast, sensitive to distribution
  2. IQR      (1.5× / 3× fence) — robust, standard box-plot
  3. MAD      (Median Absolute Deviation) — very robust
  4. Isolation Forest — multivariate, captures joint outliers
  5. Price-specific: OHLC consistency, zero/neg prices, extreme returns
  6. Volume-specific: zero volume on trading days, extreme volume spikes

Remediation:
  - Clip to bounds (winsorize)
  - Replace with rolling median
  - Flag and keep (for downstream decision)
  - Drop row
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger

from data_quality.base import (
    QualityCheckerBase, QualityReport, QualityIssue,
    IssueType, CheckSeverity, RemediationAction,
)


# ─────────────────────────────────────────────────────────────────────────────
# Missing Data Handler
# ─────────────────────────────────────────────────────────────────────────────

class MissingDataHandler(QualityCheckerBase):
    """
    Comprehensive missing data detection and remediation.

    Per-column strategies are configurable. Defaults are sensible
    for financial OHLCV + fundamental data.
    """

    CHECKER_NAME = "missing_data"

    # Default fill strategy per column type
    COLUMN_STRATEGIES: Dict[str, str] = {
        # Price data: forward fill (prices don't change over weekends)
        "open":      "ffill_5",
        "high":      "ffill_5",
        "low":       "ffill_5",
        "close":     "ffill_5",
        "adj_close": "ffill_5",
        "volume":    "zero",          # No volume on non-trading days

        # Returns: derived from close, should not be filled
        "returns_1d":  "zero",
        "log_returns": "zero",

        # Macro: quarterly/monthly releases, heavy forward fill OK
        "gdp":       "ffill_63",
        "unrate":    "ffill_21",
        "cpiaucsl":  "ffill_21",

        # Fundamentals: annual/quarterly, long forward fill
        "pe_trailing":  "ffill_252",
        "pb_ratio":     "ffill_252",
        "ev_ebitda":    "ffill_252",
        "roe":          "ffill_252",
        "debt_to_equity":"ffill_252",

        # Default for unspecified columns
        "__default__": "ffill_5",
    }

    def __init__(
        self,
        column_strategies: Optional[Dict[str, str]] = None,
        max_ffill_days: int = 5,
        max_null_pct_row: float = 0.80,    # Drop row if >80% columns null
        max_null_pct_col: float = 0.40,    # Drop column if >40% rows null
        report_only: bool = False,          # True = detect only, don't fix
        strict: bool = False,
    ):
        super().__init__(strict=strict)
        self.strategies = {**self.COLUMN_STRATEGIES, **(column_strategies or {})}
        self.max_ffill_days   = max_ffill_days
        self.max_null_pct_row = max_null_pct_row
        self.max_null_pct_col = max_null_pct_col
        self.report_only      = report_only

    def check(self, df: pd.DataFrame, report: QualityReport) -> pd.DataFrame:
        """Run missing data checks and apply remediation."""
        if df.empty:
            return df

        df = df.copy()
        report.n_nulls_before = int(df.isna().sum().sum())
        report.checks_run += 4

        # Step 1: Drop all-null columns
        df = self._handle_allnull_columns(df, report)

        # Step 2: Drop rows with excessive nulls
        df = self._handle_allnull_rows(df, report)

        # Step 3: Detect stale data
        self._detect_stale_data(df, report)

        # Step 4: Apply fill strategies per column
        if not self.report_only:
            df = self._apply_fill_strategies(df, report)

        report.n_nulls_after = int(df.isna().sum().sum())
        null_reduction = report.n_nulls_before - report.n_nulls_after
        logger.info(
            f"Missing data: {report.n_nulls_before:,} → {report.n_nulls_after:,} nulls "
            f"({null_reduction:,} filled)"
        )
        return df

    def _handle_allnull_columns(
        self, df: pd.DataFrame, report: QualityReport
    ) -> pd.DataFrame:
        null_pct = df.isna().mean()
        to_drop  = null_pct[null_pct >= self.max_null_pct_col].index.tolist()
        # Never drop core price columns
        protected = {"close", "high", "low", "open", "volume", "ticker", "date"}
        to_drop   = [c for c in to_drop if c not in protected]

        if to_drop:
            logger.warning(f"Dropping {len(to_drop)} high-null columns: {to_drop[:10]}")
            for col in to_drop:
                report.add_issue(QualityIssue(
                    issue_id=self._make_id(IssueType.ALL_NULL_COL, col),
                    issue_type=IssueType.ALL_NULL_COL,
                    severity=CheckSeverity.WARNING,
                    dataset=report.dataset_name,
                    column=col,
                    ticker=None,
                    date_range=None,
                    n_affected=int(df[col].isna().sum()),
                    description=f"Column '{col}' is {null_pct[col]:.0%} null — dropped",
                    action_taken=RemediationAction.DROP_COLUMN,
                    metadata={"null_pct": float(null_pct[col])},
                ))
            df = df.drop(columns=to_drop)
            report.checks_failed += 1
        else:
            report.checks_passed += 1

        return df

    def _handle_allnull_rows(
        self, df: pd.DataFrame, report: QualityReport
    ) -> pd.DataFrame:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) == 0:
            report.checks_passed += 1
            return df

        null_row_pct = df[numeric_cols].isna().mean(axis=1)
        to_drop      = null_row_pct[null_row_pct >= self.max_null_pct_row].index

        if len(to_drop) > 0:
            report.add_issue(QualityIssue(
                issue_id=self._make_id(IssueType.NULL_VALUE),
                issue_type=IssueType.NULL_VALUE,
                severity=CheckSeverity.WARNING,
                dataset=report.dataset_name,
                column=None,
                ticker=None,
                date_range=None,
                n_affected=len(to_drop),
                description=f"Dropped {len(to_drop)} rows with >{self.max_null_pct_row:.0%} null columns",
                action_taken=RemediationAction.DROP_ROW,
            ))
            df = df.drop(index=to_drop)
            report.n_rows_dropped += len(to_drop)
            report.checks_failed += 1
        else:
            report.checks_passed += 1

        return df

    def _detect_stale_data(self, df: pd.DataFrame, report: QualityReport):
        """Detect repeated identical values (stale feed indicator)."""
        for col in ["close", "volume"]:
            if col not in df.columns:
                continue

            series = df[col]
            # Count consecutive identical values
            unchanged = (series == series.shift(1))
            runs = unchanged.rolling(5).sum()
            stale_count = (runs >= 4).sum()

            if stale_count > 0:
                report.add_issue(QualityIssue(
                    issue_id=self._make_id(IssueType.STALE_DATA, col),
                    issue_type=IssueType.STALE_DATA,
                    severity=CheckSeverity.WARNING,
                    dataset=report.dataset_name,
                    column=col,
                    ticker=None,
                    date_range=None,
                    n_affected=int(stale_count),
                    description=f"Column '{col}': {stale_count} instances of 5+ consecutive identical values",
                    action_taken=RemediationAction.FLAG_ONLY,
                ))

        report.checks_passed += 1

    def _apply_fill_strategies(
        self, df: pd.DataFrame, report: QualityReport
    ) -> pd.DataFrame:
        """Apply per-column fill strategies to handle missing values."""
        for col in df.select_dtypes(include=[np.number]).columns:
            strategy = self.strategies.get(col, self.strategies["__default__"])
            n_null_before = df[col].isna().sum()
            if n_null_before == 0:
                continue

            df[col] = self._apply_strategy(df[col], strategy)

            n_null_after = df[col].isna().sum()
            n_filled = n_null_before - n_null_after
            if n_filled > 0:
                logger.debug(f"  {col}: filled {n_filled} nulls using '{strategy}'")

        report.checks_passed += 1
        return df

    def _apply_strategy(self, series: pd.Series, strategy: str) -> pd.Series:
        """Apply a named fill strategy to a Series."""
        if strategy == "zero":
            return series.fillna(0)

        elif strategy.startswith("ffill"):
            limit = int(strategy.split("_")[1]) if "_" in strategy else self.max_ffill_days
            return series.ffill(limit=limit)

        elif strategy == "interpolate":
            return series.interpolate(method="linear", limit=10)

        elif strategy == "rolling_median":
            rolling_med = series.rolling(window=21, min_periods=5).median()
            return series.fillna(rolling_med)

        elif strategy == "drop":
            return series  # Handled at row level

        else:
            return series.ffill(limit=self.max_ffill_days)

    # ── Static Utilities ───────────────────────────────────────────────────────

    @staticmethod
    def null_summary(df: pd.DataFrame) -> pd.DataFrame:
        """Return a summary DataFrame of null statistics per column."""
        n = len(df)
        null_counts = df.isna().sum()
        null_pcts   = null_counts / n
        first_valid = {c: df[c].first_valid_index() for c in df.columns}
        last_valid  = {c: df[c].last_valid_index()  for c in df.columns}
        return pd.DataFrame({
            "null_count": null_counts,
            "null_pct":   null_pcts,
            "first_valid": first_valid,
            "last_valid":  last_valid,
        }).sort_values("null_pct", ascending=False)


# ─────────────────────────────────────────────────────────────────────────────
# Outlier Detector
# ─────────────────────────────────────────────────────────────────────────────

class OutlierDetector(QualityCheckerBase):
    """
    Multi-method outlier detection for financial time series.

    Methods available:
        zscore    : Standard deviation based (fast, parametric)
        iqr       : Interquartile range (robust, non-parametric)
        mad       : Median absolute deviation (most robust)
        price     : Price-specific checks (OHLC, zero, negative)
        returns   : Return-specific checks (extreme daily moves)
        volume    : Volume-specific checks
    """

    CHECKER_NAME = "outlier_detector"

    # Maximum "plausible" single-day returns by asset class
    MAX_DAILY_RETURN = {
        "equity": 0.50,     # ±50% single day (circuit breakers exist)
        "etf":    0.30,
        "macro":  0.20,
        "default":0.50,
    }

    def __init__(
        self,
        methods: List[str] = None,
        zscore_threshold: float = 5.0,
        iqr_multiplier: float = 3.0,
        mad_threshold: float = 5.0,
        max_return: float = 0.50,
        rolling_window: int = 63,
        strict: bool = False,
    ):
        super().__init__(strict=strict)
        self.methods           = methods or ["zscore", "iqr", "mad", "price", "returns", "volume"]
        self.zscore_threshold  = zscore_threshold
        self.iqr_multiplier    = iqr_multiplier
        self.mad_threshold     = mad_threshold
        self.max_return        = max_return
        self.rolling_window    = rolling_window

    def check(self, df: pd.DataFrame, report: QualityReport) -> pd.DataFrame:
        """Detect outliers. Returns DataFrame with outlier flags added."""
        if df.empty:
            return df

        df = df.copy()
        report.checks_run += len(self.methods)

        if "price" in self.methods:
            df = self._check_price_validity(df, report)

        if "returns" in self.methods:
            df = self._check_extreme_returns(df, report)

        if "volume" in self.methods:
            df = self._check_volume_anomalies(df, report)

        numeric_cols = df.select_dtypes(include=[np.number]).columns
        stat_cols = [c for c in numeric_cols
                     if c not in {"open","high","low","close","volume","adj_close"}
                     and not c.startswith("_")]

        if "zscore" in self.methods:
            df = self._flag_zscore_outliers(df, stat_cols, report)

        if "iqr" in self.methods:
            df = self._flag_iqr_outliers(df, stat_cols, report)

        if "mad" in self.methods:
            df = self._flag_mad_outliers(df, stat_cols, report)

        return df

    def _check_price_validity(
        self, df: pd.DataFrame, report: QualityReport
    ) -> pd.DataFrame:
        """Check OHLC logical consistency, zero and negative prices."""
        issues_found = 0

        for price_col in ["open", "high", "low", "close", "adj_close"]:
            if price_col not in df.columns:
                continue

            series = df[price_col]

            # Zero prices
            zero_mask = series == 0
            n_zero    = zero_mask.sum()
            if n_zero > 0:
                df.loc[zero_mask, price_col] = np.nan
                report.add_issue(QualityIssue(
                    issue_id=self._make_id(IssueType.ZERO_PRICE, price_col),
                    issue_type=IssueType.ZERO_PRICE,
                    severity=CheckSeverity.ERROR,
                    dataset=report.dataset_name,
                    column=price_col,
                    ticker=None,
                    date_range=None,
                    n_affected=int(n_zero),
                    description=f"'{price_col}': {n_zero} zero prices → set to NaN",
                    action_taken=RemediationAction.DROP_ROW,
                ))
                issues_found += n_zero

            # Negative prices
            neg_mask = series < 0
            n_neg    = neg_mask.sum()
            if n_neg > 0:
                df.loc[neg_mask, price_col] = np.nan
                report.add_issue(QualityIssue(
                    issue_id=self._make_id(IssueType.NEG_PRICE, price_col),
                    issue_type=IssueType.NEG_PRICE,
                    severity=CheckSeverity.FATAL,
                    dataset=report.dataset_name,
                    column=price_col,
                    ticker=None,
                    date_range=None,
                    n_affected=int(n_neg),
                    description=f"'{price_col}': {n_neg} negative prices → set to NaN",
                    action_taken=RemediationAction.DROP_ROW,
                ))
                report.passed = False  # Negative prices are always a fatal error
                issues_found += n_neg

        # OHLC consistency: High ≥ Low, High ≥ Close, Low ≤ Close
        if all(c in df.columns for c in ["high", "low", "close", "open"]):
            invalid = (
                (df["high"] < df["low"]) |
                (df["high"] < df["close"]) |
                (df["low"]  > df["close"])
            )
            n_invalid = invalid.sum()
            if n_invalid > 0:
                df.loc[invalid, ["high", "low", "open", "close"]] = np.nan
                report.add_issue(QualityIssue(
                    issue_id=self._make_id(IssueType.OHLC_INVALID),
                    issue_type=IssueType.OHLC_INVALID,
                    severity=CheckSeverity.ERROR,
                    dataset=report.dataset_name,
                    column="ohlc",
                    ticker=None,
                    date_range=None,
                    n_affected=int(n_invalid),
                    description=f"{n_invalid} OHLC violations (High<Low or Price inconsistency) → nulled",
                    action_taken=RemediationAction.DROP_ROW,
                ))
                issues_found += n_invalid

        report.n_outliers_fixed += issues_found
        if issues_found > 0:
            report.checks_failed += 1
        else:
            report.checks_passed += 1

        return df

    def _check_extreme_returns(
        self, df: pd.DataFrame, report: QualityReport
    ) -> pd.DataFrame:
        """Detect and handle extreme single-period returns."""
        ret_cols = [c for c in df.columns
                    if "return" in c.lower() or "ret" in c.lower()]

        for col in ret_cols:
            if col not in df.columns:
                continue

            series = df[col].dropna()
            if series.empty:
                continue

            # Use rolling z-score to detect outliers relative to recent history
            roll_mean = df[col].rolling(self.rolling_window, min_periods=10).mean()
            roll_std  = df[col].rolling(self.rolling_window, min_periods=10).std()
            z_scores  = (df[col] - roll_mean) / (roll_std + 1e-10)

            extreme   = z_scores.abs() > self.zscore_threshold
            n_extreme = extreme.sum()

            # Also check absolute threshold
            abs_extreme = df[col].abs() > self.max_return
            n_abs_extreme = abs_extreme.sum()

            total_extreme = (extreme | abs_extreme).sum()
            if total_extreme > 0:
                # Clip to ±max_return
                df[col] = df[col].clip(-self.max_return, self.max_return)
                report.add_issue(QualityIssue(
                    issue_id=self._make_id(IssueType.EXTREME_RETURN, col),
                    issue_type=IssueType.EXTREME_RETURN,
                    severity=CheckSeverity.WARNING,
                    dataset=report.dataset_name,
                    column=col,
                    ticker=None,
                    date_range=None,
                    n_affected=int(total_extreme),
                    description=(
                        f"'{col}': {total_extreme} extreme returns "
                        f"({n_extreme} z-score outliers, {n_abs_extreme} >±{self.max_return:.0%}) "
                        f"→ clipped to ±{self.max_return:.0%}"
                    ),
                    action_taken=RemediationAction.CLIP,
                    metadata={
                        "zscore_outliers": int(n_extreme),
                        "abs_outliers": int(n_abs_extreme),
                        "clip_bound": self.max_return,
                    },
                ))
                report.n_outliers_fixed += int(total_extreme)

        report.checks_passed += 1
        return df

    def _check_volume_anomalies(
        self, df: pd.DataFrame, report: QualityReport
    ) -> pd.DataFrame:
        """Detect volume anomalies: zero trading volume, extreme volume spikes."""
        if "volume" not in df.columns:
            report.checks_passed += 1
            return df

        vol = df["volume"]

        # Zero volume on what should be trading days
        zero_vol = (vol == 0) & (df.get("close", pd.Series(1, index=df.index)) > 0)
        n_zero   = zero_vol.sum()
        if n_zero > 0:
            df.loc[zero_vol, "volume"] = np.nan
            report.add_issue(QualityIssue(
                issue_id=self._make_id(IssueType.VOLUME_ANOMALY, "volume"),
                issue_type=IssueType.VOLUME_ANOMALY,
                severity=CheckSeverity.WARNING,
                dataset=report.dataset_name,
                column="volume",
                ticker=None,
                date_range=None,
                n_affected=int(n_zero),
                description=f"Volume: {n_zero} zero-volume days on trading days → set to NaN",
                action_taken=RemediationAction.FLAG_ONLY,
            ))

        # Volume spikes: rolling z-score
        vol_nonzero = vol.replace(0, np.nan)
        roll_mean   = vol_nonzero.rolling(21).mean()
        roll_std    = vol_nonzero.rolling(21).std()
        vol_z       = (vol_nonzero - roll_mean) / (roll_std + 1e-10)
        spikes      = vol_z.abs() > 6.0  # >6σ volume spike
        n_spikes    = spikes.sum()

        if n_spikes > 0:
            # Flag but don't remove — volume spikes can be real
            df["volume_spike_flag"] = spikes.astype(np.int8)
            report.add_issue(QualityIssue(
                issue_id=self._make_id(IssueType.VOLUME_ANOMALY, "volume_spike"),
                issue_type=IssueType.VOLUME_ANOMALY,
                severity=CheckSeverity.INFO,
                dataset=report.dataset_name,
                column="volume",
                ticker=None,
                date_range=None,
                n_affected=int(n_spikes),
                description=f"Volume: {n_spikes} extreme volume spikes (>6σ) → flagged",
                action_taken=RemediationAction.FLAG_ONLY,
            ))

        report.checks_passed += 1
        return df

    def _flag_zscore_outliers(
        self,
        df: pd.DataFrame,
        cols: List[str],
        report: QualityReport,
    ) -> pd.DataFrame:
        """Rolling Z-score outlier detection."""
        total_flagged = 0
        for col in cols[:20]:  # Cap to avoid performance hit
            if col not in df.columns:
                continue
            series  = df[col]
            z       = (series - series.rolling(self.rolling_window, min_periods=20).mean()) / \
                      (series.rolling(self.rolling_window, min_periods=20).std() + 1e-10)
            outlier = z.abs() > self.zscore_threshold
            n_out   = outlier.sum()
            if n_out > 0:
                df.loc[outlier, col] = np.nan
                df[f"{col}_zscore_outlier"] = outlier.astype(np.int8)
                total_flagged += n_out

        if total_flagged > 0:
            report.n_outliers_fixed += total_flagged
            report.checks_failed    += 1
        else:
            report.checks_passed    += 1

        return df

    def _flag_iqr_outliers(
        self, df: pd.DataFrame, cols: List[str], report: QualityReport
    ) -> pd.DataFrame:
        """IQR-based outlier detection (global over full series)."""
        total_flagged = 0
        for col in cols[:20]:
            if col not in df.columns:
                continue
            series = df[col].dropna()
            q1, q3 = series.quantile(0.25), series.quantile(0.75)
            iqr    = q3 - q1
            lower  = q1 - self.iqr_multiplier * iqr
            upper  = q3 + self.iqr_multiplier * iqr
            outlier = (df[col] < lower) | (df[col] > upper)
            n_out   = outlier.sum()

            if n_out > len(df) * 0.05:  # >5% of data is "outlier" → suspicious threshold
                continue
            if n_out > 0:
                df.loc[outlier, col] = df[col].clip(lower, upper)
                total_flagged += n_out

        if total_flagged > 0:
            report.n_outliers_fixed += total_flagged
        report.checks_passed += 1
        return df

    def _flag_mad_outliers(
        self, df: pd.DataFrame, cols: List[str], report: QualityReport
    ) -> pd.DataFrame:
        """
        Median Absolute Deviation — most robust outlier method.
        Modified z-score: 0.6745*(x - median) / MAD > threshold
        """
        total_flagged = 0
        for col in cols[:20]:
            if col not in df.columns:
                continue
            series = df[col].dropna()
            median = series.median()
            mad    = (series - median).abs().median()
            if mad < 1e-10:
                continue
            mod_z   = 0.6745 * (df[col] - median) / mad
            outlier = mod_z.abs() > self.mad_threshold
            n_out   = outlier.sum()

            if n_out > 0 and n_out < len(df) * 0.03:
                df.loc[outlier, col] = np.nan
                total_flagged += n_out

        if total_flagged > 0:
            report.n_outliers_fixed += total_flagged
        report.checks_passed += 1
        return df


# ─────────────────────────────────────────────────────────────────────────────
# Gap Detector
# ─────────────────────────────────────────────────────────────────────────────

class GapDetector(QualityCheckerBase):
    """
    Detects gaps in time series (missing trading days).
    Distinguishes between expected gaps (weekends, holidays)
    and unexpected gaps (data feed issues).
    """

    CHECKER_NAME = "gap_detector"

    # US market holidays (approximate — major ones)
    US_MARKET_HOLIDAYS = {
        # 2023
        "2023-01-02", "2023-01-16", "2023-02-20", "2023-04-07",
        "2023-05-29", "2023-06-19", "2023-07-04", "2023-09-04",
        "2023-11-23", "2023-12-25",
        # 2024
        "2024-01-01", "2024-01-15", "2024-02-19", "2024-03-29",
        "2024-05-27", "2024-06-19", "2024-07-04", "2024-09-02",
        "2024-11-28", "2024-12-25",
        # 2025
        "2025-01-01", "2025-01-20", "2025-02-17", "2025-04-18",
        "2025-05-26", "2025-06-19", "2025-07-04", "2025-09-01",
        "2025-11-27", "2025-12-25",
    }

    def __init__(self, max_gap_days: int = 5, strict: bool = False):
        super().__init__(strict=strict)
        self.max_gap_days = max_gap_days
        self.holidays = {pd.Timestamp(h) for h in self.US_MARKET_HOLIDAYS}

    def check(self, df: pd.DataFrame, report: QualityReport) -> pd.DataFrame:
        """Detect and report gaps in the time series."""
        if df.empty:
            return df

        report.checks_run += 1
        dates = pd.to_datetime(df.index.get_level_values("date") if isinstance(df.index, pd.MultiIndex)
                                else df.index)
        dates = dates.drop_duplicates().sort_values()

        gaps = self._find_gaps(dates)

        if gaps:
            for gap_start, gap_end, gap_days in gaps:
                report.add_issue(QualityIssue(
                    issue_id=self._make_id(IssueType.GAP_IN_SERIES),
                    issue_type=IssueType.GAP_IN_SERIES,
                    severity=CheckSeverity.WARNING if gap_days <= 10 else CheckSeverity.ERROR,
                    dataset=report.dataset_name,
                    column=None,
                    ticker=None,
                    date_range=(str(gap_start.date()), str(gap_end.date())),
                    n_affected=gap_days,
                    description=f"Gap of {gap_days} trading days from {gap_start.date()} to {gap_end.date()}",
                    action_taken=RemediationAction.FLAG_ONLY,
                ))
            report.checks_failed += 1
        else:
            report.checks_passed += 1

        return df

    def _find_gaps(
        self, dates: pd.DatetimeIndex
    ) -> List[Tuple[pd.Timestamp, pd.Timestamp, int]]:
        """Find unexpected gaps in a sorted date series."""
        gaps = []
        prev = None
        for dt in dates:
            if prev is not None:
                # Count business days in gap
                bdays = pd.bdate_range(prev, dt, freq="B")
                # Subtract known holidays
                trading_days = [d for d in bdays if d not in self.holidays]
                n_trading_gap = len(trading_days) - 1  # -1 because dt itself is present

                if n_trading_gap > self.max_gap_days:
                    gaps.append((prev, dt, n_trading_gap))
            prev = dt
        return gaps
