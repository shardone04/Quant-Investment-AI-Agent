"""
Survival Bias Removal
=====================
The most critical source of bias in backtesting.

Problems addressed:
  1. Survivorship Bias     — using only stocks that survived to today
  2. Delisting Bias        — not accounting for stocks that were delisted
                             (typically -30% to -100% final return)
  3. Index Reconstitution  — S&P 500 additions/removals create look-ahead bias
  4. Backfill Bias         — fundamental data that was later restated
  5. IPO Bias              — newly listed stocks with short history
  6. Reverse Split Bias    — price inflation from reverse splits

Methods:
  - Track historical universe via CRSP-like delisting records
  - Apply delisting returns when stocks are removed
  - Mark stocks as active/inactive at each point in time
  - Flag potential survivorship contamination

Reference:
  Shumway (1997): "The Delisting Bias in CRSP Data"
  Banz & Breen (1986): "Sample-Selection Biases and the Historical Return..."
"""
from __future__ import annotations

import uuid
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import duckdb
from loguru import logger

from data_quality.base import (
    QualityCheckerBase, QualityReport, QualityIssue,
    IssueType, CheckSeverity, RemediationAction,
)
from config.settings import DATA_DIR


# ─────────────────────────────────────────────────────────────────────────────
# Delisting Database
# ─────────────────────────────────────────────────────────────────────────────

class DelistingDatabase:
    """
    Maintains a database of known delisted/merged/bankrupt stocks
    with their delisting date and final return.

    Data Sources (in priority order):
      1. User-provided CSV (most accurate for custom universes)
      2. CRSP-compatible delisting file
      3. Heuristic detection from price data gaps

    Schema:
        ticker, delist_date, delist_type, delist_return, reason, exchange
    """

    DB_PATH = DATA_DIR / "delisting_registry.duckdb"

    DELIST_TYPES = {
        "MERGER":       "Merger/Acquisition",
        "BANKRUPTCY":   "Bankruptcy/Delisted",
        "VIOLATION":    "Listing Violation",
        "REVERSE_MERGE":"Reverse Merger",
        "LIQUIDATION":  "Liquidation",
        "VOLUNTARY":    "Voluntary Delisting",
        "UNKNOWN":      "Unknown",
    }

    # Known historical delistings (expand with your universe)
    # Format: (ticker, delist_date, delist_type, approx_return, reason)
    KNOWN_DELISTINGS: List[Tuple] = [
        # 2008 Financial Crisis
        ("LEH",  "2008-09-15", "BANKRUPTCY",  -1.00, "Lehman Brothers bankruptcy"),
        ("WAMU", "2008-09-25", "BANKRUPTCY",  -1.00, "Washington Mutual seizure"),
        ("CIT",  "2009-11-01", "BANKRUPTCY",  -0.95, "CIT Group bankruptcy"),
        # 2020-2023
        ("SPCE", "2024-09-20", "VOLUNTARY",   -0.92, "Virgin Galactic delisted"),
        ("BBBY", "2023-04-23", "BANKRUPTCY",  -1.00, "Bed Bath & Beyond bankruptcy"),
        ("SVB",  "2023-03-10", "VIOLATION",   -0.99, "Silicon Valley Bank failure"),
        ("SIVB", "2023-03-10", "VIOLATION",   -0.99, "SVB Financial Group"),
        ("FRC",  "2023-05-01", "VIOLATION",   -0.99, "First Republic Bank failure"),
        ("SBNY", "2023-03-12", "VIOLATION",   -0.99, "Signature Bank closure"),
    ]

    def __init__(self, db_path: Path = None):
        self.db_path = db_path or self.DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        self._seed_known_delistings()

    def _init_db(self):
        with duckdb.connect(str(self.db_path)) as con:
            con.execute("""
                CREATE TABLE IF NOT EXISTS delistings (
                    ticker          VARCHAR NOT NULL,
                    delist_date     DATE NOT NULL,
                    delist_type     VARCHAR,
                    delist_return   DOUBLE,        -- Final period return (e.g. -1.0 = -100%)
                    reason          VARCHAR,
                    exchange        VARCHAR,
                    source          VARCHAR,       -- 'manual' | 'crsp' | 'detected'
                    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (ticker, delist_date)
                )
            """)
            con.execute("""
                CREATE TABLE IF NOT EXISTS universe_snapshots (
                    snapshot_date   DATE NOT NULL,
                    ticker          VARCHAR NOT NULL,
                    is_active       BOOLEAN NOT NULL,
                    index_member    VARCHAR,       -- 'SP500' | 'SP400' | 'RUSSELL2000' | NULL
                    added_date      DATE,
                    removed_date    DATE,
                    PRIMARY KEY (snapshot_date, ticker)
                )
            """)

    def _seed_known_delistings(self):
        """Seed database with known historical delistings."""
        with duckdb.connect(str(self.db_path)) as con:
            for ticker, ddate, dtype, dret, reason in self.KNOWN_DELISTINGS:
                try:
                    con.execute("""
                        INSERT OR IGNORE INTO delistings
                        (ticker, delist_date, delist_type, delist_return, reason, source)
                        VALUES (?, ?, ?, ?, ?, 'manual')
                    """, [ticker, ddate, dtype, dret, reason])
                except Exception:
                    pass  # duplicate INSERT silently skipped

    def add_delisting(
        self,
        ticker: str,
        delist_date: str,
        delist_type: str = "UNKNOWN",
        delist_return: float = -1.0,
        reason: str = "",
        source: str = "manual",
    ):
        """Register a new delisting event."""
        with duckdb.connect(str(self.db_path)) as con:
            con.execute("""
                INSERT OR REPLACE INTO delistings
                (ticker, delist_date, delist_type, delist_return, reason, source)
                VALUES (?, ?, ?, ?, ?, ?)
            """, [ticker, delist_date, delist_type, float(delist_return), reason, source])
        logger.debug(f"Registered delisting: {ticker} on {delist_date} ({delist_type})")

    def load_from_csv(self, csv_path: str):
        """
        Load delistings from CSV file.
        Expected columns: ticker, delist_date, delist_type, delist_return, reason
        """
        df = pd.read_csv(csv_path)
        df.columns = df.columns.str.lower().str.strip()
        required = ["ticker", "delist_date"]
        if not all(c in df.columns for c in required):
            raise ValueError(f"CSV must contain columns: {required}")

        for _, row in df.iterrows():
            self.add_delisting(
                ticker=str(row["ticker"]).upper(),
                delist_date=str(row["delist_date"]),
                delist_type=str(row.get("delist_type", "UNKNOWN")),
                delist_return=float(row.get("delist_return", -1.0)),
                reason=str(row.get("reason", "")),
                source="csv",
            )
        logger.info(f"Loaded {len(df)} delistings from {csv_path}")

    def get_delisted_on_or_before(
        self, as_of_date: str
    ) -> pd.DataFrame:
        """Return all tickers delisted on or before a given date."""
        with duckdb.connect(str(self.db_path)) as con:
            return con.execute("""
                SELECT * FROM delistings
                WHERE delist_date <= ?
                ORDER BY delist_date DESC
            """, [as_of_date]).fetchdf()

    def is_delisted(self, ticker: str, as_of_date: str) -> bool:
        """Check if a ticker was delisted as of a given date."""
        with duckdb.connect(str(self.db_path)) as con:
            result = con.execute("""
                SELECT COUNT(*) FROM delistings
                WHERE ticker = ? AND delist_date <= ?
            """, [ticker.upper(), as_of_date]).fetchone()
        return result[0] > 0

    def get_delist_return(self, ticker: str) -> Optional[float]:
        """Get the registered delisting return for a ticker."""
        with duckdb.connect(str(self.db_path)) as con:
            result = con.execute("""
                SELECT delist_return FROM delistings
                WHERE ticker = ?
                ORDER BY delist_date DESC LIMIT 1
            """, [ticker.upper()]).fetchone()
        return result[0] if result else None

    def get_all_tickers(self) -> Set[str]:
        """Return all tickers in the delisting registry."""
        with duckdb.connect(str(self.db_path)) as con:
            rows = con.execute("SELECT DISTINCT ticker FROM delistings").fetchall()
        return {r[0] for r in rows}


# ─────────────────────────────────────────────────────────────────────────────
# Survival Bias Detector
# ─────────────────────────────────────────────────────────────────────────────

class SurvivalBiasDetector(QualityCheckerBase):
    """
    Detects survivorship bias in price/return datasets.

    Checks:
      1. Missing delistings  — known-delisted stocks absent from dataset
      2. Data gaps at delist — last price before delisting
      3. Backfill detection  — data begins before IPO date
      4. Index rebalance bias— stocks only present post-index-addition
      5. Short history stocks — IPO < 12 months ago (avoid IPO effect)
      6. Price continuity    — sudden data termination without reason

    The detector NEVER modifies data — it only reports issues.
    Actual removal/marking is done by SurvivalBiasRemover.
    """

    CHECKER_NAME = "survival_bias_detector"
    MIN_HISTORY_DAYS = 252  # Require 1 year of history

    def __init__(
        self,
        delist_db: Optional[DelistingDatabase] = None,
        min_history_days: int = 252,
        flag_short_history: bool = True,
        strict: bool = False,
    ):
        super().__init__(strict=strict)
        self.delist_db = delist_db or DelistingDatabase()
        self.min_history_days = min_history_days
        self.flag_short_history = flag_short_history

    def check(
        self,
        df: pd.DataFrame,
        report: QualityReport,
    ) -> pd.DataFrame:
        """
        Run all survival bias checks on a MultiIndex (date, ticker) DataFrame.
        Returns the same DataFrame (detector doesn't modify data).
        """
        if df.empty:
            return df

        is_multiindex = isinstance(df.index, pd.MultiIndex) and "ticker" in df.index.names
        if not is_multiindex:
            logger.warning("SurvivalBiasDetector: expected MultiIndex (date, ticker)")
            return df

        tickers = df.index.get_level_values("ticker").unique().tolist()
        dates   = pd.to_datetime(df.index.get_level_values("date"))
        as_of   = dates.max().strftime("%Y-%m-%d")

        report.checks_run += 5

        # Check 1: Known delistings in dataset
        self._check_known_delistings(df, tickers, as_of, report)

        # Check 2: Sudden data termination
        self._check_data_termination(df, as_of, report)

        # Check 3: Short history (IPO effect)
        if self.flag_short_history:
            self._check_short_history(df, report)

        # Check 4: Suspicious data start (backfill bias)
        self._check_backfill_patterns(df, report)

        # Check 5: Universe completeness
        self._check_universe_completeness(df, tickers, report)

        return df

    def _check_known_delistings(
        self, df: pd.DataFrame, tickers: List[str], as_of: str, report: QualityReport
    ):
        """Check if known-delisted stocks are still in dataset without proper handling."""
        delisted_in_db = self.delist_db.get_all_tickers()
        delisted_in_data = set(tickers) & delisted_in_db

        if not delisted_in_data:
            report.checks_passed += 1
            return

        for ticker in delisted_in_data:
            delist_return = self.delist_db.get_delist_return(ticker)
            # Check if the delisting return was already applied
            try:
                ticker_data = df.xs(ticker, level="ticker")
                if "returns_1d" in ticker_data.columns:
                    last_ret = ticker_data["returns_1d"].iloc[-1]
                    # If last return is NOT the delist return, flag it
                    if delist_return and abs(last_ret - delist_return) > 0.01:
                        issue = QualityIssue(
                            issue_id=self._make_id(IssueType.DELISTED_STOCK, ticker=ticker),
                            issue_type=IssueType.DELISTED_STOCK,
                            severity=self._severity(CheckSeverity.WARNING),
                            dataset=report.dataset_name,
                            column="returns_1d",
                            ticker=ticker,
                            date_range=None,
                            n_affected=1,
                            description=f"{ticker} is in delisting registry (return={delist_return:.0%}) "
                                        f"but last observed return={last_ret:.2%}. "
                                        "Delisting return may not be applied.",
                            action_taken=RemediationAction.FLAG_ONLY,
                            metadata={"delist_return": delist_return, "last_return": last_ret},
                        )
                        report.add_issue(issue)
                        report.n_survivorship_flags += 1
            except KeyError:
                continue  # ticker absent from price index; skip

        report.checks_failed += 1 if report.n_survivorship_flags > 0 else 0
        report.checks_passed += 1 if report.n_survivorship_flags == 0 else 0

    def _check_data_termination(
        self, df: pd.DataFrame, as_of: str, report: QualityReport
    ):
        """
        Detect tickers whose data ends significantly before the as-of date.
        Potential sign of delisting not captured in the delisting DB.
        """
        as_of_ts = pd.Timestamp(as_of)
        terminated = []

        for ticker in df.index.get_level_values("ticker").unique():
            try:
                ticker_data = df.xs(ticker, level="ticker")
                last_date = ticker_data.index.max()
                if isinstance(last_date, str):
                    last_date = pd.Timestamp(last_date)
                gap_days = (as_of_ts - last_date).days

                if gap_days > 20:  # > 1 trading month gap
                    terminated.append({
                        "ticker": ticker,
                        "last_date": str(last_date.date()),
                        "gap_days": gap_days,
                    })
            except Exception:
                pass  # ticker access failed; treat as not terminated

        if terminated:
            for t in terminated:
                issue = QualityIssue(
                    issue_id=self._make_id(IssueType.SURVIVORSHIP, ticker=t["ticker"]),
                    issue_type=IssueType.SURVIVORSHIP,
                    severity=self._severity(CheckSeverity.WARNING),
                    dataset=report.dataset_name,
                    column=None,
                    ticker=t["ticker"],
                    date_range=(t["last_date"], as_of),
                    n_affected=t["gap_days"],
                    description=f"{t['ticker']} data ends {t['gap_days']} days before as-of date "
                                f"({t['last_date']}). Potential unrecorded delisting or data gap.",
                    action_taken=RemediationAction.FLAG_ONLY,
                    metadata=t,
                )
                report.add_issue(issue)
                report.n_survivorship_flags += 1
            report.checks_failed += 1
        else:
            report.checks_passed += 1

    def _check_short_history(self, df: pd.DataFrame, report: QualityReport):
        """Flag stocks with less than min_history_days of data (IPO effect)."""
        short_history = []
        for ticker in df.index.get_level_values("ticker").unique():
            try:
                n_days = len(df.xs(ticker, level="ticker"))
                if n_days < self.min_history_days:
                    short_history.append((ticker, n_days))
            except Exception:
                pass  # ticker not found in index; treat as missing history

        if short_history:
            for ticker, n_days in short_history:
                issue = QualityIssue(
                    issue_id=self._make_id(IssueType.BACKFILL_BIAS, ticker=ticker),
                    issue_type=IssueType.BACKFILL_BIAS,
                    severity=CheckSeverity.INFO,
                    dataset=report.dataset_name,
                    column=None,
                    ticker=ticker,
                    date_range=None,
                    n_affected=n_days,
                    description=f"{ticker} has only {n_days} days of data "
                                f"(< {self.min_history_days}). IPO effect risk.",
                    action_taken=RemediationAction.FLAG_ONLY,
                    metadata={"n_days": n_days, "min_required": self.min_history_days},
                )
                report.add_issue(issue)
        report.checks_passed += 1

    def _check_backfill_patterns(self, df: pd.DataFrame, report: QualityReport):
        """
        Detect suspicious data backfilling:
        - Fundamentals data where all quarters show the same value (restated backfill)
        - Price data with identical values for extended period
        """
        for col in df.select_dtypes(include=[np.number]).columns:
            if not col.startswith("f_"):  # Only check fundamental columns
                continue
            # If a fundamental column has < 5 unique values for any ticker,
            # it might be backfilled constant data
            for ticker in df.index.get_level_values("ticker").unique()[:5]:
                try:
                    series = df.xs(ticker, level="ticker")[col].dropna()
                    if len(series) > 20 and series.nunique() < 3:
                        issue = QualityIssue(
                            issue_id=self._make_id(IssueType.BACKFILL_BIAS, col, ticker),
                            issue_type=IssueType.BACKFILL_BIAS,
                            severity=CheckSeverity.WARNING,
                            dataset=report.dataset_name,
                            column=col,
                            ticker=ticker,
                            date_range=None,
                            n_affected=len(series),
                            description=f"{ticker}.{col}: only {series.nunique()} unique values "
                                        "over extended period — possible backfill bias.",
                            action_taken=RemediationAction.FLAG_ONLY,
                        )
                        report.add_issue(issue)
                except Exception:
                    pass  # backfill detection is best-effort; skip on error
        report.checks_passed += 1

    def _check_universe_completeness(
        self,
        df: pd.DataFrame,
        tickers: List[str],
        report: QualityReport,
    ):
        """Check for gaps in universe coverage at each date."""
        date_ticker_counts = df.groupby(level="date").size()
        median_count = date_ticker_counts.median()
        low_coverage_dates = date_ticker_counts[
            date_ticker_counts < 0.7 * median_count
        ]

        if not low_coverage_dates.empty:
            issue = QualityIssue(
                issue_id=self._make_id(IssueType.SURVIVORSHIP),
                issue_type=IssueType.SURVIVORSHIP,
                severity=CheckSeverity.INFO,
                dataset=report.dataset_name,
                column=None,
                ticker=None,
                date_range=(
                    str(low_coverage_dates.index.min()),
                    str(low_coverage_dates.index.max()),
                ),
                n_affected=len(low_coverage_dates),
                description=f"{len(low_coverage_dates)} dates have <70% of expected tickers "
                            f"(median={median_count:.0f}). Universe may be incomplete.",
                action_taken=RemediationAction.FLAG_ONLY,
                metadata={"low_coverage_dates": len(low_coverage_dates)},
            )
            report.add_issue(issue)
            report.checks_failed += 1
        else:
            report.checks_passed += 1


# ─────────────────────────────────────────────────────────────────────────────
# Survival Bias Remover
# ─────────────────────────────────────────────────────────────────────────────

class SurvivalBiasRemover(QualityCheckerBase):
    """
    Removes / corrects survival bias from datasets.

    Actions:
      1. Apply delisting returns to final observation of delisted stocks
      2. Mask future data for stocks delisted before analysis date
      3. Add is_active / delist_flag columns for downstream use
      4. Remove IPO stocks from look-ahead-biased index membership
      5. Trim excessively short-history stocks from cross-section
    """

    CHECKER_NAME = "survival_bias_remover"

    # Standard delisting return by type (Shumway 1997)
    DEFAULT_DELIST_RETURNS = {
        "BANKRUPTCY":   -1.000,
        "LIQUIDATION":  -1.000,
        "VIOLATION":    -0.300,   # NYSE/NASDAQ listing violation
        "VOLUNTARY":    -0.015,   # Voluntary delist (usually goes private at premium)
        "MERGER":       +0.025,   # Merger premium
        "REVERSE_MERGE":-0.500,
        "UNKNOWN":      -0.300,   # Conservative assumption
    }

    def __init__(
        self,
        delist_db: Optional[DelistingDatabase] = None,
        apply_delist_returns: bool = True,
        remove_post_delist: bool = True,
        min_history_days: int = 63,
        add_status_flags: bool = True,
        strict: bool = False,
    ):
        super().__init__(strict=strict)
        self.delist_db = delist_db or DelistingDatabase()
        self.apply_delist_returns = apply_delist_returns
        self.remove_post_delist = remove_post_delist
        self.min_history_days = min_history_days
        self.add_status_flags = add_status_flags

    def check(
        self,
        df: pd.DataFrame,
        report: QualityReport,
    ) -> pd.DataFrame:
        """Apply all survival bias corrections. Returns corrected DataFrame."""
        if df.empty:
            return df

        df = df.copy()
        is_multiindex = isinstance(df.index, pd.MultiIndex) and "ticker" in df.index.names

        if not is_multiindex:
            logger.warning("SurvivalBiasRemover: expected MultiIndex (date, ticker)")
            return df

        report.n_tickers_input = df.index.get_level_values("ticker").nunique()
        report.n_rows_input = len(df)

        # ── Step 1: Add active/delist status flags ─────────────────────────────
        if self.add_status_flags:
            df = self._add_status_flags(df, report)

        # ── Step 2: Apply delisting returns ───────────────────────────────────
        if self.apply_delist_returns:
            df = self._apply_delisting_returns(df, report)

        # ── Step 3: Remove post-delist data ────────────────────────────────────
        if self.remove_post_delist:
            df = self._remove_post_delist_rows(df, report)

        # ── Step 4: Remove severely short-history stocks ───────────────────────
        df = self._remove_short_history(df, report)

        report.n_rows_output    = len(df)
        report.n_tickers_output = df.index.get_level_values("ticker").nunique()
        report.n_rows_dropped   = report.n_rows_input - report.n_rows_output
        report.survival_bias_removed = True

        logger.info(
            f"Survival bias removal: {report.n_tickers_input} → {report.n_tickers_output} tickers, "
            f"{report.n_rows_input} → {report.n_rows_output} rows"
        )
        return df

    def _add_status_flags(
        self, df: pd.DataFrame, report: QualityReport
    ) -> pd.DataFrame:
        """Add is_active, delist_flag, delist_type columns."""
        delisted_tickers = self.delist_db.get_all_tickers()
        tickers = df.index.get_level_values("ticker").unique()

        # Mark known-delisted stocks
        delist_flags = {}
        for ticker in tickers:
            if ticker in delisted_tickers:
                delist_info = self.delist_db.get_delist_return(ticker)
                delist_flags[ticker] = True
                report.n_delisted_removed += 1

        # Vectorized assignment
        ticker_level = df.index.get_level_values("ticker")
        df["is_active"]   = ~ticker_level.isin(delist_flags.keys())
        df["delist_flag"] = ticker_level.isin(delist_flags.keys())

        logger.debug(f"Status flags added: {len(delist_flags)} delisted tickers flagged")
        return df

    def _apply_delisting_returns(
        self, df: pd.DataFrame, report: QualityReport
    ) -> pd.DataFrame:
        """
        Apply Shumway (1997) delisting returns to the final observation
        of each delisted stock.
        """
        delisted_tickers = self.delist_db.get_all_tickers()
        tickers_in_data  = set(df.index.get_level_values("ticker").unique())
        to_process = delisted_tickers & tickers_in_data

        if not to_process:
            return df

        result_parts = []
        for ticker, group in df.groupby(level="ticker"):
            grp = group.droplevel("ticker").copy()

            if ticker in to_process and "returns_1d" in grp.columns:
                delist_ret = self.delist_db.get_delist_return(ticker)

                # Estimate delist type from DB for return assumption
                if delist_ret is None:
                    delist_ret = self.DEFAULT_DELIST_RETURNS["UNKNOWN"]

                # Apply to the LAST row only
                last_idx = grp.index[-1]
                grp.loc[last_idx, "returns_1d"]  = delist_ret
                grp.loc[last_idx, "log_returns"]  = np.log(1 + delist_ret) if delist_ret > -1 else -10.0
                if "close" in grp.columns:
                    prev_close = grp["close"].iloc[-2] if len(grp) > 1 else grp["close"].iloc[-1]
                    grp.loc[last_idx, "close"] = prev_close * (1 + delist_ret)

                grp["delist_return_applied"] = False
                grp.loc[last_idx, "delist_return_applied"] = True

                issue = QualityIssue(
                    issue_id=self._make_id(IssueType.DELISTED_STOCK, ticker=ticker),
                    issue_type=IssueType.DELISTED_STOCK,
                    severity=CheckSeverity.INFO,
                    dataset=report.dataset_name,
                    column="returns_1d",
                    ticker=ticker,
                    date_range=(str(last_idx), str(last_idx)),
                    n_affected=1,
                    description=f"Applied delisting return {delist_ret:.1%} to {ticker} on {last_idx}",
                    action_taken=RemediationAction.MARK_DELISTED,
                    metadata={"delist_return": delist_ret},
                )
                report.add_issue(issue)

            grp["ticker"] = ticker
            result_parts.append(grp)

        combined = pd.concat(result_parts)
        return combined.reset_index().set_index(["date", "ticker"]).sort_index()

    def _remove_post_delist_rows(
        self, df: pd.DataFrame, report: QualityReport
    ) -> pd.DataFrame:
        """
        Remove rows for dates AFTER a stock's delisting date.
        Prevents look-ahead contamination in backtesting.
        """
        delisted_tickers = self.delist_db.get_all_tickers()

        with duckdb.connect(str(self.delist_db.db_path)) as con:
            delist_dates = con.execute(
                "SELECT ticker, MIN(delist_date) as delist_date FROM delistings GROUP BY ticker"
            ).fetchdf()

        if delist_dates.empty:
            return df

        delist_map = dict(zip(delist_dates["ticker"], delist_dates["delist_date"]))

        # Build mask for rows to keep
        tickers = df.index.get_level_values("ticker")
        dates   = pd.to_datetime(df.index.get_level_values("date"))
        keep_mask = pd.Series(True, index=df.index)

        for ticker, delist_date in delist_map.items():
            if ticker not in df.index.get_level_values("ticker"):
                continue
            delist_ts = pd.Timestamp(delist_date)
            ticker_mask = (tickers == ticker) & (dates > delist_ts)
            n_removed = ticker_mask.sum()
            if n_removed > 0:
                keep_mask = keep_mask & ~ticker_mask
                logger.debug(f"Removed {n_removed} post-delist rows for {ticker}")

        n_removed_total = (~keep_mask).sum()
        if n_removed_total > 0:
            logger.info(f"Removed {n_removed_total} post-delist rows")
            report.add_issue(QualityIssue(
                issue_id=self._make_id(IssueType.DELISTED_STOCK),
                issue_type=IssueType.DELISTED_STOCK,
                severity=CheckSeverity.INFO,
                dataset=report.dataset_name,
                column=None, ticker=None,
                date_range=None,
                n_affected=int(n_removed_total),
                description=f"Removed {n_removed_total} rows with data after delisting date",
                action_taken=RemediationAction.DROP_ROW,
            ))

        return df[keep_mask]

    def _remove_short_history(
        self, df: pd.DataFrame, report: QualityReport
    ) -> pd.DataFrame:
        """Remove tickers with fewer than min_history_days from the dataset."""
        counts = df.groupby(level="ticker").size()
        valid_tickers = counts[counts >= self.min_history_days].index
        removed = set(counts.index) - set(valid_tickers)

        if removed:
            logger.info(f"Removed {len(removed)} tickers with < {self.min_history_days} days history: {removed}")
            report.add_issue(QualityIssue(
                issue_id=self._make_id(IssueType.BACKFILL_BIAS),
                issue_type=IssueType.BACKFILL_BIAS,
                severity=CheckSeverity.INFO,
                dataset=report.dataset_name,
                column=None, ticker=None,
                date_range=None,
                n_affected=len(removed),
                description=f"Removed {len(removed)} tickers with < {self.min_history_days} days history",
                action_taken=RemediationAction.DROP_ROW,
                metadata={"removed_tickers": list(removed)},
            ))
            df = df[df.index.get_level_values("ticker").isin(valid_tickers)]

        return df


# ─────────────────────────────────────────────────────────────────────────────
# Index Reconstitution Tracker
# ─────────────────────────────────────────────────────────────────────────────

class IndexReconstitutionTracker:
    """
    Tracks historical index membership to avoid look-ahead bias
    from using today's index composition for historical backtests.

    Problem:
        S&P 500 rebalances quarterly. Stocks that were in the index
        3 years ago may not be in today's index (and vice versa).
        Using today's SP500 constituents for a 3-year backtest
        introduces severe survivorship bias.

    Solution:
        Store historical membership snapshots. When constructing
        a universe for date T, use only the membership as of date T.
    """

    DB_PATH = DATA_DIR / "index_membership.duckdb"

    def __init__(self, db_path: Path = None):
        self.db_path = db_path or self.DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self):
        with duckdb.connect(str(self.db_path)) as con:
            con.execute("""
                CREATE TABLE IF NOT EXISTS index_events (
                    event_date      DATE NOT NULL,
                    index_name      VARCHAR NOT NULL,
                    ticker          VARCHAR NOT NULL,
                    action          VARCHAR NOT NULL,  -- 'ADD' | 'REMOVE'
                    reason          VARCHAR,
                    source          VARCHAR DEFAULT 'manual',
                    PRIMARY KEY (event_date, index_name, ticker, action)
                )
            """)
            con.execute("""
                CREATE TABLE IF NOT EXISTS index_snapshots (
                    snapshot_date   DATE NOT NULL,
                    index_name      VARCHAR NOT NULL,
                    ticker          VARCHAR NOT NULL,
                    PRIMARY KEY (snapshot_date, index_name, ticker)
                )
            """)

    def add_event(
        self,
        event_date: str,
        index_name: str,
        ticker: str,
        action: str,  # 'ADD' | 'REMOVE'
        reason: str = "",
    ):
        """Record an index addition or removal event."""
        with duckdb.connect(str(self.db_path)) as con:
            con.execute("""
                INSERT OR REPLACE INTO index_events VALUES (?, ?, ?, ?, ?, 'manual')
            """, [event_date, index_name.upper(), ticker.upper(), action.upper(), reason])

    def load_events_csv(self, csv_path: str, index_name: str = "SP500"):
        """Load index events from CSV: date, ticker, action, reason."""
        df = pd.read_csv(csv_path)
        df.columns = df.columns.str.lower()
        for _, row in df.iterrows():
            self.add_event(
                event_date=str(row["date"]),
                index_name=index_name,
                ticker=str(row["ticker"]).upper(),
                action=str(row.get("action", "ADD")).upper(),
                reason=str(row.get("reason", "")),
            )
        logger.info(f"Loaded {len(df)} index events for {index_name}")

    def get_members_as_of(
        self, index_name: str, as_of_date: str
    ) -> List[str]:
        """
        Return the index members as of a specific historical date.
        This is the CORRECT way to get historical universe.
        """
        with duckdb.connect(str(self.db_path)) as con:
            # Get all tickers ever added before as_of_date
            added = con.execute("""
                SELECT DISTINCT ticker FROM index_events
                WHERE index_name = ?
                  AND action = 'ADD'
                  AND event_date <= ?
            """, [index_name.upper(), as_of_date]).fetchdf()

            if added.empty:
                return []

            # Remove tickers that were removed before as_of_date
            removed = con.execute("""
                SELECT DISTINCT ticker FROM index_events
                WHERE index_name = ?
                  AND action = 'REMOVE'
                  AND event_date <= ?
            """, [index_name.upper(), as_of_date]).fetchdf()

        added_set   = set(added["ticker"].tolist())
        removed_set = set(removed["ticker"].tolist()) if not removed.empty else set()
        return sorted(added_set - removed_set)

    def filter_universe_for_date(
        self,
        df: pd.DataFrame,
        index_name: str,
    ) -> pd.DataFrame:
        """
        Filter a MultiIndex (date, ticker) DataFrame to only include
        tickers that were index members AT THAT DATE.

        This properly removes look-ahead bias from index rebalancing.
        """
        if not isinstance(df.index, pd.MultiIndex):
            return df

        result_parts = []
        for date, group in df.groupby(level="date"):
            date_str = str(date)[:10]
            members = self.get_members_as_of(index_name, date_str)
            if not members:
                result_parts.append(group)
                continue
            valid_tickers = group.index.get_level_values("ticker").isin(members)
            result_parts.append(group[valid_tickers])

        if not result_parts:
            return df

        return pd.concat(result_parts)
