"""
Data Quality Management — Base Classes & Shared Types
Phase 3: Data Quality Control

Provides foundation for:
  - Survival bias removal
  - Missing/outlier handling
  - Enhanced data versioning
  - Audit trail
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from typing import Any, ClassVar, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ─────────────────────────────────────────────────────────────────────────────
# Enums
# ─────────────────────────────────────────────────────────────────────────────

class CheckSeverity(str, Enum):
    INFO    = "INFO"
    WARNING = "WARNING"
    ERROR   = "ERROR"
    FATAL   = "FATAL"   # Blocks pipeline


class IssueType(str, Enum):
    # Missing data
    NULL_VALUE      = "NULL_VALUE"
    ALL_NULL_COL    = "ALL_NULL_COL"
    SPARSE_SERIES   = "SPARSE_SERIES"
    STALE_DATA      = "STALE_DATA"

    # Outliers
    PRICE_SPIKE     = "PRICE_SPIKE"
    EXTREME_RETURN  = "EXTREME_RETURN"
    ZERO_PRICE      = "ZERO_PRICE"
    NEG_PRICE       = "NEG_PRICE"
    VOLUME_ANOMALY  = "VOLUME_ANOMALY"
    OHLC_INVALID    = "OHLC_INVALID"

    # Survival bias
    DELISTED_STOCK  = "DELISTED_STOCK"
    SURVIVORSHIP    = "SURVIVORSHIP"
    BACKFILL_BIAS   = "BACKFILL_BIAS"
    INDEX_RECONST   = "INDEX_REBALANCE"

    # Structural
    DUPLICATE_ROW   = "DUPLICATE_ROW"
    FUTURE_DATE     = "FUTURE_DATE"
    GAP_IN_SERIES   = "GAP_IN_SERIES"
    SCHEMA_CHANGE   = "SCHEMA_CHANGE"


class RemediationAction(str, Enum):
    KEEP           = "KEEP"           # No action needed
    DROP_ROW       = "DROP_ROW"       # Remove the row
    DROP_COLUMN    = "DROP_COLUMN"    # Remove the column
    FFILL          = "FFILL"          # Forward fill
    INTERPOLATE    = "INTERPOLATE"    # Linear interpolation
    CLIP           = "CLIP"           # Clip to bounds
    WINSORIZE      = "WINSORIZE"      # Cap at percentile
    IMPUTE_MEDIAN  = "IMPUTE_MEDIAN"  # Fill with rolling median
    IMPUTE_MODEL   = "IMPUTE_MODEL"   # Model-based imputation
    FLAG_ONLY      = "FLAG_ONLY"      # Mark but don't fix
    MARK_DELISTED  = "MARK_DELISTED"  # Mark as delisted stock


# ─────────────────────────────────────────────────────────────────────────────
# Data Classes
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class QualityIssue:
    """A single data quality issue detected in a dataset."""
    issue_id:    str
    issue_type:  IssueType
    severity:    CheckSeverity
    dataset:     str
    column:      Optional[str]
    ticker:      Optional[str]
    date_range:  Optional[Tuple[str, str]]
    n_affected:  int
    description: str
    action_taken: RemediationAction
    metadata:    Dict[str, Any] = field(default_factory=dict)
    detected_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["issue_type"]   = self.issue_type.value
        d["severity"]     = self.severity.value
        d["action_taken"] = self.action_taken.value
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), default=str)


@dataclass
class QualityReport:
    """
    Comprehensive quality report for a dataset.
    Produced after running all quality checks + remediation.
    """
    run_id:       str
    dataset_name: str
    started_at:   datetime
    completed_at: Optional[datetime] = None

    # Counts
    n_rows_input:    int = 0
    n_rows_output:   int = 0
    n_tickers_input: int = 0
    n_tickers_output:int = 0
    n_dates_input:   int = 0
    n_dates_output:  int = 0

    # Issues
    issues:       List[QualityIssue] = field(default_factory=list)
    checks_run:   int = 0
    checks_passed:int = 0
    checks_failed:int = 0

    # Flags
    survival_bias_removed: bool = False
    n_delisted_removed:    int = 0
    n_survivorship_flags:  int = 0

    # Missing / Outlier
    n_nulls_before:  int = 0
    n_nulls_after:   int = 0
    n_outliers_fixed:int = 0
    n_rows_dropped:  int = 0

    # Overall gate
    passed: bool = True

    def add_issue(self, issue: QualityIssue):
        self.issues.append(issue)
        if issue.severity == CheckSeverity.FATAL:
            self.passed = False

    def error_issues(self) -> List[QualityIssue]:
        return [i for i in self.issues if i.severity in (CheckSeverity.ERROR, CheckSeverity.FATAL)]

    def by_type(self, issue_type: IssueType) -> List[QualityIssue]:
        return [i for i in self.issues if i.issue_type == issue_type]

    def summary_dict(self) -> Dict:
        return {
            "run_id": self.run_id,
            "dataset": self.dataset_name,
            "passed": self.passed,
            "rows": {"input": self.n_rows_input, "output": self.n_rows_output,
                     "dropped": self.n_rows_dropped},
            "tickers": {"input": self.n_tickers_input, "output": self.n_tickers_output},
            "checks": {"run": self.checks_run, "passed": self.checks_passed,
                       "failed": self.checks_failed},
            "survival_bias": {"removed": self.survival_bias_removed,
                              "delisted": self.n_delisted_removed,
                              "survivorship_flags": self.n_survivorship_flags},
            "data_quality": {"nulls_before": self.n_nulls_before,
                             "nulls_after": self.n_nulls_after,
                             "outliers_fixed": self.n_outliers_fixed},
            "issue_count": len(self.issues),
            "errors": len(self.error_issues()),
        }

    def __str__(self) -> str:
        icon = "✅" if self.passed else "❌"
        s = self.summary_dict()
        return (
            f"{icon} QualityReport[{self.dataset_name}]\n"
            f"  Rows: {s['rows']['input']} → {s['rows']['output']} "
            f"(dropped {s['rows']['dropped']})\n"
            f"  Checks: {s['checks']['passed']}/{s['checks']['run']} passed\n"
            f"  Issues: {s['issue_count']} total, {s['errors']} errors\n"
            f"  Nulls:  {s['data_quality']['nulls_before']} → {s['data_quality']['nulls_after']}\n"
            f"  Outliers fixed: {s['data_quality']['outliers_fixed']}\n"
            f"  Survival bias removed: {s['survival_bias']['removed']}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Base Quality Checker
# ─────────────────────────────────────────────────────────────────────────────

class QualityCheckerBase:
    """Abstract base for all quality checkers."""

    CHECKER_NAME: ClassVar[str] = "base"

    def __init__(self, strict: bool = False):
        self.strict = strict  # If True, ERROR → FATAL

    def _severity(self, base: CheckSeverity) -> CheckSeverity:
        if self.strict and base == CheckSeverity.ERROR:
            return CheckSeverity.FATAL
        return base

    def _make_id(self, issue_type: IssueType, col: str = "", ticker: str = "") -> str:
        parts = [self.CHECKER_NAME, issue_type.value, col, ticker]
        return "_".join(p for p in parts if p)

    def check(self, df: pd.DataFrame, report: QualityReport) -> pd.DataFrame:
        raise NotImplementedError
