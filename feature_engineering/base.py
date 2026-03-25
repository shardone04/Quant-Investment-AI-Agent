"""
Feature Engineering - Base Classes & Utilities
All feature calculators inherit from FeatureBase.
"""
from __future__ import annotations

import hashlib
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import ClassVar, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger


# ─────────────────────────────────────────────────────────────────────────────
# Feature Metadata
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class FeatureMeta:
    """Describes a single engineered feature."""
    name: str
    group: str                          # "technical" | "factor" | "timeseries"
    subgroup: str                       # "momentum" | "volatility" | etc.
    description: str
    lookback_days: int                  # Minimum history required
    is_normalized: bool = False
    unit: str = ""                      # "ratio" | "%" | "days" | ""
    tags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {k: v for k, v in self.__dict__.items()}


# ─────────────────────────────────────────────────────────────────────────────
# Base Calculator
# ─────────────────────────────────────────────────────────────────────────────

class FeatureBase(ABC):
    """
    Abstract base for all feature calculators.

    Contract:
        - Input:  pd.DataFrame indexed by date, single ticker
        - Output: pd.DataFrame with same index, new feature columns appended
        - Never modifies input in place
        - Logs timing and column counts
    """

    GROUP: ClassVar[str] = "base"
    SUBGROUP: ClassVar[str] = "base"
    MIN_PERIODS: ClassVar[int] = 1

    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self._feature_registry: List[FeatureMeta] = []

    # ── Public API ────────────────────────────────────────────────────────────

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute features and return enriched DataFrame.
        Safe wrapper around _compute() with timing and logging.
        """
        if df.empty:
            logger.warning(f"{self.__class__.__name__}: empty input")
            return df

        n_before = len(df.columns)
        t0 = time.perf_counter()

        try:
            result = self._compute(df.copy())
        except Exception as e:
            logger.error(f"{self.__class__.__name__}.transform failed: {e}")
            raise

        elapsed = (time.perf_counter() - t0) * 1000
        n_new = len(result.columns) - n_before

        if self.verbose or n_new > 0:
            logger.debug(
                f"  {self.__class__.__name__}: +{n_new} features "
                f"({len(result)} rows, {elapsed:.1f}ms)"
            )
        return result

    @abstractmethod
    def _compute(self, df: pd.DataFrame) -> pd.DataFrame:
        """Implement feature computation here. Receives a copy of input."""
        ...

    def feature_names(self) -> List[str]:
        """Return list of feature column names this calculator produces."""
        return [f.name for f in self._feature_registry]

    def register(self, meta: FeatureMeta):
        self._feature_registry.append(meta)

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _ensure_sorted(df: pd.DataFrame) -> pd.DataFrame:
        return df.sort_index() if not df.index.is_monotonic_increasing else df

    @staticmethod
    def _true_range(df: pd.DataFrame) -> pd.Series:
        """True Range: max(H-L, |H-prev_C|, |L-prev_C|)"""
        h, l, c = df["high"], df["low"], df["close"]
        prev_c = c.shift(1)
        tr = pd.concat([
            h - l,
            (h - prev_c).abs(),
            (l - prev_c).abs(),
        ], axis=1).max(axis=1)
        return tr

    @staticmethod
    def _ema(series: pd.Series, span: int) -> pd.Series:
        return series.ewm(span=span, adjust=False).mean()

    @staticmethod
    def _rma(series: pd.Series, period: int) -> pd.Series:
        """Wilder's smoothing (RMA) — used in RSI, ATR, ADX."""
        alpha = 1.0 / period
        return series.ewm(alpha=alpha, adjust=False).mean()

    @staticmethod
    def _zscore(series: pd.Series, window: int) -> pd.Series:
        mu = series.rolling(window).mean()
        sigma = series.rolling(window).std()
        return (series - mu) / (sigma + 1e-10)

    @staticmethod
    def _percentile_rank(series: pd.Series, window: int) -> pd.Series:
        """Rolling percentile rank (0–100)."""
        def _rank(x):
            if len(x) < 2:
                return 50.0
            return (x < x.iloc[-1]).sum() / (len(x) - 1) * 100
        return series.rolling(window).apply(_rank, raw=False)


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline: chain multiple calculators
# ─────────────────────────────────────────────────────────────────────────────

class FeaturePipeline:
    """
    Chains multiple FeatureBase calculators in sequence.

    Usage:
        pipeline = FeaturePipeline([
            TechnicalIndicators(),
            FactorCalculator(),
            TimeSeriesFeatures(),
            CrossSectionalNormalizer(),
        ])
        features_df = pipeline.run(prices_df, group_by_ticker=True)
    """

    def __init__(self, calculators: List[FeatureBase]):
        self.calculators = calculators

    def run(
        self,
        df: pd.DataFrame,
        group_by_ticker: bool = True,
    ) -> pd.DataFrame:
        """
        Run the full pipeline.

        Args:
            df: If group_by_ticker=True, expects MultiIndex (date, ticker).
                Otherwise, single-ticker DataFrame indexed by date.
        """
        if group_by_ticker:
            return self._run_grouped(df)
        return self._run_single(df)

    def _run_single(self, df: pd.DataFrame) -> pd.DataFrame:
        result = df
        for calc in self.calculators:
            result = calc.transform(result)
        return result

    def _run_grouped(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply per-ticker calculators, then cross-sectional ones."""
        from feature_engineering.normalization.cross_sectional import CrossSectionalNormalizer

        # Split into per-ticker vs cross-sectional calculators
        per_ticker = [c for c in self.calculators if not isinstance(c, CrossSectionalNormalizer)]
        cross_sec  = [c for c in self.calculators if isinstance(c, CrossSectionalNormalizer)]

        # ── Per-ticker: apply independently ───────────────────────────────────
        tickers = df.index.get_level_values("ticker").unique() if "ticker" in df.index.names else [None]
        ticker_dfs = []

        for ticker in tickers:
            if ticker is not None:
                grp = df.xs(ticker, level="ticker").copy()
            else:
                grp = df.copy()

            for calc in per_ticker:
                grp = calc.transform(grp)

            if ticker is not None:
                grp["ticker"] = ticker
            ticker_dfs.append(grp)

        combined = pd.concat(ticker_dfs)
        if "ticker" in combined.columns:
            combined = combined.reset_index().set_index(["date", "ticker"]).sort_index()

        # ── Cross-sectional: operate across all tickers at each date ──────────
        for calc in cross_sec:
            combined = calc.transform(combined)

        return combined

    def feature_catalog(self) -> pd.DataFrame:
        """Return a DataFrame cataloging all features this pipeline produces."""
        rows = []
        for calc in self.calculators:
            for meta in calc._feature_registry:
                rows.append(meta.to_dict())
        return pd.DataFrame(rows)
