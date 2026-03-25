"""
Cross-Sectional Normalizer
Operates across the ticker dimension at each point in time.

Methods:
  - Z-score normalization (subtract mean, divide by std)
  - Percentile rank (0–100)
  - Rank normalization (uniform distribution)
  - Winsorization (cap extreme values before normalizing)
  - Industry/sector-neutral normalization
  - MAD (Median Absolute Deviation) robust normalization
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from loguru import logger

from feature_engineering.base import FeatureBase, FeatureMeta


class CrossSectionalNormalizer(FeatureBase):
    """
    Normalizes features across the cross-section (all tickers) at each date.

    Operates on a MultiIndex (date, ticker) DataFrame.
    Adds normalized versions of specified feature columns.

    Output column naming:
        {col}_cs_zscore      : Cross-sectional Z-score
        {col}_cs_rank        : Uniform rank [0, 1]
        {col}_cs_pct         : Percentile rank [0, 100]
        {col}_cs_zscore_wins : Winsorized Z-score (±3σ capped)
    """

    GROUP = "normalization"
    SUBGROUP = "cross_sectional"

    def __init__(
        self,
        feature_cols: Optional[List[str]] = None,
        methods: List[str] = None,
        winsor_std: float = 3.0,
        min_stocks: int = 5,         # Min tickers per date for CS normalization
        sector_neutral: bool = False,
        sector_col: str = "sector",
        verbose: bool = False,
    ):
        super().__init__(verbose=verbose)
        self.feature_cols = feature_cols  # None = auto-detect factor columns
        self.methods = methods or ["zscore", "rank", "wins_zscore"]
        self.winsor_std = winsor_std
        self.min_stocks = min_stocks
        self.sector_neutral = sector_neutral
        self.sector_col = sector_col

    # ── Auto-detect feature columns ───────────────────────────────────────────

    def _get_feature_cols(self, df: pd.DataFrame) -> List[str]:
        if self.feature_cols:
            return [c for c in self.feature_cols if c in df.columns]
        # Auto: columns starting with fac_ or ti_ that are numeric
        return [
            c for c in df.columns
            if (c.startswith("fac_") or c.startswith("ti_"))
            and pd.api.types.is_numeric_dtype(df[c])
            and not c.endswith(("_rank", "_zscore", "_pct", "_wins"))
        ]

    # ── Main Compute ──────────────────────────────────────────────────────────

    def _compute(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Expects MultiIndex (date, ticker) DataFrame.
        Falls back to single-ticker mode gracefully.
        """
        is_multiindex = (
            isinstance(df.index, pd.MultiIndex)
            and "ticker" in df.index.names
        )

        if not is_multiindex:
            logger.debug("CrossSectionalNormalizer: single-ticker mode (no cross-section)")
            return df

        feature_cols = self._get_feature_cols(df)
        if not feature_cols:
            logger.warning("CrossSectionalNormalizer: no feature columns found to normalize")
            return df

        logger.debug(f"CS Normalizing {len(feature_cols)} columns across {df.index.get_level_values('ticker').nunique()} tickers")

        # ── Apply normalization per date ───────────────────────────────────────
        result_parts = []

        for date, group in df.groupby(level="date"):
            n_stocks = len(group)
            if n_stocks < self.min_stocks:
                result_parts.append(group)
                continue

            group = group.copy()

            for col in feature_cols:
                series = group[col]
                if series.isna().all():
                    continue

                if "zscore" in self.methods:
                    group[f"{col}_cs_zscore"] = self._cs_zscore(series)

                if "rank" in self.methods:
                    group[f"{col}_cs_rank"] = self._cs_rank(series)

                if "pct" in self.methods:
                    group[f"{col}_cs_pct"] = self._cs_percentile(series)

                if "wins_zscore" in self.methods:
                    group[f"{col}_cs_wins_zscore"] = self._cs_wins_zscore(series, self.winsor_std)

                if self.sector_neutral and self.sector_col in group.columns:
                    group[f"{col}_cs_sector_zscore"] = self._sector_neutral_zscore(
                        group, col, self.sector_col
                    )

            result_parts.append(group)

        return pd.concat(result_parts).sort_index()

    # ── Normalization Methods ─────────────────────────────────────────────────

    @staticmethod
    def _cs_zscore(series: pd.Series) -> pd.Series:
        """Standard cross-sectional Z-score."""
        valid = series.dropna()
        if len(valid) < 2:
            return pd.Series(np.nan, index=series.index)
        mu, sigma = valid.mean(), valid.std()
        if sigma < 1e-10:
            return pd.Series(0.0, index=series.index)
        return (series - mu) / sigma

    @staticmethod
    def _cs_rank(series: pd.Series) -> pd.Series:
        """Uniform rank normalization to [0, 1]."""
        return series.rank(pct=True, na_option="keep")

    @staticmethod
    def _cs_percentile(series: pd.Series) -> pd.Series:
        """Percentile rank to [0, 100]."""
        return series.rank(pct=True, na_option="keep") * 100

    @staticmethod
    def _cs_wins_zscore(series: pd.Series, n_std: float = 3.0) -> pd.Series:
        """Winsorized Z-score: cap at ±n_std before normalizing."""
        valid = series.dropna()
        if len(valid) < 2:
            return pd.Series(np.nan, index=series.index)
        mu, sigma = valid.mean(), valid.std()
        if sigma < 1e-10:
            return pd.Series(0.0, index=series.index)
        # Winsorize
        wins = series.clip(lower=mu - n_std * sigma, upper=mu + n_std * sigma)
        # Re-compute stats on winsorized
        mu2, sigma2 = wins.dropna().mean(), wins.dropna().std()
        return (wins - mu2) / (sigma2 + 1e-10)

    @staticmethod
    def _sector_neutral_zscore(group: pd.DataFrame, col: str, sector_col: str) -> pd.Series:
        """Z-score computed within sector, then globally re-scaled."""
        result = pd.Series(np.nan, index=group.index)
        for sector, sec_group in group.groupby(sector_col):
            vals = sec_group[col]
            if vals.dropna().shape[0] < 2:
                continue
            mu, sigma = vals.mean(), vals.std()
            if sigma < 1e-10:
                result.loc[sec_group.index] = 0.0
            else:
                result.loc[sec_group.index] = (vals - mu) / sigma
        return result

    # ── MAD Normalization ─────────────────────────────────────────────────────

    @staticmethod
    def mad_normalize(series: pd.Series) -> pd.Series:
        """
        Robust normalization using Median Absolute Deviation.
        Resistant to outliers. Used by many hedge funds.
        """
        median = series.median()
        mad = (series - median).abs().median()
        if mad < 1e-10:
            return series - median
        return (series - median) / (1.4826 * mad)  # 1.4826 = 1/Φ^(-1)(3/4)

    # ── Time-Series Z-score ───────────────────────────────────────────────────

    @staticmethod
    def rolling_zscore(
        df: pd.DataFrame,
        cols: List[str],
        window: int = 252,
    ) -> pd.DataFrame:
        """
        Add rolling time-series Z-score for a single ticker.
        Complement to cross-sectional normalization.
        """
        for col in cols:
            if col not in df.columns:
                continue
            s = df[col]
            mu = s.rolling(window).mean()
            sigma = s.rolling(window).std()
            df[f"{col}_ts_zscore"] = (s - mu) / (sigma + 1e-10)
        return df

    # ── Batch Normalize ───────────────────────────────────────────────────────

    @classmethod
    def batch_normalize(
        cls,
        df: pd.DataFrame,
        factor_cols: List[str],
        method: str = "wins_zscore",
    ) -> pd.DataFrame:
        """
        One-shot normalization of a panel DataFrame.
        Returns same DataFrame with normalized columns appended.
        """
        normalizer = cls(feature_cols=factor_cols, methods=[method])
        return normalizer.transform(df)


class TimeSeriesNormalizer:
    """
    Time-series (intra-ticker) normalization utilities.
    Separate from cross-sectional; applies per-ticker over time.
    """

    @staticmethod
    def rolling_zscore(
        series: pd.Series, window: int = 252
    ) -> pd.Series:
        mu = series.rolling(window, min_periods=window // 4).mean()
        sigma = series.rolling(window, min_periods=window // 4).std()
        return (series - mu) / (sigma + 1e-10)

    @staticmethod
    def rolling_percentile(
        series: pd.Series, window: int = 252
    ) -> pd.Series:
        """Rolling percentile rank within own history."""
        def _pct(x):
            return (x[:-1] < x[-1]).sum() / (len(x) - 1) * 100 if len(x) > 1 else 50.0
        return series.rolling(window).apply(_pct, raw=True)

    @staticmethod
    def min_max_scale(
        series: pd.Series, window: int = 252
    ) -> pd.Series:
        """Rolling min-max scaling to [0, 1]."""
        rolling_min = series.rolling(window).min()
        rolling_max = series.rolling(window).max()
        denom = rolling_max - rolling_min
        return (series - rolling_min) / (denom + 1e-10)

    @staticmethod
    def regime_normalize(
        series: pd.Series,
        regime: pd.Series,
    ) -> pd.Series:
        """
        Normalize within market regime.
        E.g., normalize momentum separately in bull/bear regimes.
        """
        result = pd.Series(np.nan, index=series.index)
        for reg_val in regime.dropna().unique():
            mask = regime == reg_val
            sub = series[mask]
            if sub.dropna().shape[0] < 10:
                continue
            mu, sigma = sub.mean(), sub.std()
            result[mask] = (sub - mu) / (sigma + 1e-10)
        return result
