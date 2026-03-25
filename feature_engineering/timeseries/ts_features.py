"""
Time-Series Feature Engineering
Extracts statistical structure from return/price time series:

  1. Autocorrelation features (Ljung-Box, ACF at lags 1/5/10/21)
  2. Volatility clustering (GARCH-proxy, vol-of-vol, persistence)
  3. Regime features (Hidden Markov proxy, drawdown state, trend strength)
  4. Fractional integration / long memory (Hurst exponent)
  5. Distributional features (skew, kurtosis, tail ratios)
  6. Structural breaks (CUSUM, variance ratio)
  7. Seasonality (day-of-week, month effects)
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from loguru import logger

from feature_engineering.base import FeatureBase, FeatureMeta


class TimeSeriesFeatures(FeatureBase):
    """
    Extract time-series statistical features from return series.

    Output prefix: ts_
        ts_acf_{lag}         : Autocorrelation at lag n
        ts_acf_abs_{lag}     : Autocorrelation of absolute returns (vol clustering)
        ts_lb_stat           : Ljung-Box Q statistic (10 lags)
        ts_vol_cluster       : Volatility clustering index
        ts_vol_persistence   : Vol persistence (EWMA vs realized)
        ts_hurst             : Hurst exponent (long-memory test)
        ts_skew_{window}     : Rolling skewness
        ts_kurt_{window}     : Rolling kurtosis (excess)
        ts_tail_ratio        : 95th / 5th percentile (tail asymmetry)
        ts_calmar            : Calmar ratio (return / max drawdown)
        ts_sortino           : Sortino ratio (return / semi-std)
        ts_omega             : Omega ratio
        ts_pain_index        : Average drawdown pain
        ts_drawdown_pct      : Current drawdown
        ts_drawdown_days     : Days in drawdown
        ts_regime_vol        : Vol regime (low/mid/high)
        ts_regime_trend      : Trend regime (bull/bear/flat)
        ts_dow_{0..4}        : Day-of-week return dummies
        ts_variance_ratio    : Lo-MacKinlay variance ratio
    """

    GROUP = "timeseries"
    SUBGROUP = "statistical"
    MIN_PERIODS = 252

    ACF_LAGS = [1, 2, 3, 5, 10, 21]
    WINDOWS  = [21, 63, 126, 252]

    def __init__(
        self,
        acf_lags: List[int] = None,
        windows: List[int] = None,
        compute_hurst: bool = True,
        compute_seasonality: bool = True,
        verbose: bool = False,
    ):
        super().__init__(verbose=verbose)
        self.acf_lags = acf_lags or self.ACF_LAGS
        self.windows  = windows  or self.WINDOWS
        self.compute_hurst       = compute_hurst
        self.compute_seasonality = compute_seasonality
        self._register_all()

    def _register_all(self):
        specs = [
            ("ts_acf_1",           "autocorrelation",  "Return autocorrelation lag 1",              5),
            ("ts_acf_5",           "autocorrelation",  "Return autocorrelation lag 5",             10),
            ("ts_acf_abs_1",       "volatility",       "Absolute return AC lag 1 (vol clustering)", 5),
            ("ts_vol_cluster",     "volatility",       "Volatility clustering index",              21),
            ("ts_vol_persistence", "volatility",       "EWMA vs realized vol ratio",               63),
            ("ts_hurst",           "long_memory",      "Hurst exponent (0.5=random, >0.5=trend)",  100),
            ("ts_skew_63",         "distribution",     "63-day rolling skewness",                  63),
            ("ts_kurt_63",         "distribution",     "63-day rolling excess kurtosis",           63),
            ("ts_tail_ratio",      "distribution",     "Tail ratio (right/left tail)",              63),
            ("ts_drawdown_pct",    "drawdown",         "Current drawdown from rolling peak",         1),
            ("ts_drawdown_days",   "drawdown",         "Consecutive days in drawdown",               1),
            ("ts_pain_index",      "drawdown",         "Pain index (avg drawdown depth)",          252),
            ("ts_calmar",          "risk_adjusted",    "Calmar ratio (252d return / max DD)",      252),
            ("ts_sortino",         "risk_adjusted",    "Sortino ratio (252d)",                     252),
            ("ts_omega",           "risk_adjusted",    "Omega ratio (252d)",                       252),
            ("ts_variance_ratio",  "structure",        "Lo-MacKinlay variance ratio (2 vs 1)",      16),
            ("ts_regime_vol",      "regime",           "Vol regime: low/mid/high",                  63),
            ("ts_regime_trend",    "regime",           "Trend regime: bull/bear/flat",              63),
        ]
        for name, subgroup, desc, lookback in specs:
            self.register(FeatureMeta(
                name=name, group=self.GROUP, subgroup=subgroup,
                description=desc, lookback_days=lookback,
            ))

    # ── Main Compute ──────────────────────────────────────────────────────────

    def _compute(self, df: pd.DataFrame) -> pd.DataFrame:
        df = self._ensure_sorted(df)

        close   = df["close"]
        ret     = np.log(close / close.shift(1)).fillna(0)
        abs_ret = ret.abs()

        df = self._autocorrelation_features(df, ret, abs_ret)
        df = self._volatility_clustering(df, ret)
        df = self._distributional_features(df, ret)
        df = self._drawdown_features(df, close, ret)
        df = self._risk_adjusted_returns(df, close, ret)
        df = self._variance_ratio(df, ret)
        df = self._regime_features(df, close, ret)

        if self.compute_hurst:
            df = self._hurst_exponent(df, ret)

        if self.compute_seasonality:
            df = self._seasonality_features(df, ret)

        return df

    # ── 1. Autocorrelation ────────────────────────────────────────────────────

    def _autocorrelation_features(
        self, df: pd.DataFrame, ret: pd.Series, abs_ret: pd.Series
    ) -> pd.DataFrame:
        """Rolling autocorrelation at multiple lags."""
        window = 63  # Use 63-day window for rolling AC

        for lag in self.acf_lags:
            # Return AC
            df[f"ts_acf_{lag}"] = ret.rolling(window).apply(
                lambda x: pd.Series(x).autocorr(lag=lag) if len(x) > lag + 5 else np.nan,
                raw=False,
            )
            # Absolute return AC (volatility clustering proxy)
            df[f"ts_acf_abs_{lag}"] = abs_ret.rolling(window).apply(
                lambda x: pd.Series(x).autocorr(lag=lag) if len(x) > lag + 5 else np.nan,
                raw=False,
            )
            # Squared return AC (GARCH effect)
            df[f"ts_acf_sq_{lag}"] = (ret ** 2).rolling(window).apply(
                lambda x: pd.Series(x).autocorr(lag=lag) if len(x) > lag + 5 else np.nan,
                raw=False,
            )

        # Ljung-Box Q statistic proxy: sum of squared AC coefficients
        acf_cols = [f"ts_acf_{lag}" for lag in self.acf_lags if f"ts_acf_{lag}" in df.columns]
        if acf_cols:
            n = len(df)
            lb_stat = sum(
                df[col] ** 2 / (n - lag)
                for col, lag in zip(acf_cols, self.acf_lags)
                if col in df.columns
            ) * n * (n + 2)
            df["ts_lb_stat"] = lb_stat

        return df

    # ── 2. Volatility Clustering ──────────────────────────────────────────────

    def _volatility_clustering(self, df: pd.DataFrame, ret: pd.Series) -> pd.DataFrame:
        """
        Volatility clustering: large moves tend to follow large moves.
        Measured via:
          - AC of squared/absolute returns
          - GARCH(1,1) variance proxy
          - Vol-of-vol
        """
        abs_ret = ret.abs()

        # Clustering index: mean AC of abs returns at lags 1–5
        abs_acf_cols = [f"ts_acf_abs_{lag}" for lag in [1, 2, 3, 4, 5] if f"ts_acf_abs_{lag}" in df.columns]
        if abs_acf_cols:
            df["ts_vol_cluster"] = df[abs_acf_cols].mean(axis=1)

        # GARCH(1,1) variance proxy using EWMA recursion
        # σ²_t = λ·σ²_{t-1} + (1-λ)·r²_{t-1}
        lambda_ = 0.94  # RiskMetrics standard
        ewma_var = ret.pow(2).ewm(alpha=1 - lambda_, adjust=False).mean()
        realized_var_20 = ret.pow(2).rolling(20).mean()
        df["ts_ewma_vol"] = np.sqrt(ewma_var * 252)

        # Vol persistence: EWMA smoothness vs realized vol
        df["ts_vol_persistence"] = (
            np.sqrt(ewma_var) / (np.sqrt(realized_var_20) + 1e-10)
        )

        # Vol of Vol: rolling std of realized vol
        rvol_20 = ret.rolling(20).std() * np.sqrt(252)
        df["ts_vol_of_vol"] = rvol_20.rolling(63).std()

        # Up-volatility vs Down-volatility ratio
        up_vol   = ret.where(ret > 0, 0).rolling(63).std() * np.sqrt(252)
        down_vol = ret.where(ret < 0, 0).rolling(63).std() * np.sqrt(252)
        df["ts_vol_asymmetry"] = up_vol / (down_vol + 1e-10)

        # Variance ratio of vol: short-term vs long-term
        df["ts_vol_ratio_short_long"] = (
            ret.rolling(10).std() / (ret.rolling(63).std() + 1e-10)
        )

        return df

    # ── 3. Distributional Features ────────────────────────────────────────────

    def _distributional_features(self, df: pd.DataFrame, ret: pd.Series) -> pd.DataFrame:
        """Rolling higher-order moments and tail statistics."""
        for window in [21, 63, 126]:
            df[f"ts_skew_{window}"]  = ret.rolling(window).skew()
            df[f"ts_kurt_{window}"]  = ret.rolling(window).kurt()

        # Tail ratio: 95th pctile / abs(5th pctile)
        q95 = ret.rolling(252).quantile(0.95)
        q05 = ret.rolling(252).quantile(0.05).abs()
        df["ts_tail_ratio"] = q95 / (q05 + 1e-10)

        # Gain-pain ratio: sum positive / sum |negative| returns
        gain_63  = ret.where(ret > 0, 0).rolling(63).sum()
        pain_63  = ret.where(ret < 0, 0).rolling(63).sum().abs()
        df["ts_gain_pain_63"] = gain_63 / (pain_63 + 1e-10)

        # Percent positive days (win rate)
        df["ts_win_rate_63"]  = (ret > 0).rolling(63).mean()
        df["ts_win_rate_252"] = (ret > 0).rolling(252).mean()

        # Hit ratio weighted by magnitude
        avg_win  = ret.where(ret > 0, np.nan).rolling(63).mean()
        avg_loss = ret.where(ret < 0, np.nan).rolling(63).mean().abs()
        df["ts_win_loss_ratio"] = avg_win / (avg_loss + 1e-10)

        return df

    # ── 4. Drawdown Features ──────────────────────────────────────────────────

    def _drawdown_features(
        self, df: pd.DataFrame, close: pd.Series, ret: pd.Series
    ) -> pd.DataFrame:
        """Drawdown depth, duration, and pain statistics."""

        # Current drawdown
        rolling_max = close.expanding().max()
        dd = close / rolling_max - 1
        df["ts_drawdown_pct"] = dd

        # Days in drawdown
        in_dd = (dd < 0).astype(int)
        dd_days = in_dd.groupby((in_dd == 0).cumsum()).cumcount()
        df["ts_drawdown_days"] = dd_days

        # Max drawdown over 252 days
        def _max_dd(series):
            rolling_max = series.expanding().max()
            return (series / rolling_max - 1).min()

        df["ts_max_dd_252"] = close.rolling(252).apply(
            lambda x: _max_dd(pd.Series(x)), raw=False
        )

        # Pain index: mean drawdown over 252 days
        df["ts_pain_index"] = dd.rolling(252).mean()

        # Ulcer index: sqrt(mean of squared drawdowns)
        df["ts_ulcer_index"] = np.sqrt((dd ** 2).rolling(252).mean())

        # Recovery factor: total return / max drawdown
        cum_ret_252 = ret.rolling(252).sum()
        df["ts_recovery_factor"] = cum_ret_252 / (df["ts_max_dd_252"].abs() + 1e-10)

        return df

    # ── 5. Risk-Adjusted Returns ──────────────────────────────────────────────

    def _risk_adjusted_returns(
        self, df: pd.DataFrame, close: pd.Series, ret: pd.Series
    ) -> pd.DataFrame:
        """Calmar, Sortino, Omega ratios on rolling windows."""
        ann_ret = ret.rolling(252).sum()
        rvol    = ret.rolling(252).std() * np.sqrt(252)

        # Sharpe (0% risk-free rate for simplicity)
        df["ts_sharpe_252"] = ann_ret / (rvol + 1e-10)

        # Calmar: annualized return / max drawdown
        max_dd = df.get("ts_max_dd_252", close.rolling(252).apply(
            lambda x: (pd.Series(x) / pd.Series(x).expanding().max() - 1).min(), raw=False
        ))
        df["ts_calmar"] = ann_ret / (max_dd.abs() + 1e-10)

        # Sortino: return / downside deviation
        downside_ret = ret.where(ret < 0, 0)
        semi_std = downside_ret.rolling(252).std() * np.sqrt(252)
        df["ts_sortino"] = ann_ret / (semi_std + 1e-10)

        # Omega: sum of gains / sum of losses
        gains  = ret.where(ret > 0, 0).rolling(252).sum()
        losses = ret.where(ret < 0, 0).rolling(252).sum().abs()
        df["ts_omega"] = gains / (losses + 1e-10)

        # Treynor (requires beta — skip if not available)
        if "fac_lvol_beta" in df.columns:
            df["ts_treynor"] = ann_ret / (df["fac_lvol_beta"].abs() + 1e-10)

        return df

    # ── 6. Variance Ratio Test ────────────────────────────────────────────────

    def _variance_ratio(self, df: pd.DataFrame, ret: pd.Series) -> pd.DataFrame:
        """
        Lo-MacKinlay (1988) variance ratio test.
        VR(q) = Var(q-period return) / (q * Var(1-period return))
        VR > 1: positive serial correlation (momentum)
        VR < 1: negative serial correlation (mean reversion)
        """
        for q in [2, 4, 8, 16]:
            q_ret  = ret.rolling(q).sum()
            var_1  = ret.rolling(252).var()
            var_q  = q_ret.rolling(252).var()
            df[f"ts_variance_ratio_{q}"] = var_q / (q * var_1 + 1e-10)

        # Primary variance ratio (most commonly used)
        df["ts_variance_ratio"] = df.get("ts_variance_ratio_2", np.nan)

        return df

    # ── 7. Hurst Exponent ─────────────────────────────────────────────────────

    def _hurst_exponent(self, df: pd.DataFrame, ret: pd.Series) -> pd.DataFrame:
        """
        Rolling Hurst exponent using R/S analysis.
        H > 0.5: trending / persistent (momentum works)
        H = 0.5: random walk (Brownian motion)
        H < 0.5: mean-reverting (anti-persistent)
        """
        def _hurst_rs(x: np.ndarray) -> float:
            """R/S Hurst exponent for a 1D array."""
            if len(x) < 20:
                return np.nan
            n = len(x)
            lags = [n // 8, n // 4, n // 2, n]
            lags = [l for l in lags if l >= 8]

            rs_vals = []
            for lag in lags:
                sub = x[:lag]
                mean = np.mean(sub)
                deviations = np.cumsum(sub - mean)
                R = np.max(deviations) - np.min(deviations)
                S = np.std(sub, ddof=1)
                if S > 0:
                    rs_vals.append((lag, R / S))

            if len(rs_vals) < 2:
                return np.nan
            try:
                lags_log = np.log([r[0] for r in rs_vals])
                rs_log   = np.log([r[1] for r in rs_vals])
                slope, *_ = np.polyfit(lags_log, rs_log, 1)
                return float(np.clip(slope, 0, 1))
            except Exception:
                return np.nan

        window = 120  # Rolling window for Hurst estimation
        df["ts_hurst"] = ret.rolling(window).apply(_hurst_rs, raw=True)

        # Hurst-based regime: trending vs mean-reverting
        df["ts_hurst_regime"] = np.where(
            df["ts_hurst"] > 0.55, "trending",
            np.where(df["ts_hurst"] < 0.45, "mean_reverting", "random_walk")
        )

        return df

    # ── 8. Regime Detection ───────────────────────────────────────────────────

    def _regime_features(
        self, df: pd.DataFrame, close: pd.Series, ret: pd.Series
    ) -> pd.DataFrame:
        """Hidden Markov-inspired regime proxies."""
        rvol_20 = ret.rolling(20).std() * np.sqrt(252)

        # Vol regime (terciles of 1-year vol distribution)
        vol_rank = rvol_20.rank(pct=True)
        df["ts_regime_vol"] = pd.cut(
            vol_rank,
            bins=[0, 0.33, 0.67, 1.0],
            labels=["low_vol", "mid_vol", "high_vol"],
        )

        # Trend regime: dual moving average
        sma_20  = close.rolling(20).mean()
        sma_63  = close.rolling(63).mean()
        df["ts_regime_trend"] = np.where(
            (close > sma_20) & (sma_20 > sma_63), "bull",
            np.where((close < sma_20) & (sma_20 < sma_63), "bear", "flat")
        )

        # Return dispersion (gap from moving average)
        df["ts_price_gap_20"] = (close / sma_20 - 1)
        df["ts_price_gap_63"] = (close / sma_63 - 1)

        # Momentum regime: 3-month return
        df["ts_momentum_regime"] = np.where(
            ret.rolling(63).sum() > 0.05, "strong_up",
            np.where(ret.rolling(63).sum() < -0.05, "strong_down", "neutral")
        )

        return df

    # ── 9. Seasonality ────────────────────────────────────────────────────────

    def _seasonality_features(self, df: pd.DataFrame, ret: pd.Series) -> pd.DataFrame:
        """Calendar / seasonality features."""
        idx = df.index

        # Day of week
        if hasattr(idx, "dayofweek"):
            df["ts_dow"] = idx.dayofweek  # 0=Mon, 4=Fri
            for dow in range(5):
                df[f"ts_dow_{dow}"] = (idx.dayofweek == dow).astype(np.int8)

        # Month of year
        if hasattr(idx, "month"):
            df["ts_month"] = idx.month
            # January effect, sell-in-May, etc.
            df["ts_month_jan"]  = (idx.month == 1).astype(np.int8)
            df["ts_month_may"]  = (idx.month == 5).astype(np.int8)
            df["ts_month_oct"]  = (idx.month == 10).astype(np.int8)
            df["ts_month_dec"]  = (idx.month == 12).astype(np.int8)

        # Quarter end (window-dressing effect)
        if hasattr(idx, "is_quarter_end"):
            df["ts_quarter_end"]   = idx.is_quarter_end.astype(np.int8)
            df["ts_quarter_start"] = idx.is_quarter_start.astype(np.int8)

        # Turn-of-month effect (last 3 / first 3 days)
        if hasattr(idx, "day") and hasattr(idx, "days_in_month"):
            tom_start = idx.day <= 3
            tom_end   = idx.day >= (idx.days_in_month - 2)
            df["ts_turn_of_month"] = (tom_start | tom_end).astype(np.int8)

        return df
