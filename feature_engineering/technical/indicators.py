"""
Technical Indicators
Implements: RSI, MACD, Bollinger Bands, ATR, ADX, Stochastic,
            Ichimoku, OBV, VWAP, Keltner, Donchian, CMF, MFI
All calculations are pure-pandas/numpy — no TA-Lib dependency.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger

from feature_engineering.base import FeatureBase, FeatureMeta


class TechnicalIndicators(FeatureBase):
    """
    Full suite of technical indicators.

    Required input columns: close, high, low, volume  (open optional)
    All indicator parameters are configurable at init.

    Output columns (prefix = 'ti_'):
        RSI family:   ti_rsi_7/14/21
        MACD family:  ti_macd, ti_macd_signal, ti_macd_hist, ti_macd_cross_bull/bear
        Bollinger:    ti_bb_upper/mid/lower, ti_bb_pct, ti_bb_width, ti_bb_squeeze
        ATR family:   ti_atr_14, ti_atr_pct, ti_natr
        ADX family:   ti_adx, ti_plus_di, ti_minus_di, ti_adx_trend_strength
        Stochastic:   ti_stoch_k, ti_stoch_d, ti_stoch_signal
        Momentum:     ti_mom_10/20, ti_roc_10/20, ti_cci_20
        Volume:       ti_obv, ti_obv_zscore, ti_cmf_20, ti_mfi_14, ti_vwap_dev
        Ichimoku:     ti_ich_conv, ti_ich_base, ti_ich_span_a, ti_ich_span_b, ti_ich_signal
        Keltner:      ti_kc_upper, ti_kc_lower, ti_kc_pct
        Donchian:     ti_dc_upper/lower/mid_20/55
        Regime:       ti_trend_regime, ti_vol_regime
    """

    GROUP = "technical"
    SUBGROUP = "indicators"
    MIN_PERIODS = 200  # Need 200 bars for SMA-200 in regime detection

    def __init__(
        self,
        rsi_periods: List[int] = None,
        macd_params: Tuple[int, int, int] = (12, 26, 9),
        bb_period: int = 20,
        bb_std: float = 2.0,
        atr_period: int = 14,
        adx_period: int = 14,
        stoch_k: int = 14,
        stoch_d: int = 3,
        verbose: bool = False,
    ):
        super().__init__(verbose=verbose)
        self.rsi_periods = rsi_periods or [7, 14, 21]
        self.macd_fast, self.macd_slow, self.macd_signal = macd_params
        self.bb_period = bb_period
        self.bb_std = bb_std
        self.atr_period = atr_period
        self.adx_period = adx_period
        self.stoch_k = stoch_k
        self.stoch_d = stoch_d
        self._register_all()

    # ── Registration ─────────────────────────────────────────────────────────

    def _register_all(self):
        specs = [
            ("ti_rsi_14",         "momentum",    "RSI 14-period",                         14),
            ("ti_macd",           "momentum",    "MACD line (12,26,9)",                   26),
            ("ti_macd_hist",      "momentum",    "MACD histogram",                        26),
            ("ti_macd_cross_bull","momentum",    "MACD bullish crossover signal",         26),
            ("ti_bb_pct",         "volatility",  "Bollinger %B position",                 20),
            ("ti_bb_width",       "volatility",  "Bollinger Band width (normalized)",     20),
            ("ti_bb_squeeze",     "volatility",  "BB squeeze (below 25th pctl width)",    20),
            ("ti_atr_14",         "volatility",  "Average True Range 14",                 14),
            ("ti_natr",           "volatility",  "Normalized ATR (ATR/close %)",          14),
            ("ti_adx",            "trend",       "ADX trend strength",                    28),
            ("ti_plus_di",        "trend",       "+DI directional indicator",             28),
            ("ti_minus_di",       "trend",       "-DI directional indicator",             28),
            ("ti_stoch_k",        "momentum",    "Stochastic %K",                         14),
            ("ti_stoch_d",        "momentum",    "Stochastic %D (3-day MA of %K)",        17),
            ("ti_obv",            "volume",      "On-Balance Volume",                      1),
            ("ti_obv_zscore",     "volume",      "OBV rolling z-score (20d)",             20),
            ("ti_cmf_20",         "volume",      "Chaikin Money Flow 20",                 20),
            ("ti_mfi_14",         "volume",      "Money Flow Index 14",                   14),
            ("ti_cci_20",         "momentum",    "Commodity Channel Index 20",            20),
            ("ti_vwap_dev",       "price",       "Deviation from 20d VWAP",               20),
            ("ti_ich_signal",     "trend",       "Ichimoku cloud signal (+1/0/-1)",       52),
            ("ti_trend_regime",   "regime",      "Trend regime: up/down/sideways",       200),
            ("ti_vol_regime",     "regime",      "Volatility regime: low/mid/high",       63),
        ]
        for name, subgroup, desc, lookback in specs:
            self.register(FeatureMeta(
                name=name, group=self.GROUP, subgroup=subgroup,
                description=desc, lookback_days=lookback,
            ))

    # ── Main Compute ──────────────────────────────────────────────────────────

    def _compute(self, df: pd.DataFrame) -> pd.DataFrame:
        df = self._ensure_sorted(df)
        df = self._validate_columns(df)

        df = self._rsi(df)
        df = self._macd(df)
        df = self._bollinger_bands(df)
        df = self._atr(df)
        df = self._adx(df)
        df = self._stochastic(df)
        df = self._momentum_oscillators(df)
        df = self._volume_indicators(df)
        df = self._ichimoku(df)
        df = self._keltner_channel(df)
        df = self._donchian_channel(df)
        df = self._regime_detection(df)

        return df

    def _validate_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        required = ["close", "high", "low"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"TechnicalIndicators requires columns: {missing}")
        if "volume" not in df.columns:
            df["volume"] = np.nan
            logger.warning("No 'volume' column — volume indicators will be NaN")
        return df

    # ── RSI ────────────────────────────────────────────────────────────────────

    def _rsi(self, df: pd.DataFrame) -> pd.DataFrame:
        for period in self.rsi_periods:
            delta = df["close"].diff()
            gain = delta.clip(lower=0)
            loss = (-delta).clip(lower=0)
            avg_gain = self._rma(gain, period)
            avg_loss = self._rma(loss, period)
            rs = avg_gain / (avg_loss + 1e-10)
            df[f"ti_rsi_{period}"] = 100 - (100 / (1 + rs))

        # RSI divergence signal: price up but RSI down
        if "ti_rsi_14" in df.columns:
            price_up = df["close"].diff(5) > 0
            rsi_down = df["ti_rsi_14"].diff(5) < 0
            df["ti_rsi_bearish_div"] = (price_up & rsi_down).astype(np.int8)
            df["ti_rsi_oversold"]    = (df["ti_rsi_14"] < 30).astype(np.int8)
            df["ti_rsi_overbought"]  = (df["ti_rsi_14"] > 70).astype(np.int8)
        return df

    # ── MACD ──────────────────────────────────────────────────────────────────

    def _macd(self, df: pd.DataFrame) -> pd.DataFrame:
        fast = self._ema(df["close"], self.macd_fast)
        slow = self._ema(df["close"], self.macd_slow)
        macd_line  = fast - slow
        signal     = self._ema(macd_line, self.macd_signal)
        histogram  = macd_line - signal

        df["ti_macd"]        = macd_line
        df["ti_macd_signal"] = signal
        df["ti_macd_hist"]   = histogram

        # Crossover signals
        df["ti_macd_cross_bull"] = (
            (macd_line > signal) & (macd_line.shift(1) <= signal.shift(1))
        ).astype(np.int8)
        df["ti_macd_cross_bear"] = (
            (macd_line < signal) & (macd_line.shift(1) >= signal.shift(1))
        ).astype(np.int8)

        # Histogram momentum (accelerating/decelerating)
        df["ti_macd_hist_chg"] = histogram.diff()
        df["ti_macd_above_zero"] = (macd_line > 0).astype(np.int8)
        return df

    # ── Bollinger Bands ───────────────────────────────────────────────────────

    def _bollinger_bands(self, df: pd.DataFrame) -> pd.DataFrame:
        mid   = df["close"].rolling(self.bb_period).mean()
        sigma = df["close"].rolling(self.bb_period).std()
        upper = mid + self.bb_std * sigma
        lower = mid - self.bb_std * sigma

        df["ti_bb_upper"] = upper
        df["ti_bb_mid"]   = mid
        df["ti_bb_lower"] = lower

        # %B: position within band (0 = lower, 1 = upper, can exceed 0-1)
        df["ti_bb_pct"] = (df["close"] - lower) / (upper - lower + 1e-10)

        # Bandwidth: normalized width
        df["ti_bb_width"] = (upper - lower) / (mid + 1e-10)

        # Squeeze: bandwidth is in bottom 25th pct of its 125-day range
        bb_width_min = df["ti_bb_width"].rolling(125).quantile(0.25)
        df["ti_bb_squeeze"] = (df["ti_bb_width"] <= bb_width_min).astype(np.int8)

        # Price vs bands
        df["ti_bb_above_upper"] = (df["close"] > upper).astype(np.int8)
        df["ti_bb_below_lower"] = (df["close"] < lower).astype(np.int8)
        return df

    # ── ATR ───────────────────────────────────────────────────────────────────

    def _atr(self, df: pd.DataFrame) -> pd.DataFrame:
        tr = self._true_range(df)
        atr = self._rma(tr, self.atr_period)
        df[f"ti_atr_{self.atr_period}"] = atr
        df["ti_natr"] = atr / df["close"] * 100   # Normalized ATR (%)
        df["ti_atr_ratio"] = atr / atr.rolling(63).mean()  # ATR vs 3-month average
        return df

    # ── ADX ───────────────────────────────────────────────────────────────────

    def _adx(self, df: pd.DataFrame) -> pd.DataFrame:
        """Wilder's ADX with +DI and -DI."""
        high, low, close = df["high"], df["low"], df["close"]

        # Directional movement
        up_move   = high.diff()
        down_move = (-low.diff())
        plus_dm   = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
        minus_dm  = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

        plus_dm_s  = pd.Series(plus_dm,  index=df.index)
        minus_dm_s = pd.Series(minus_dm, index=df.index)
        tr_s       = self._true_range(df)

        atr_s      = self._rma(tr_s,       self.adx_period)
        plus_di_s  = self._rma(plus_dm_s,  self.adx_period) / (atr_s + 1e-10) * 100
        minus_di_s = self._rma(minus_dm_s, self.adx_period) / (atr_s + 1e-10) * 100
        dx         = (plus_di_s - minus_di_s).abs() / (plus_di_s + minus_di_s + 1e-10) * 100
        adx        = self._rma(dx, self.adx_period)

        df["ti_plus_di"]  = plus_di_s
        df["ti_minus_di"] = minus_di_s
        df["ti_adx"]      = adx

        # Trend strength classification
        df["ti_adx_trend_strength"] = pd.cut(
            adx,
            bins=[0, 20, 40, 60, 100],
            labels=["weak", "moderate", "strong", "very_strong"],
        )
        # Bullish/bearish directional bias
        df["ti_di_bull"] = (plus_di_s > minus_di_s).astype(np.int8)
        return df

    # ── Stochastic ────────────────────────────────────────────────────────────

    def _stochastic(self, df: pd.DataFrame) -> pd.DataFrame:
        low_n  = df["low"].rolling(self.stoch_k).min()
        high_n = df["high"].rolling(self.stoch_k).max()
        k = (df["close"] - low_n) / (high_n - low_n + 1e-10) * 100
        d = k.rolling(self.stoch_d).mean()

        df["ti_stoch_k"] = k
        df["ti_stoch_d"] = d
        # Crossover: K crosses above D in oversold zone
        df["ti_stoch_signal"] = np.where(
            (k > d) & (k.shift(1) <= d.shift(1)) & (k < 30), 1,
            np.where((k < d) & (k.shift(1) >= d.shift(1)) & (k > 70), -1, 0)
        )
        df["ti_stoch_oversold"]   = (k < 20).astype(np.int8)
        df["ti_stoch_overbought"] = (k > 80).astype(np.int8)
        return df

    # ── Momentum Oscillators ──────────────────────────────────────────────────

    def _momentum_oscillators(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df["close"]

        # Rate of Change
        for period in [5, 10, 20]:
            df[f"ti_roc_{period}"] = close.pct_change(period) * 100

        # Momentum (price difference)
        for period in [10, 20]:
            df[f"ti_mom_{period}"] = close.diff(period)

        # CCI — (Price - SMA) / (0.015 × Mean Deviation)
        tp = (df["high"] + df["low"] + close) / 3
        sma_tp = tp.rolling(20).mean()
        mean_dev = tp.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
        df["ti_cci_20"] = (tp - sma_tp) / (0.015 * mean_dev + 1e-10)

        # Williams %R
        high_14 = df["high"].rolling(14).max()
        low_14  = df["low"].rolling(14).min()
        df["ti_willr_14"] = (high_14 - close) / (high_14 - low_14 + 1e-10) * -100

        # Ultimate Oscillator
        bp   = close - pd.concat([df["low"], close.shift(1)], axis=1).min(axis=1)
        tr   = self._true_range(df)
        avg7  = bp.rolling(7).sum()  / (tr.rolling(7).sum()  + 1e-10)
        avg14 = bp.rolling(14).sum() / (tr.rolling(14).sum() + 1e-10)
        avg28 = bp.rolling(28).sum() / (tr.rolling(28).sum() + 1e-10)
        df["ti_uo"] = (4 * avg7 + 2 * avg14 + avg28) / 7 * 100

        return df

    # ── Volume Indicators ─────────────────────────────────────────────────────

    def _volume_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df["close"]
        vol   = df["volume"].fillna(0)

        # OBV
        direction = np.sign(close.diff()).fillna(0)
        df["ti_obv"] = (direction * vol).cumsum()
        df["ti_obv_zscore"] = self._zscore(df["ti_obv"], 20)

        # Chaikin Money Flow: (sum of MF Volume) / (sum of Volume)
        tp   = (df["high"] + df["low"] + close) / 3
        clv  = ((close - df["low"]) - (df["high"] - close)) / (df["high"] - df["low"] + 1e-10)
        mf_vol = clv * vol
        df["ti_cmf_20"] = mf_vol.rolling(20).sum() / (vol.rolling(20).sum() + 1e-10)

        # Money Flow Index (volume-weighted RSI)
        tp_diff  = tp.diff()
        pos_flow = (tp * vol).where(tp_diff > 0, 0)
        neg_flow = (tp * vol).where(tp_diff <= 0, 0)
        mfr = pos_flow.rolling(14).sum() / (neg_flow.rolling(14).sum() + 1e-10)
        df["ti_mfi_14"] = 100 - 100 / (1 + mfr)

        # Volume-weighted average price deviation
        vwap_20 = (close * vol).rolling(20).sum() / (vol.rolling(20).sum() + 1e-10)
        df["ti_vwap_20"]  = vwap_20
        df["ti_vwap_dev"] = (close / vwap_20 - 1) * 100

        # Relative volume (today vs 20-day avg)
        df["ti_rvol"] = vol / (vol.rolling(20).mean() + 1e-10)

        # Volume trend
        df["ti_vol_trend"] = vol.rolling(5).mean() / (vol.rolling(20).mean() + 1e-10)

        return df

    # ── Ichimoku Cloud ────────────────────────────────────────────────────────

    def _ichimoku(self, df: pd.DataFrame) -> pd.DataFrame:
        # Tenkan-sen (Conversion): (9H + 9L) / 2
        tenkan = (df["high"].rolling(9).max() + df["low"].rolling(9).min()) / 2
        # Kijun-sen (Base): (26H + 26L) / 2
        kijun  = (df["high"].rolling(26).max() + df["low"].rolling(26).min()) / 2
        # Senkou Span A: (Tenkan + Kijun) / 2, shifted forward 26
        span_a = ((tenkan + kijun) / 2).shift(26)
        # Senkou Span B: (52H + 52L) / 2, shifted forward 26
        span_b = ((df["high"].rolling(52).max() + df["low"].rolling(52).min()) / 2).shift(26)
        # Chikou Span: close shifted back 26
        chikou = df["close"].shift(-26)

        df["ti_ich_conv"]   = tenkan
        df["ti_ich_base"]   = kijun
        df["ti_ich_span_a"] = span_a
        df["ti_ich_span_b"] = span_b

        # Cloud signal: +1 = above cloud, -1 = below, 0 = inside
        close = df["close"]
        cloud_top    = pd.concat([span_a, span_b], axis=1).max(axis=1)
        cloud_bottom = pd.concat([span_a, span_b], axis=1).min(axis=1)
        df["ti_ich_signal"] = np.where(
            close > cloud_top, 1, np.where(close < cloud_bottom, -1, 0)
        )
        df["ti_ich_tk_cross"] = (
            (tenkan > kijun) & (tenkan.shift(1) <= kijun.shift(1))
        ).astype(np.int8)
        return df

    # ── Keltner Channel ───────────────────────────────────────────────────────

    def _keltner_channel(self, df: pd.DataFrame) -> pd.DataFrame:
        mid   = self._ema(df["close"], 20)
        atr   = df.get("ti_atr_14", self._rma(self._true_range(df), 14))
        upper = mid + 2 * atr
        lower = mid - 2 * atr
        df["ti_kc_upper"] = upper
        df["ti_kc_mid"]   = mid
        df["ti_kc_lower"] = lower
        df["ti_kc_pct"]   = (df["close"] - lower) / (upper - lower + 1e-10)
        return df

    # ── Donchian Channel ──────────────────────────────────────────────────────

    def _donchian_channel(self, df: pd.DataFrame) -> pd.DataFrame:
        for window in [20, 55]:
            upper = df["high"].rolling(window).max()
            lower = df["low"].rolling(window).min()
            df[f"ti_dc_upper_{window}"] = upper
            df[f"ti_dc_lower_{window}"] = lower
            df[f"ti_dc_mid_{window}"]   = (upper + lower) / 2
            df[f"ti_dc_pct_{window}"]   = (df["close"] - lower) / (upper - lower + 1e-10)
            # Breakout signals
            df[f"ti_dc_breakout_up_{window}"]   = (df["close"] >= upper.shift(1)).astype(np.int8)
            df[f"ti_dc_breakout_down_{window}"] = (df["close"] <= lower.shift(1)).astype(np.int8)
        return df

    # ── Regime Detection ──────────────────────────────────────────────────────

    def _regime_detection(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df["close"]

        # Trend regime: price vs SMA 50 and 200
        sma50  = close.rolling(50).mean()
        sma200 = close.rolling(200).mean()
        df["ti_trend_regime"] = np.select(
            [
                (close > sma50) & (sma50 > sma200),   # Bull trend
                (close < sma50) & (sma50 < sma200),   # Bear trend
            ],
            ["bull", "bear"],
            default="sideways",
        )

        # Volatility regime: realized vol vs historical distribution
        log_ret  = np.log(close / close.shift(1))
        rvol_20  = log_ret.rolling(20).std() * np.sqrt(252)
        vol_pct  = rvol_20.rank(pct=True)
        df["ti_vol_regime"] = pd.cut(
            vol_pct,
            bins=[0, 0.33, 0.67, 1.0],
            labels=["low_vol", "mid_vol", "high_vol"],
        )

        # Market breadth proxy: distance from 52-week high
        high_52w = close.rolling(252).max()
        df["ti_pct_from_52w_high"] = (close / high_52w - 1) * 100
        df["ti_pct_from_52w_low"]  = (close / close.rolling(252).min() - 1) * 100

        return df
