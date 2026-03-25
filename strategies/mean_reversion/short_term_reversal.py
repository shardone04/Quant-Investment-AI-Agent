"""
strategies/mean_reversion/short_term_reversal.py

단기 반전 전략 (Short-Term Reversal, STR)
- Jegadeesh (1990): 최근 1~4주 고수익 종목은 단기 하락, 저수익 종목은 단기 상승
- 멀티 룩백 앙상블 (1W / 2W / 3W / 4W 반전 신호 가중 결합)
- 거래량 급증 확인: 고거래량을 동반한 가격 이탈은 반전 강도 상향
- 시장 레짐 필터: 강한 추세 구간에서 반전 신호 감쇠, 고변동성 구간에서 강화
- 크로스섹션 정규화: 포트폴리오 모드에서 유니버스 내 상대 랭킹 적용
- 변동성 타겟팅: 실현 변동성 역수 포지션 사이징
"""

from __future__ import annotations
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import logging
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from strategies.base_strategy import (
    BaseStrategy,
    Direction,
    MarketRegime,
    PortfolioSignal,
    PositionSizingMixin,
    Signal,
    SignalSmoothingMixin,
    StrategyType,
)

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")


# ──────────────────────────────────────────────
# 과매수/과매도 감지기
# ──────────────────────────────────────────────

class OverextensionDetector:
    """
    단기 가격 이탈(과매수/과매도) 감지

    계산 방식
    ---------
    1. N일 수익률의 롤링 Z-score  → 통계적 이탈 측정
    2. RSI 기반 보조 확인         → 방향성 필터
    3. 두 신호를 가중 결합         → 과매수/과매도 점수 [-1, 1]
       (양수 = 과매수 = 반전 매도 대상, 음수 = 과매도 = 반전 매수 대상)
    """

    def __init__(
        self,
        zscore_window:  int   = 63,    # Z-score 계산 롤링 윈도우
        rsi_period:     int   = 14,    # RSI 계산 기간
        zscore_weight:  float = 0.70,  # Z-score 가중치
        rsi_weight:     float = 0.30,  # RSI 가중치
    ) -> None:
        self.zscore_window = zscore_window
        self.rsi_period    = rsi_period
        self.zscore_weight = zscore_weight
        self.rsi_weight    = rsi_weight

    def rolling_zscore(
        self,
        series:  pd.Series,
        window:  int,
        min_periods: Optional[int] = None,
    ) -> pd.Series:
        """롤링 Z-score, clip [-3, 3] 후 [−1, 1] 스케일"""
        mp  = min_periods or window // 2
        mu  = series.rolling(window, min_periods=mp).mean()
        std = series.rolling(window, min_periods=mp).std()
        z   = (series - mu) / std.replace(0.0, np.nan)
        return z.clip(-3.0, 3.0) / 3.0   # [-1, 1]

    def rsi(self, prices: pd.Series, period: int) -> pd.Series:
        """
        Wilder RSI → [-1, 1] 정규화
        RSI > 70  → 과매수 (+)
        RSI < 30  → 과매도 (-)
        """
        delta  = prices.diff()
        gain   = delta.clip(lower=0).ewm(com=period - 1, min_periods=period).mean()
        loss   = (-delta.clip(upper=0)).ewm(com=period - 1, min_periods=period).mean()
        rs     = gain / loss.replace(0.0, np.nan)
        rsi_val = 100.0 - (100.0 / (1.0 + rs))
        # RSI → [-1, 1]: 50 기준 중립, 70+ 과매수, 30- 과매도
        return ((rsi_val - 50.0) / 50.0).clip(-1.0, 1.0)

    def compute(
        self,
        prices:       pd.Series,
        lookback_days: int,
    ) -> pd.Series:
        """
        단일 룩백 기간의 과매수/과매도 점수 시계열

        Parameters
        ----------
        prices        : 일별 종가 Series
        lookback_days : 수익률 계산 기간 (거래일)

        Returns
        -------
        pd.Series : 과매수/과매도 점수 [-1, 1]
                    양수 = 과매수(반전 매도), 음수 = 과매도(반전 매수)
        """
        ret_n  = prices.pct_change(lookback_days)
        z      = self.rolling_zscore(ret_n, self.zscore_window)
        rsi_s  = self.rsi(prices, self.rsi_period)

        combined = (self.zscore_weight * z + self.rsi_weight * rsi_s).clip(-1.0, 1.0)
        return combined.fillna(0.0)


# ──────────────────────────────────────────────
# 거래량 확인기
# ──────────────────────────────────────────────

class VolumeConfirmation:
    """
    거래량 급증으로 반전 신호 강도를 보강

    근거
    ----
    과매수/과매도 상태가 고거래량을 동반하면 시장 참여자들이 가격 이탈을
    인지하고 있다는 신호이며, 이후 반전 압력이 더 강하게 작용한다.
    (Blume, Easley & O'Hara, 1994)
    """

    def __init__(
        self,
        window:    int   = 20,   # 거래량 이동평균 윈도우
        threshold: float = 1.5,  # 급증 판단 배수 (평균 대비)
        max_boost: float = 0.40, # 최대 신호 강화 비율
    ) -> None:
        self.window    = window
        self.threshold = threshold
        self.max_boost = max_boost

    def volume_ratio(self, volume: pd.Series) -> pd.Series:
        """현재 거래량 / 이동평균 거래량"""
        ma = volume.rolling(self.window, min_periods=self.window // 2).mean()
        return (volume / ma.replace(0.0, np.nan)).fillna(1.0)

    def boost_factor(self, vol_ratio: float) -> float:
        """
        거래량 배수 → 신호 강화 계수 [1.0, 1 + max_boost]

        vol_ratio < threshold  → 1.0 (강화 없음)
        vol_ratio >= threshold → 선형 강화 (최대 max_boost)
        """
        if vol_ratio < self.threshold:
            return 1.0
        excess = vol_ratio - self.threshold
        return min(1.0 + self.max_boost * excess / self.threshold, 1.0 + self.max_boost)


# ──────────────────────────────────────────────
# 메인 전략 클래스
# ──────────────────────────────────────────────

class ShortTermReversalStrategy(BaseStrategy, SignalSmoothingMixin, PositionSizingMixin):
    """
    단기 반전 전략 (Short-Term Reversal)

    알고리즘
    --------
    1. 멀티 룩백 (1W/2W/3W/4W) 각각의 과매수/과매도 점수 계산
       → Z-score + RSI 가중 결합
    2. 룩백 가중 앙상블 → 복합 반전 신호
    3. 거래량 급증 여부 확인 → 신호 강도 보강
    4. 시장 레짐 필터
       - BULL_TREND / BEAR_TREND : 추세 역행 억제 (trend_dampen 배율 적용)
       - HIGH_VOL / RISK_OFF     : 반전 강도 상향 (vol_boost 배율 적용)
    5. 크로스섹션 Z-score 정규화 (포트폴리오 모드)
    6. 변동성 타겟팅 포지션 사이징

    입력 DataFrame 컬럼
    --------------------
    필수 : 'close' 또는 'adj_close'
    선택 : 'volume'  (거래량 확인 활성화 시)
    형식 : 단일 DatetimeIndex (종목별 호출) 또는 MultiIndex (ticker, date)
    """

    STRATEGY_TYPE    = StrategyType.MEAN_REVERSION
    REQUIRED_COLUMNS = ["close"]
    MIN_HISTORY      = 126   # 최소 반년 (롤링 Z-score 안정화)

    DEFAULT_PARAMS: Dict[str, Any] = {
        # 룩백 기간 (거래일) — 1W/2W/3W/4W
        "lookback_days":      [5, 10, 15, 20],
        # 룩백 가중치 (None 이면 균등 가중)
        "lookback_weights":   None,
        # 과매수/과매도 감지
        "zscore_window":      63,    # Z-score 롤링 윈도우
        "zscore_entry":       0.5,   # 진입 Z-score 임계값 (절댓값)
        "rsi_period":         14,    # RSI 계산 기간
        "zscore_weight":      0.70,  # Z-score vs RSI 가중치
        # 거래량 확인
        "volume_confirm":     True,  # 거래량 급증 확인 활성화
        "volume_window":      20,    # 거래량 이동평균 윈도우
        "volume_threshold":   1.5,   # 급증 판단 배수
        "volume_max_boost":   0.40,  # 최대 신호 강화 비율
        # 시장 레짐 필터
        "regime_filter":      True,  # 레짐 기반 신호 조정 활성화
        "trend_dampen":       0.40,  # 추세 구간 신호 감쇠 배율
        "vol_boost":          1.30,  # 고변동성 구간 신호 강화 배율
        # 포지션 사이징
        "vol_target":         0.10,  # 연간 변동성 타겟
        "vol_window":         21,    # 실현 변동성 측정 윈도우
        # 크로스섹션 정규화 (포트폴리오 모드)
        "cross_section_norm": True,  # 유니버스 내 Z-score 정규화
        "winsorise_pct":      0.05,  # 윈저라이즈 비율
        # 신호 스무딩
        "smooth_span":        2,     # EWM 스무딩 span (0 이면 비활성)
    }

    def __init__(
        self,
        name:     str                      = "short_term_reversal",
        universe: Optional[List[str]]      = None,
        params:   Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        merged = {**self.DEFAULT_PARAMS, **(params or {})}
        super().__init__(name=name, universe=universe or [], params=merged, **kwargs)

        # 룩백 설정
        self.lookback_days    = self.params["lookback_days"]
        w = self.params["lookback_weights"]
        if w is None:
            n = len(self.lookback_days)
            self.lookback_weights: List[float] = [1.0 / n] * n
        else:
            total = sum(w)
            self.lookback_weights = [x / total for x in w]

        self.zscore_entry    = self.params["zscore_entry"]
        self.regime_filter   = self.params["regime_filter"]
        self.trend_dampen    = self.params["trend_dampen"]
        self.vol_boost       = self.params["vol_boost"]
        self.vol_target      = self.params["vol_target"]
        self.vol_window      = self.params["vol_window"]
        self.cross_section   = self.params["cross_section_norm"]
        self.winsorise_pct   = self.params["winsorise_pct"]
        self.smooth_span     = self.params["smooth_span"]

        # 서브 모듈 초기화
        self.detector = OverextensionDetector(
            zscore_window = self.params["zscore_window"],
            rsi_period    = self.params["rsi_period"],
            zscore_weight = self.params["zscore_weight"],
            rsi_weight    = 1.0 - self.params["zscore_weight"],
        )
        self.vol_confirm = VolumeConfirmation(
            window    = self.params["volume_window"],
            threshold = self.params["volume_threshold"],
            max_boost = self.params["volume_max_boost"],
        ) if self.params["volume_confirm"] else None

    # ══════════════════════════════════════════
    # 핵심 신호 계산
    # ══════════════════════════════════════════

    def _reversal_score(
        self,
        prices:  pd.Series,
        volume:  Optional[pd.Series] = None,
    ) -> Tuple[float, Dict[str, Any]]:
        """
        멀티 룩백 반전 점수 계산

        Returns
        -------
        (combined_score [-1, 1], debug_info)
        양수 = 과매수 → 반전 매도, 음수 = 과매도 → 반전 매수
        """
        scores:  List[float] = []
        weights: List[float] = []
        debug:   Dict[str, Any] = {}

        for lb, w in zip(self.lookback_days, self.lookback_weights):
            ext_series = self.detector.compute(prices, lb)
            if ext_series.empty or np.isnan(ext_series.iloc[-1]):
                continue

            score = float(ext_series.iloc[-1])
            debug[f"ext_{lb}d"] = round(score, 4)
            scores.append(score)
            weights.append(w)

        if not scores:
            return np.nan, debug

        total_w  = sum(weights)
        combined = sum(s * w for s, w in zip(scores, weights)) / total_w
        combined = float(np.clip(combined, -1.0, 1.0))
        debug["raw_score"] = round(combined, 4)

        # 거래량 강화
        if self.vol_confirm is not None and volume is not None and len(volume) > self.vol_confirm.window:
            vol_ratio = float(self.vol_confirm.volume_ratio(volume).iloc[-1])
            boost     = self.vol_confirm.boost_factor(vol_ratio)
            combined  = float(np.clip(combined * boost, -1.0, 1.0))
            debug["vol_ratio"] = round(vol_ratio, 4)
            debug["vol_boost"] = round(boost, 4)

        return combined, debug

    def _regime_multiplier(self, regime: MarketRegime) -> float:
        """
        시장 레짐에 따른 반전 신호 배율

        - 강한 추세(BULL/BEAR): 반전 역행 위험 → 감쇠
        - 고변동성 / RISK_OFF : 과잉 반응 후 반전 빈번 → 강화
        - 나머지              : 중립 (1.0)
        """
        if not self.regime_filter:
            return 1.0
        if regime in (MarketRegime.BULL_TREND, MarketRegime.BEAR_TREND):
            return self.trend_dampen
        if regime in (MarketRegime.HIGH_VOL, MarketRegime.RISK_OFF):
            return self.vol_boost
        return 1.0

    # ══════════════════════════════════════════
    # BaseStrategy 구현
    # ══════════════════════════════════════════

    def generate_signal(
        self,
        features: pd.DataFrame,
        ticker:   str,
        **kwargs: Any,
    ) -> Signal:
        """
        단일 종목 단기 반전 신호

        Parameters
        ----------
        features : DatetimeIndex DataFrame — 'close'(필수), 'volume'(선택)
        ticker   : 종목 코드
        kwargs   : regime (MarketRegime) 전달 가능
        """
        self.validate_features(features)
        if not self.check_min_history(features):
            return self._flat_signal("insufficient_history")

        price_col = "adj_close" if "adj_close" in features.columns else "close"
        prices    = features[price_col].dropna()
        volume    = features["volume"].dropna() if "volume" in features.columns else None

        # 과매수/과매도 점수
        raw_score, debug = self._reversal_score(prices, volume)
        if np.isnan(raw_score):
            return self._flat_signal("reversal_score_nan")

        # 진입 임계값 미달 → FLAT
        if abs(raw_score) < self.zscore_entry:
            return Signal(
                signal=0.0,
                confidence=0.2,
                direction=Direction.FLAT,
                metadata={"reason": "below_entry_threshold", **debug},
            )

        # 반전 신호: 과매수(-) / 과매도(+)  → 부호 반전
        reversal = -raw_score

        # 레짐 배율 적용
        regime = kwargs.get("regime") or self.detect_regime(
            prices.pct_change().dropna()
        )
        reg_mult  = self._regime_multiplier(regime)
        scaled    = float(np.clip(reversal * reg_mult, -1.0, 1.0))

        # 변동성 스케일링
        returns  = prices.pct_change().dropna()
        rv       = self._realised_vol(returns, window=self.vol_window)
        rv_val   = float(rv.iloc[-1]) if not rv.empty and not np.isnan(rv.iloc[-1]) else 0.15
        sized    = self.volatility_scaled_size(scaled, max(rv_val, 0.005), self.vol_target)

        # 신호 스무딩 (시계열로 제공됐을 때)
        final    = self._normalise_signal(sized)
        direction = self._signal_to_direction(final)

        # 신뢰도: |raw_score| 크기 + 레짐 적합도
        regime_conf = 0.8 if reg_mult >= 1.0 else reg_mult
        confidence  = float(np.clip(0.3 + 0.5 * abs(raw_score) + 0.2 * regime_conf, 0.0, 1.0))

        return Signal(
            signal=final,
            confidence=self._clip_confidence(confidence),
            direction=direction,
            metadata={
                **debug,
                "reversal_raw":   round(reversal, 4),
                "regime":         regime.value,
                "regime_mult":    round(reg_mult, 4),
                "realised_vol":   round(rv_val, 4),
                "ticker":         ticker,
            },
        )

    def generate_portfolio_signals(
        self,
        features:  pd.DataFrame,
        universe:  Optional[List[str]] = None,
        **kwargs:  Any,
    ) -> PortfolioSignal:
        """
        포트폴리오 수준 단기 반전 신호

        크로스섹션 정규화 적용: 유니버스 내 반전 점수를 Z-score로 재정규화하여
        롱/숏 순위 기반 포지션 결정

        Parameters
        ----------
        features : MultiIndex (ticker, date) 또는 Wide-format DataFrame
        universe : 대상 종목 리스트
        kwargs   : 추가 컨텍스트 (없으면 내부에서 자동 감지)
        """
        tickers = universe or self.universe
        if not tickers:
            raise ValueError("universe가 비어있습니다.")

        features_dict = self._extract_ticker_features(features, tickers)
        if not features_dict:
            return PortfolioSignal(
                signals={t: self._flat_signal("no_features") for t in tickers},
                strategy_name=self.name,
            )

        # 공통 as_of 결정 (모든 종목의 마지막 날짜 중 최솟값)
        last_dates = []
        for feat_df in features_dict.values():
            price_col = "adj_close" if "adj_close" in feat_df.columns else "close"
            if price_col in feat_df.columns:
                last_dates.append(feat_df[price_col].dropna().index[-1])
        as_of = min(last_dates) if last_dates else pd.Timestamp.now()

        # 레짐 감지 (첫 번째 종목 proxy)
        proxy_df    = next(iter(features_dict.values()))
        price_col_p = "adj_close" if "adj_close" in proxy_df.columns else "close"
        regime      = self.detect_regime(proxy_df[price_col_p].pct_change().dropna()) \
                      if price_col_p in proxy_df.columns else MarketRegime.UNKNOWN

        # 종목별 반전 점수 계산
        raw_scores: Dict[str, float] = {}
        debug_map:  Dict[str, Dict] = {}

        for ticker in tickers:
            if ticker not in features_dict:
                continue
            feat_df   = features_dict[ticker]
            price_col = "adj_close" if "adj_close" in feat_df.columns else "close"
            if price_col not in feat_df.columns:
                continue

            prices = feat_df[price_col].dropna()
            volume = feat_df["volume"].dropna() if "volume" in feat_df.columns else None

            if len(prices) < self.MIN_HISTORY:
                continue

            score, dbg = self._reversal_score(prices, volume)
            if not np.isnan(score):
                raw_scores[ticker] = score
                debug_map[ticker]  = dbg

        # 크로스섹션 Z-score 정규화
        if self.cross_section and len(raw_scores) >= 3:
            raw_scores = self._cross_section_normalise(raw_scores)

        # 신호 생성
        signals: Dict[str, Signal] = {}
        reg_mult = self._regime_multiplier(regime)

        for ticker in tickers:
            if ticker not in raw_scores:
                signals[ticker] = self._flat_signal("insufficient_data")
                continue

            raw_score = raw_scores[ticker]

            if abs(raw_score) < self.zscore_entry:
                signals[ticker] = Signal(
                    signal=0.0, confidence=0.2, direction=Direction.FLAT,
                    metadata={"reason": "below_entry_threshold",
                               "regime": regime.value, **debug_map.get(ticker, {})},
                )
                continue

            reversal = -raw_score  # 부호 반전: 과매수→숏, 과매도→롱
            scaled   = float(np.clip(reversal * reg_mult, -1.0, 1.0))

            # 변동성 스케일링
            feat_df   = features_dict[ticker]
            price_col = "adj_close" if "adj_close" in feat_df.columns else "close"
            returns   = feat_df[price_col].pct_change().dropna()
            rv        = self._realised_vol(returns, window=self.vol_window)
            rv_val    = float(rv.iloc[-1]) if not rv.empty and not np.isnan(rv.iloc[-1]) else 0.15
            sized     = self.volatility_scaled_size(scaled, max(rv_val, 0.005), self.vol_target)

            final     = self._normalise_signal(sized)
            direction = self._signal_to_direction(final)

            regime_conf = 0.8 if reg_mult >= 1.0 else reg_mult
            confidence  = float(np.clip(0.3 + 0.5 * abs(raw_score) + 0.2 * regime_conf, 0.0, 1.0))

            signals[ticker] = Signal(
                signal=final,
                confidence=self._clip_confidence(confidence),
                direction=direction,
                metadata={
                    **debug_map.get(ticker, {}),
                    "reversal_raw":  round(reversal, 4),
                    "regime":        regime.value,
                    "regime_mult":   round(reg_mult, 4),
                    "realised_vol":  round(rv_val, 4),
                },
            )

        # 커버하지 못한 종목 FLAT 처리
        for ticker in tickers:
            if ticker not in signals:
                signals[ticker] = self._flat_signal("no_score")

        n_long  = sum(1 for s in signals.values() if s.direction == Direction.LONG)
        n_short = sum(1 for s in signals.values() if s.direction == Direction.SHORT)
        n_flat  = len(tickers) - n_long - n_short

        return PortfolioSignal(
            signals=signals,
            regime=regime,
            strategy_name=self.name,
            metadata={
                "as_of":              as_of.isoformat(),
                "n_long":             n_long,
                "n_short":            n_short,
                "n_flat":             n_flat,
                "regime":             regime.value,
                "regime_mult":        round(reg_mult, 4),
                "lookback_days":      self.lookback_days,
                "lookback_weights":   [round(w, 3) for w in self.lookback_weights],
                "cross_section_norm": self.cross_section,
                "zscore_entry":       self.zscore_entry,
            },
        )

    # ══════════════════════════════════════════
    # 분석 유틸리티
    # ══════════════════════════════════════════

    def compute_reversal_series(
        self,
        prices:   pd.Series,
        volume:   Optional[pd.Series] = None,
        freq:     str = "B",
    ) -> pd.DataFrame:
        """
        시계열 전체의 반전 신호 이력 계산 (백테스트 분석용)

        Returns
        -------
        DataFrame : columns = [raw_score, reversal_signal, lookback별 점수]
        """
        records = []
        min_idx = max(
            self.MIN_HISTORY,
            self.params["zscore_window"] + max(self.lookback_days),
        )

        for i in range(min_idx, len(prices)):
            prices_to = prices.iloc[: i + 1]
            vol_to    = volume.iloc[: i + 1] if volume is not None else None

            score, dbg = self._reversal_score(prices_to, vol_to)
            if np.isnan(score):
                continue

            records.append({
                "date":            prices.index[i],
                "raw_score":       round(score, 4),
                "reversal_signal": round(-score, 4),   # 매매 방향 반전
                **{k: v for k, v in dbg.items() if not k.startswith("vol_")},
            })

        return pd.DataFrame(records).set_index("date") if records else pd.DataFrame()

    def get_overextension_snapshot(
        self,
        features: pd.DataFrame,
        tickers:  List[str],
    ) -> pd.DataFrame:
        """
        유니버스 전체 현재 시점 과매수/과매도 스냅샷

        Returns
        -------
        DataFrame : index=ticker, columns=[ext_5d, ext_10d, ext_15d, ext_20d, combined, direction]
        """
        features_dict = self._extract_ticker_features(features, tickers)
        rows = []

        for ticker in tickers:
            if ticker not in features_dict:
                continue
            feat_df   = features_dict[ticker]
            price_col = "adj_close" if "adj_close" in feat_df.columns else "close"
            if price_col not in feat_df.columns or len(feat_df) < self.MIN_HISTORY:
                continue

            prices    = feat_df[price_col].dropna()
            volume    = feat_df["volume"].dropna() if "volume" in feat_df.columns else None
            score, dbg = self._reversal_score(prices, volume)

            row = {"ticker": ticker, **dbg, "combined": round(score, 4)}
            if not np.isnan(score):
                row["signal_direction"] = "SHORT" if score > 0 else "LONG"
            rows.append(row)

        return pd.DataFrame(rows).set_index("ticker") if rows else pd.DataFrame()

    # ══════════════════════════════════════════
    # 내부 헬퍼
    # ══════════════════════════════════════════

    def _cross_section_normalise(
        self,
        scores: Dict[str, float],
    ) -> Dict[str, float]:
        """
        유니버스 내 반전 점수를 크로스섹션 Z-score로 재정규화

        윈저라이즈 → Z-score → clip [-3, 3] → [−1, 1] 스케일
        """
        series = pd.Series(scores)

        # 윈저라이즈
        if self.winsorise_pct > 0 and len(series) >= 4:
            lo = series.quantile(self.winsorise_pct)
            hi = series.quantile(1.0 - self.winsorise_pct)
            series = series.clip(lo, hi)

        mu  = series.mean()
        std = series.std()
        if std < 1e-9:
            return scores

        normalised = ((series - mu) / std).clip(-3.0, 3.0) / 3.0
        return normalised.to_dict()

    def _extract_ticker_features(
        self,
        features: pd.DataFrame,
        tickers:  List[str],
    ) -> Dict[str, pd.DataFrame]:
        """MultiIndex / Wide-format DataFrame에서 ticker별 feature 추출"""
        result: Dict[str, pd.DataFrame] = {}

        if isinstance(features.index, pd.MultiIndex):
            names        = features.index.names
            ticker_level = 0 if names[0] != "date" else 1
            for ticker in tickers:
                try:
                    result[ticker] = features.xs(ticker, level=ticker_level)
                except KeyError:
                    continue  # ticker absent from MultiIndex; skip
            return result

        price_col = "adj_close" if "adj_close" in features.columns else "close"
        if price_col in features.columns:
            for ticker in tickers:
                result[ticker] = features
        else:
            for ticker in tickers:
                if ticker in features.columns:
                    result[ticker] = features[[ticker]].rename(columns={ticker: "close"})

        return result


# ──────────────────────────────────────────────
# 동작 테스트
# ──────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    np.random.seed(42)

    dates   = pd.date_range("2021-01-01", periods=750, freq="B")
    n       = len(dates)
    tickers = ["AAPL", "MSFT", "GOOG", "AMZN", "META", "NVDA"]

    # 더미 OHLCV (공통 팩터 + 개별 노이즈)
    market = np.cumsum(np.random.randn(n) * 0.008)
    frames = []
    for tk in tickers:
        price  = 100 * np.exp(np.cumsum(np.random.randn(n) * 0.012 + 0.0002) + 0.6 * market)
        volume = np.random.uniform(1e6, 5e6, n) * (1 + 0.5 * np.random.randn(n).clip(-1, 1))
        df = pd.DataFrame({"close": price, "volume": volume}, index=dates)
        df.index = pd.MultiIndex.from_product([[tk], dates], names=["ticker", "date"])
        frames.append(df)

    features = pd.concat(frames)

    strat = ShortTermReversalStrategy(
        name="str_test",
        universe=tickers,
        params={
            "lookback_days":    [5, 10, 15, 20],
            "zscore_entry":     0.3,
            "regime_filter":    True,
            "cross_section_norm": True,
            "vol_target":       0.10,
        },
    )

    port = strat.generate_portfolio_signals(features, universe=tickers)
    df   = port.to_dataframe()

    print("\n" + "=" * 65)
    print("ShortTermReversalStrategy 포트폴리오 신호")
    print("=" * 65)
    cols = ["signal", "confidence", "direction"]
    cols += [c for c in ["ext_5d", "ext_10d", "raw_score"] if c in df.columns]
    print(df[cols].to_string())
    print(f"\nMetadata:")
    for k, v in port.metadata.items():
        print(f"  {k}: {v}")

    # 단일 종목 신호
    print("\n" + "=" * 65)
    print("단일 종목 신호 (AAPL)")
    print("=" * 65)
    aapl_feat = features.xs("AAPL", level="ticker")
    sig = strat.generate_signal(aapl_feat, "AAPL")
    print(f"signal={sig.signal:+.4f}  confidence={sig.confidence:.4f}  dir={sig.direction.value}")
    print(f"metadata={sig.metadata}")

    # 반전 신호 이력
    print("\n" + "=" * 65)
    print("AAPL 반전 신호 이력 (최근 5행)")
    print("=" * 65)
    aapl_prices = aapl_feat["close"]
    aapl_volume = aapl_feat["volume"]
    series_df   = strat.compute_reversal_series(aapl_prices, aapl_volume)
    if not series_df.empty:
        print(series_df.tail(5).to_string())

    # 과매수/과매도 스냅샷
    print("\n" + "=" * 65)
    print("유니버스 과매수/과매도 스냅샷")
    print("=" * 65)
    snap = strat.get_overextension_snapshot(features, tickers)
    if not snap.empty:
        print(snap.to_string())
