"""
strategies/factor/factor_timing.py

팩터 타이밍 (Factor Timing)
- 시장 체제(Regime) 감지: HMM + 규칙 기반 하이브리드
- 체제별 팩터 가중치 동적 조정
- 팩터 모멘텀 (최근 IC 기반 가중치 부스트)
- 매크로 변수 기반 체제 전환 신호
"""


from __future__ import annotations
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import logging
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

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
from strategies.factor.multi_factor import (
    FactorCalculator,
    FactorCombiner,
    FactorName,
    FactorScores,
    MultiFactorStrategy,
)

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")


# ──────────────────────────────────────────────
# 체제 감지 엔진
# ──────────────────────────────────────────────

@dataclass
class RegimeState:
    """현재 시장 체제 상태"""
    regime:        MarketRegime
    confidence:    float                  # 체제 확신도 [0, 1]
    probabilities: Dict[str, float]       # 각 체제별 확률
    indicators:    Dict[str, float]       # 감지에 사용된 지표값
    timestamp:     pd.Timestamp = field(default_factory=pd.Timestamp.utcnow)

    def __repr__(self) -> str:
        return (
            f"RegimeState(regime={self.regime.value}, "
            f"confidence={self.confidence:.2f})"
        )


class RegimeDetector:
    """
    하이브리드 시장 체제 감지기

    방법 1: GMM (Gaussian Mixture Model) — 수익률 분포로 체제 분류
    방법 2: 규칙 기반 — 추세 + 변동성 + 매크로 지표
    방법 3: 앙상블 — 두 방법의 가중 결합
    """

    # 체제별 기본 팩터 가중치 (AQR 연구 기반)
    REGIME_FACTOR_WEIGHTS: Dict[MarketRegime, Dict[str, float]] = {
        MarketRegime.BULL_TREND: {
            "qmj": 0.15, "hml": 0.15, "smb": 0.20,
            "mom": 0.35, "bab": 0.15,
        },
        MarketRegime.BEAR_TREND: {
            "qmj": 0.35, "hml": 0.25, "smb": 0.05,
            "mom": 0.10, "bab": 0.25,
        },
        MarketRegime.HIGH_VOL: {
            "qmj": 0.40, "hml": 0.15, "smb": 0.05,
            "mom": 0.10, "bab": 0.30,
        },
        MarketRegime.LOW_VOL: {
            "qmj": 0.20, "hml": 0.20, "smb": 0.20,
            "mom": 0.25, "bab": 0.15,
        },
        MarketRegime.RISK_OFF: {
            "qmj": 0.45, "hml": 0.10, "smb": 0.05,
            "mom": 0.05, "bab": 0.35,
        },
        MarketRegime.RISK_ON: {
            "qmj": 0.15, "hml": 0.20, "smb": 0.25,
            "mom": 0.30, "bab": 0.10,
        },
        MarketRegime.UNKNOWN: {
            "qmj": 0.25, "hml": 0.25, "smb": 0.10,
            "mom": 0.25, "bab": 0.15,
        },
    }

    def __init__(
        self,
        vol_window:      int   = 21,
        trend_window:    int   = 200,
        vol_threshold:   float = 0.20,    # 연간 변동성 고/저 경계
        n_gmm_states:    int   = 4,
        gmm_window:      int   = 252,
        ensemble_weight: float = 0.4,     # GMM 가중치 (1-w = 규칙 기반)
    ) -> None:
        self.vol_window      = vol_window
        self.trend_window    = trend_window
        self.vol_threshold   = vol_threshold
        self.n_gmm_states    = n_gmm_states
        self.gmm_window      = gmm_window
        self.ensemble_weight = ensemble_weight

        self._gmm:          Optional[GaussianMixture] = None
        self._scaler:       Optional[StandardScaler]  = None
        self._gmm_labels:   Optional[np.ndarray]      = None
        self._regime_map:   Dict[int, MarketRegime]   = {}

    # ── GMM 학습 ─────────────────────────────

    def fit_gmm(self, market_returns: pd.Series) -> "RegimeDetector":
        """수익률 분포로 GMM 학습"""
        if len(market_returns) < self.gmm_window:
            return self

        features = self._build_gmm_features(market_returns)
        if features is None or len(features) < 30:
            return self

        self._scaler = StandardScaler()
        scaled       = self._scaler.fit_transform(features)

        self._gmm = GaussianMixture(
            n_components=self.n_gmm_states,
            covariance_type="full",
            n_init=5,
            random_state=42,
        )
        self._gmm.fit(scaled)
        labels = self._gmm.predict(scaled)

        # GMM 상태 → MarketRegime 매핑 (변동성 기준 정렬)
        state_vols = {}
        for state in range(self.n_gmm_states):
            mask  = labels == state
            vol_s = features[mask, 1].mean() if mask.sum() > 0 else 0
            state_vols[state] = vol_s

        # 변동성 낮은 순 정렬
        sorted_states = sorted(state_vols, key=state_vols.get)
        regime_list   = [
            MarketRegime.LOW_VOL,
            MarketRegime.BULL_TREND,
            MarketRegime.BEAR_TREND,
            MarketRegime.HIGH_VOL,
        ]
        self._regime_map = {
            state: regime_list[i % len(regime_list)]
            for i, state in enumerate(sorted_states)
        }
        return self

    def _build_gmm_features(self, returns: pd.Series) -> Optional[np.ndarray]:
        """GMM 입력 피처: [수익률, 변동성, 스큐, 자기상관]"""
        if len(returns) < 30:
            return None
        roll_ret  = returns.rolling(self.vol_window).mean().dropna()
        roll_vol  = returns.rolling(self.vol_window).std().dropna()
        roll_skew = returns.rolling(self.vol_window).skew().dropna()

        common = roll_ret.index.intersection(roll_vol.index).intersection(roll_skew.index)
        if len(common) < 30:
            return None

        return np.column_stack([
            roll_ret[common].values,
            roll_vol[common].values,
            roll_skew[common].values,
        ])

    # ── GMM 체제 예측 ────────────────────────

    def predict_gmm(self, market_returns: pd.Series) -> Tuple[MarketRegime, float]:
        """GMM으로 현재 체제 예측"""
        if self._gmm is None or self._scaler is None:
            return MarketRegime.UNKNOWN, 0.0

        features = self._build_gmm_features(market_returns)
        if features is None or len(features) == 0:
            return MarketRegime.UNKNOWN, 0.0

        last_feat = features[-1:, :]
        scaled    = self._scaler.transform(last_feat)

        probs      = self._gmm.predict_proba(scaled)[0]
        best_state = int(np.argmax(probs))
        confidence = float(probs[best_state])
        regime     = self._regime_map.get(best_state, MarketRegime.UNKNOWN)
        return regime, confidence

    # ── 규칙 기반 체제 감지 ──────────────────

    def detect_rule_based(
        self,
        market_returns: pd.Series,
        macro_features: Optional[pd.DataFrame] = None,
    ) -> Tuple[MarketRegime, float, Dict[str, float]]:
        """
        규칙 기반 체제 감지

        지표:
        - 추세: 현재 수준 vs 200일 평균
        - 변동성: 21일 실현 변동성
        - 모멘텀: 12-1월 수익률
        - 매크로: 수익률 곡선, VIX 대용 (있을 경우)
        """
        if len(market_returns) < self.trend_window:
            return MarketRegime.UNKNOWN, 0.0, {}

        # 누적 지수 (수익률 → 가격 재구성)
        cum_ret = (1 + market_returns).cumprod()

        # 지표 계산
        ma200    = cum_ret.rolling(self.trend_window).mean().iloc[-1]
        current  = cum_ret.iloc[-1]
        rv21     = float(market_returns.rolling(self.vol_window).std().iloc[-1] * np.sqrt(252))
        rv63     = float(market_returns.rolling(63).std().iloc[-1] * np.sqrt(252))
        mom12_1  = float((cum_ret.iloc[-22] / cum_ret.iloc[-252] - 1) if len(cum_ret) >= 252 else 0)

        # 최근 드로우다운
        peak      = cum_ret.rolling(252).max().iloc[-1]
        drawdown  = float((current - peak) / peak)

        indicators = {
            "above_ma200":  float(current / ma200 - 1),
            "rv21":         rv21,
            "rv63":         rv63,
            "momentum":     mom12_1,
            "drawdown":     drawdown,
        }

        # 매크로 지표 보완 (있을 경우)
        yield_spread = 0.0
        vix_level    = rv21 * 100  # VIX 대용
        if macro_features is not None:
            if "yield_spread" in macro_features.columns:
                yield_spread = float(macro_features["yield_spread"].iloc[-1])
            if "vix" in macro_features.columns:
                vix_level = float(macro_features["vix"].iloc[-1])

        indicators["yield_spread"] = yield_spread
        indicators["vix_level"]    = vix_level

        # ── 체제 분류 규칙 ────────────────────
        # RISK_OFF: 드로우다운 심각 + 변동성 급등
        if drawdown < -0.15 and rv21 > 0.30:
            return MarketRegime.RISK_OFF, 0.85, indicators

        # HIGH_VOL: 변동성 매우 높음
        if rv21 > self.vol_threshold * 1.5:
            return MarketRegime.HIGH_VOL, 0.80, indicators

        # BEAR_TREND: 추세 아래 + 모멘텀 음수
        if current < ma200 * 0.97 and mom12_1 < -0.05:
            return MarketRegime.BEAR_TREND, 0.75, indicators

        # BULL_TREND: 추세 위 + 모멘텀 양수
        if current > ma200 * 1.03 and mom12_1 > 0.05:
            regime_conf = min(0.5 + abs(mom12_1), 0.90)
            return MarketRegime.BULL_TREND, regime_conf, indicators

        # LOW_VOL: 변동성 낮음
        if rv21 < self.vol_threshold * 0.6:
            return MarketRegime.LOW_VOL, 0.70, indicators

        # RISK_ON: 수익률 곡선 양수 + 추세 양호
        if yield_spread > 0.005 and current > ma200:
            return MarketRegime.RISK_ON, 0.65, indicators

        return MarketRegime.BULL_TREND, 0.50, indicators

    # ── 앙상블 체제 감지 ─────────────────────

    def detect(
        self,
        market_returns:  pd.Series,
        macro_features:  Optional[pd.DataFrame] = None,
    ) -> RegimeState:
        """
        GMM + 규칙 기반 앙상블 체제 감지

        Returns
        -------
        RegimeState
        """
        # 규칙 기반
        rule_regime, rule_conf, indicators = self.detect_rule_based(
            market_returns, macro_features
        )

        # GMM (학습된 경우)
        gmm_regime, gmm_conf = self.predict_gmm(market_returns)

        # 앙상블
        if self._gmm is not None and gmm_conf > 0.5:
            w_gmm  = self.ensemble_weight
            w_rule = 1.0 - w_gmm

            # 두 방법이 일치하면 신뢰도 부스트
            if gmm_regime == rule_regime:
                final_regime = rule_regime
                final_conf   = min(rule_conf * w_rule + gmm_conf * w_gmm + 0.1, 1.0)
            else:
                # 불일치 시 규칙 기반 우선
                final_regime = rule_regime
                final_conf   = rule_conf * 0.7
        else:
            final_regime = rule_regime
            final_conf   = rule_conf

        probs = {r.value: 0.0 for r in MarketRegime}
        probs[final_regime.value] = final_conf
        probs[MarketRegime.UNKNOWN.value] = 1.0 - final_conf

        return RegimeState(
            regime=final_regime,
            confidence=final_conf,
            probabilities=probs,
            indicators=indicators,
        )

    def get_regime_weights(self, regime: MarketRegime) -> Dict[str, float]:
        """체제별 팩터 가중치 반환"""
        return self.REGIME_FACTOR_WEIGHTS.get(regime, self.REGIME_FACTOR_WEIGHTS[MarketRegime.UNKNOWN])


# ──────────────────────────────────────────────
# 팩터 모멘텀 추적기
# ──────────────────────────────────────────────

class FactorMomentumTracker:
    """
    팩터 모멘텀 추적
    - 최근 N기간 팩터 수익률로 팩터 모멘텀 계산
    - 높은 모멘텀 팩터에 가중치 부스트
    """

    def __init__(
        self,
        window:        int   = 63,    # 팩터 모멘텀 측정 기간
        skip:          int   = 5,     # 최근 제외 기간 (거래일)
        boost_factor:  float = 0.30,  # 모멘텀 기반 가중치 부스트 최대치
    ) -> None:
        self.window       = window
        self.skip         = skip
        self.boost_factor = boost_factor

        # 팩터 수익률 이력 {factor: [returns]}
        self._factor_returns: Dict[str, List[float]] = {
            f.value: [] for f in FactorName
        }

    def update(self, factor_returns: Dict[str, float]) -> None:
        """팩터 수익률 이력 업데이트"""
        for fname, ret in factor_returns.items():
            if fname in self._factor_returns and not np.isnan(ret):
                self._factor_returns[fname].append(ret)

    def factor_momentum_score(self) -> Dict[str, float]:
        """
        팩터별 모멘텀 스코어 계산
        (window - skip) 기간 누적 수익률 → 정규화

        Returns
        -------
        Dict[str, float] : factor → momentum_score [-1, 1]
        """
        scores = {}
        for fname, rets in self._factor_returns.items():
            if len(rets) < self.window + self.skip:
                scores[fname] = 0.0
                continue
            window_rets = rets[-(self.window + self.skip): -self.skip if self.skip > 0 else None]
            cum_ret     = float(np.sum(window_rets))
            scores[fname] = float(np.clip(cum_ret / 0.20, -1.0, 1.0))  # 20% 기준 정규화

        return scores

    def momentum_adjusted_weights(
        self,
        base_weights: Dict[str, float],
    ) -> Dict[str, float]:
        """
        팩터 모멘텀으로 기본 가중치 조정

        높은 모멘텀 팩터 → 가중치 증가
        낮은 모멘텀 팩터 → 가중치 감소
        """
        mom_scores  = self.factor_momentum_score()
        adjusted    = {}
        total_w     = 0.0

        for fname, base_w in base_weights.items():
            mom_s      = mom_scores.get(fname, 0.0)
            boost      = 1.0 + self.boost_factor * mom_s
            new_w      = max(base_w * boost, 0.01)
            adjusted[fname] = new_w
            total_w        += new_w

        # 재정규화
        return {f: w / total_w for f, w in adjusted.items()}


# ──────────────────────────────────────────────
# 메인 전략 클래스
# ──────────────────────────────────────────────

class FactorTimingStrategy(BaseStrategy, SignalSmoothingMixin, PositionSizingMixin):
    """
    팩터 타이밍 전략 (Factor Timing)

    MultiFactorStrategy를 기반으로 체제별 팩터 가중치를 동적 조정

    동작 흐름
    ---------
    1. RegimeDetector로 현재 시장 체제 감지
    2. 체제별 사전 정의 가중치 로드
    3. FactorMomentumTracker로 최근 팩터 성과 반영
    4. 조정된 가중치로 MultiFactorStrategy 신호 생성
    5. 체제 확신도로 신호 스케일링

    입력 DataFrame 컬럼
    --------------------
    필수 : 'close' 또는 'adj_close'
    권장 : 재무 지표 (multi_factor 동일)
    선택 : 'market_returns' (별도 시장 수익률)
            매크로 지표 (yield_spread, vix 등)
    """

    STRATEGY_TYPE    = StrategyType.FACTOR
    REQUIRED_COLUMNS = ["close"]
    MIN_HISTORY      = 252

    DEFAULT_PARAMS: Dict[str, Any] = {
        # 체제 감지
        "regime_vol_window":     21,
        "regime_trend_window":   200,
        "regime_vol_threshold":  0.20,
        "use_gmm":               True,
        "gmm_states":            4,
        "gmm_window":            252,
        # 팩터 모멘텀
        "factor_momentum":       True,
        "fm_window":             63,
        "fm_boost":              0.30,
        # 체제 가중치 혼합
        "regime_weight_blend":   0.7,    # 체제 가중치 비중 (1-x = 기본 가중치)
        # 신호 스케일링
        "regime_conf_scale":     True,   # 체제 확신도로 신호 스케일
        # MultiFactorStrategy 기본 파라미터 (전달)
        "base_factor_params": {
            "active_factors":   ["qmj", "hml", "smb", "mom", "bab"],
            "long_quantile":    0.30,
            "short_quantile":   0.30,
            "vol_target":       0.12,
            "combine_method":   "weighted",
        },
        # 이력 추적
        "regime_history_len":    252,
    }

    def __init__(
        self,
        name:     str                      = "factor_timing",
        universe: Optional[List[str]]      = None,
        params:   Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        merged = {**self.DEFAULT_PARAMS, **(params or {})}
        super().__init__(name=name, universe=universe or [], params=merged, **kwargs)

        # 체제 감지기
        self.regime_detector = RegimeDetector(
            vol_window=self.params["regime_vol_window"],
            trend_window=self.params["regime_trend_window"],
            vol_threshold=self.params["regime_vol_threshold"],
            n_gmm_states=self.params["gmm_states"],
            gmm_window=self.params["gmm_window"],
            ensemble_weight=0.4 if self.params["use_gmm"] else 0.0,
        )

        # 팩터 모멘텀 추적기
        self.factor_momentum_tracker = FactorMomentumTracker(
            window=self.params["fm_window"],
            boost_factor=self.params["fm_boost"],
        ) if self.params["factor_momentum"] else None

        # 기반 팩터 전략
        base_params = self.params.get("base_factor_params", {})
        self.base_strategy = MultiFactorStrategy(
            name=f"{name}_base",
            universe=universe or [],
            params=base_params,
        )

        # 상태
        self._current_regime:   Optional[RegimeState] = None
        self._current_weights:  Dict[str, float]      = {}
        self._regime_history:   List[RegimeState]     = []
        self._weight_history:   List[Dict[str, float]] = []

    # ══════════════════════════════════════════
    # 학습 (GMM 학습)
    # ══════════════════════════════════════════

    def fit(
        self,
        features: pd.DataFrame,
        **kwargs: Any,
    ) -> "FactorTimingStrategy":
        """GMM 체제 감지기 학습"""
        self.logger.info("[%s] 팩터 타이밍 학습 시작...", self.name)

        market_returns = self._extract_market_returns(features)
        if market_returns is not None and self.params["use_gmm"]:
            self.regime_detector.fit_gmm(market_returns)
            self.logger.info("[%s] GMM 학습 완료", self.name)

        self._is_fitted = True
        return self

    # ══════════════════════════════════════════
    # 체제 감지 & 가중치 계산
    # ══════════════════════════════════════════

    def detect_regime(
        self,
        market_returns: pd.Series,
        macro_features: Optional[pd.DataFrame] = None,
    ) -> RegimeState:
        """현재 시장 체제 감지"""
        regime_state = self.regime_detector.detect(market_returns, macro_features)
        self._current_regime = regime_state

        # 이력 저장
        self._regime_history.append(regime_state)
        if len(self._regime_history) > self.params["regime_history_len"]:
            self._regime_history.pop(0)

        return regime_state

    def compute_dynamic_weights(
        self,
        regime_state: RegimeState,
    ) -> Dict[str, float]:
        """
        체제 + 팩터 모멘텀 기반 동적 팩터 가중치

        공식:
        w_final = blend × w_regime + (1 - blend) × w_default
        → 팩터 모멘텀으로 추가 조정
        """
        blend         = self.params["regime_weight_blend"]
        w_regime      = self.regime_detector.get_regime_weights(regime_state.regime)
        w_default     = RegimeDetector.REGIME_FACTOR_WEIGHTS[MarketRegime.UNKNOWN]

        # 체제 신뢰도로 blend 조정
        eff_blend = blend * regime_state.confidence

        # 기본 + 체제 가중치 혼합
        active = self.params.get("base_factor_params", {}).get(
            "active_factors", ["qmj", "hml", "smb", "mom", "bab"]
        )
        blended: Dict[str, float] = {}
        for fname in active:
            w_r = w_regime.get(fname, 0.0)
            w_d = w_default.get(fname, 1.0 / len(active))
            blended[fname] = eff_blend * w_r + (1 - eff_blend) * w_d

        # 재정규화
        total = sum(blended.values())
        if total > 0:
            blended = {f: w / total for f, w in blended.items()}

        # 팩터 모멘텀 조정
        if self.factor_momentum_tracker is not None:
            blended = self.factor_momentum_tracker.momentum_adjusted_weights(blended)

        self._current_weights = blended
        self._weight_history.append(blended.copy())

        return blended

    # ══════════════════════════════════════════
    # BaseStrategy 구현
    # ══════════════════════════════════════════

    def generate_signal(
        self,
        features: pd.DataFrame,
        ticker:   str,
        **kwargs: Any,
    ) -> Signal:
        """단일 종목 팩터 타이밍 신호"""
        self.validate_features(features)
        if not self.check_min_history(features):
            return self._flat_signal("insufficient_history")

        # 체제 감지
        market_returns = self._extract_market_returns(features)
        if market_returns is None:
            return self._flat_signal("no_market_returns")

        regime_state   = self.detect_regime(market_returns)
        dyn_weights    = self.compute_dynamic_weights(regime_state)

        # 기반 전략에 동적 가중치 주입
        self.base_strategy.combiner.weights = dyn_weights

        # 기반 전략 신호 생성
        base_signal = self.base_strategy.generate_signal(features, ticker)

        # 체제 확신도 스케일링
        if self.params["regime_conf_scale"]:
            scale       = 0.5 + 0.5 * regime_state.confidence
            new_signal  = base_signal.signal * scale
        else:
            new_signal  = base_signal.signal

        meta = {
            **base_signal.metadata,
            "regime":           regime_state.regime.value,
            "regime_confidence": round(regime_state.confidence, 4),
            "dynamic_weights":  {k: round(v, 4) for k, v in dyn_weights.items()},
        }

        return Signal(
            signal=self._normalise_signal(new_signal),
            confidence=base_signal.confidence * regime_state.confidence,
            direction=self._signal_to_direction(new_signal),
            metadata=meta,
        )

    def generate_portfolio_signals(
        self,
        features:  pd.DataFrame,
        universe:  Optional[List[str]] = None,
        **kwargs:  Any,
    ) -> PortfolioSignal:
        """포트폴리오 수준 팩터 타이밍 신호"""
        tickers = universe or self.universe
        if not tickers:
            raise ValueError("universe가 비어있습니다.")

        # ── 체제 감지 ────────────────────────
        market_returns = self._extract_market_returns(features)
        if market_returns is None:
            self.logger.warning("[%s] 시장 수익률 없음 - 기본 체제 사용", self.name)
            regime_state = RegimeState(
                regime=MarketRegime.UNKNOWN,
                confidence=0.5,
                probabilities={},
                indicators={},
            )
        else:
            regime_state = self.detect_regime(
                market_returns,
                kwargs.get("macro_features"),
            )

        # ── 동적 가중치 계산 ──────────────────
        dyn_weights = self.compute_dynamic_weights(regime_state)

        # ── 기반 팩터 전략에 가중치 주입 ─────
        self.base_strategy.universe         = tickers
        self.base_strategy.combiner.weights = dyn_weights

        # ── 기반 전략 포트폴리오 신호 생성 ───
        base_port = self.base_strategy.generate_portfolio_signals(
            features,
            universe=tickers,
            **{k: v for k, v in kwargs.items() if k != "macro_features"},
        )

        # ── 체제 확신도 스케일링 ─────────────
        scaled_signals: Dict[str, Signal] = {}
        conf_scale = 0.5 + 0.5 * regime_state.confidence if self.params["regime_conf_scale"] else 1.0

        for ticker, sig in base_port.signals.items():
            new_sig_val = sig.signal * conf_scale
            scaled_signals[ticker] = Signal(
                signal=self._normalise_signal(new_sig_val),
                confidence=self._clip_confidence(sig.confidence * regime_state.confidence),
                direction=self._signal_to_direction(new_sig_val),
                metadata={
                    **sig.metadata,
                    "regime":           regime_state.regime.value,
                    "regime_confidence": round(regime_state.confidence, 4),
                },
            )

        # ── 팩터 모멘텀 업데이트 ─────────────
        if self.factor_momentum_tracker is not None:
            self._update_factor_momentum(features, tickers)

        n_long  = sum(1 for s in scaled_signals.values() if s.direction == Direction.LONG)
        n_short = sum(1 for s in scaled_signals.values() if s.direction == Direction.SHORT)

        return PortfolioSignal(
            signals=scaled_signals,
            regime=regime_state.regime,
            strategy_name=self.name,
            metadata={
                "regime":             regime_state.regime.value,
                "regime_confidence":  round(regime_state.confidence, 4),
                "regime_indicators":  {k: round(v, 4) for k, v in regime_state.indicators.items()},
                "dynamic_weights":    {k: round(v, 4) for k, v in dyn_weights.items()},
                "n_long":             n_long,
                "n_short":            n_short,
                "conf_scale":         round(conf_scale, 4),
            },
        )

    # ══════════════════════════════════════════
    # 분석 유틸리티
    # ══════════════════════════════════════════

    def get_regime_history(self) -> pd.DataFrame:
        """체제 이력 DataFrame"""
        rows = []
        for i, rs in enumerate(self._regime_history):
            rows.append({
                "idx":        i,
                "regime":     rs.regime.value,
                "confidence": rs.confidence,
                **{f"ind_{k}": round(v, 4) for k, v in rs.indicators.items()},
            })
        return pd.DataFrame(rows)

    def get_weight_history(self) -> pd.DataFrame:
        """팩터 가중치 이력 DataFrame"""
        return pd.DataFrame(self._weight_history)

    def regime_factor_performance(
        self,
        factor_returns: pd.DataFrame,
        regime_series:  pd.Series,
    ) -> pd.DataFrame:
        """
        체제별 팩터 평균 수익률 분석

        Parameters
        ----------
        factor_returns : DatetimeIndex × factor_name DataFrame
        regime_series  : DatetimeIndex → MarketRegime 문자열

        Returns
        -------
        DataFrame : 체제 × 팩터 평균 수익률
        """
        combined = factor_returns.copy()
        combined["regime"] = regime_series
        return combined.groupby("regime").mean()

    # ══════════════════════════════════════════
    # 내부 헬퍼
    # ══════════════════════════════════════════

    def _extract_market_returns(
        self,
        features: pd.DataFrame,
    ) -> Optional[pd.Series]:
        """feature에서 시장 수익률 추출"""
        # 1. market_returns 컬럼 직접 사용
        if "market_returns" in features.columns:
            return features["market_returns"].dropna()

        # 2. 단일 인덱스 + close 컬럼
        price_col = "adj_close" if "adj_close" in features.columns else "close"
        if price_col in features.columns and not isinstance(features.index, pd.MultiIndex):
            return features[price_col].pct_change().dropna()

        # 3. MultiIndex에서 첫 번째 ticker 사용 (시장 proxy)
        if isinstance(features.index, pd.MultiIndex):
            idx_names    = features.index.names
            ticker_level = 0 if idx_names[0] != "date" else 1
            first_ticker = features.index.get_level_values(ticker_level)[0]
            subset       = features.xs(first_ticker, level=ticker_level)
            if price_col in subset.columns:
                return subset[price_col].pct_change().dropna()

        return None

    def _update_factor_momentum(
        self,
        features: pd.DataFrame,
        tickers:  List[str],
    ) -> None:
        """팩터 모멘텀 이력 업데이트 (간략화 버전)"""
        if self.factor_momentum_tracker is None:
            return

        # 이번 기간 팩터 수익률 추정 (크로스섹션 상위-하위 스프레드)
        features_dict = self.base_strategy._extract_ticker_features(features, tickers)
        scores_list   = {}
        for ticker in tickers:
            if ticker in features_dict:
                scores_list[ticker] = self.base_strategy._compute_factor_scores(
                    features_dict[ticker], ticker
                )

        if not scores_list:
            return

        for fname in ["qmj", "hml", "smb", "mom", "bab"]:
            vals = [getattr(s, fname) for s in scores_list.values()
                    if getattr(s, fname) is not None]
            if len(vals) < 4:
                continue
            # 상위 30% 평균 - 하위 30% 평균 (팩터 롱-숏 수익률 추정)
            arr = sorted(vals)
            n   = len(arr)
            cut = max(1, n // 3)
            factor_ret = float(np.mean(arr[-cut:]) - np.mean(arr[:cut]))
            self.factor_momentum_tracker.update({fname: factor_ret})


# ──────────────────────────────────────────────
# 동작 테스트
# ──────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    np.random.seed(7)

    dates   = pd.date_range("2019-01-01", periods=750, freq="B")
    n       = len(dates)
    tickers = ["AAPL", "MSFT", "GOOG", "AMZN", "META", "NVDA", "JPM", "BAC", "XOM", "JNJ"]

    all_frames = []
    for tk in tickers:
        price = np.cumprod(1 + np.random.randn(n) * 0.012 + 0.0003) * 100
        df = pd.DataFrame({
            "close":          price,
            "roe":            np.random.uniform(0.05, 0.25, n),
            "roa":            np.random.uniform(0.02, 0.15, n),
            "book_to_price":  np.random.uniform(0.1, 2.0, n),
            "pe_ratio":       np.random.uniform(10, 40, n),
            "market_cap":     np.random.uniform(1e9, 2e12, n),
            "debt_to_equity": np.random.uniform(0.1, 3.0, n),
            "earnings_yield": np.random.uniform(0.02, 0.10, n),
            "market_returns": np.random.randn(n) * 0.010 + 0.0003,
        }, index=dates)
        df.index = pd.MultiIndex.from_product([[tk], dates], names=["ticker", "date"])
        all_frames.append(df)

    features = pd.concat(all_frames)

    strat = FactorTimingStrategy(
        name="factor_timing_test",
        universe=tickers,
        params={
            "use_gmm": True,
            "regime_vol_threshold": 0.18,
            "factor_momentum": True,
            "regime_weight_blend": 0.7,
        },
    )

    strat.fit(features)
    port = strat.generate_portfolio_signals(features, universe=tickers)
    df_out = port.to_dataframe()

    print("\n" + "=" * 70)
    print("FactorTimingStrategy 테스트 결과")
    print("=" * 70)
    cols = ["signal", "confidence", "direction", "regime", "composite"]
    avail = [c for c in cols if c in df_out.columns]
    print(df_out[avail].to_string())

    print(f"\n[포트폴리오 Metadata]")
    for k, v in port.metadata.items():
        print(f"  {k}: {v}")

    print(f"\n[체제 이력 (최근 5개)]")
    rh = strat.get_regime_history()
    if not rh.empty:
        print(rh[["regime", "confidence"]].tail(5).to_string())

    print(f"\n[동적 가중치 이력 (최근 3개)]")
    wh = strat.get_weight_history()
    if not wh.empty:
        print(wh.tail(3).to_string())
