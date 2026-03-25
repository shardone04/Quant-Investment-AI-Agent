"""
strategies/ensemble/strategy_combiner.py

전략 앙상블 & 동적 가중치 조합기
- 시장 체제별 전략 가중치 동적 조정
- 상관관계 기반 분산화 (최소 분산 결합)
- 전략별 성과 추적 (Sharpe, IC, 드로우다운)
- 신호 충돌 해소 & 포지션 한도 적용
- 위험 예산 배분 (Risk Parity)
"""


from __future__ import annotations
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import logging
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr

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
# 전략 성과 추적기
# ──────────────────────────────────────────────

@dataclass
class StrategyPerformance:
    """단일 전략의 실시간 성과 통계"""
    name:           str
    signal_history: List[float]          = field(default_factory=list)
    return_history: List[float]          = field(default_factory=list)
    regime_history: List[str]            = field(default_factory=list)

    # 성과 지표 캐시
    _sharpe:        float = 0.0
    _ic:            float = 0.0
    _max_dd:        float = 0.0
    _hit_rate:      float = 0.5
    _calmar:        float = 0.0

    def update(
        self,
        signal:   float,
        realised: float,
        regime:   str = "unknown",
    ) -> None:
        self.signal_history.append(signal)
        self.return_history.append(realised)
        self.regime_history.append(regime)

    def compute_stats(self, window: int = 63) -> Dict[str, float]:
        """최근 window 기간 성과 지표 계산"""
        if len(self.return_history) < 10:
            return {"sharpe": 0.0, "ic": 0.0, "max_dd": 0.0, "hit_rate": 0.5, "calmar": 0.0}

        rets  = np.array(self.return_history[-window:])
        sigs  = np.array(self.signal_history[-window:])

        # Sharpe (연환산)
        mean_r = rets.mean()
        std_r  = rets.std()
        sharpe = float((mean_r / (std_r + 1e-8)) * np.sqrt(252)) if std_r > 0 else 0.0

        # IC (Spearman)
        ic = 0.0
        if len(sigs) == len(rets) and len(sigs) > 5:
            ic_val, _ = spearmanr(sigs[:-1], rets[1:])   # 신호 → 다음 수익률
            ic = float(ic_val) if not np.isnan(ic_val) else 0.0

        # 최대 드로우다운
        cum  = np.cumprod(1 + np.clip(rets, -0.5, 0.5))
        peak = np.maximum.accumulate(cum)
        dd   = (cum - peak) / (peak + 1e-8)
        max_dd = float(dd.min())

        # 적중률 (신호 방향 = 수익률 방향)
        if len(sigs) > 1:
            hit_rate = float(np.mean(np.sign(sigs[:-1]) == np.sign(rets[1:])))
        else:
            hit_rate = 0.5

        # Calmar (연환산 수익 / |최대 드로우다운|)
        calmar = float(mean_r * 252 / (abs(max_dd) + 1e-8)) if max_dd < 0 else 0.0

        self._sharpe   = sharpe
        self._ic       = ic
        self._max_dd   = max_dd
        self._hit_rate = hit_rate
        self._calmar   = calmar

        return {
            "sharpe":   round(sharpe, 4),
            "ic":       round(ic, 4),
            "max_dd":   round(max_dd, 4),
            "hit_rate": round(hit_rate, 4),
            "calmar":   round(calmar, 4),
        }

    def regime_performance(self) -> pd.DataFrame:
        """체제별 평균 성과"""
        if not self.return_history:
            return pd.DataFrame()
        df = pd.DataFrame({
            "signal": self.signal_history,
            "return": self.return_history,
            "regime": self.regime_history,
        })
        return df.groupby("regime").agg(
            mean_return=("return", "mean"),
            sharpe=("return", lambda x: x.mean() / (x.std() + 1e-8) * np.sqrt(252)),
            n_obs=("return", "count"),
        ).round(4)


# ──────────────────────────────────────────────
# 가중치 최적화기
# ──────────────────────────────────────────────

class WeightOptimiser:
    """
    전략 가중치 최적화

    지원 방식:
    1. equal          : 균등 가중
    2. performance    : Sharpe 비례 가중
    3. min_variance   : 최소 분산 포트폴리오 (신호 상관관계 기반)
    4. risk_parity    : 리스크 패리티 (동일 변동성 기여)
    5. max_diversification: 최대 분산화 비율
    """

    def __init__(
        self,
        method:         str   = "risk_parity",
        min_weight:     float = 0.02,
        max_weight:     float = 0.60,
        regularisation: float = 1e-4,
    ) -> None:
        self.method         = method
        self.min_weight     = min_weight
        self.max_weight     = max_weight
        self.regularisation = regularisation

    def optimise(
        self,
        strategy_names: List[str],
        sharpes:        Dict[str, float],
        signal_matrix:  Optional[pd.DataFrame] = None,  # 전략별 신호 이력
    ) -> Dict[str, float]:
        """
        가중치 최적화 수행

        Returns
        -------
        Dict[str, float] : 재정규화된 가중치
        """
        n = len(strategy_names)
        if n == 0:
            return {}
        if n == 1:
            return {strategy_names[0]: 1.0}

        if self.method == "equal":
            return {s: 1.0 / n for s in strategy_names}

        if self.method == "performance":
            return self._performance_weights(strategy_names, sharpes)

        if signal_matrix is not None and len(signal_matrix) >= 10:
            cov = self._signal_covariance(signal_matrix, strategy_names)
        else:
            cov = np.eye(n) * 0.01

        if self.method == "min_variance":
            return self._min_variance(strategy_names, cov)

        if self.method == "risk_parity":
            return self._risk_parity(strategy_names, cov)

        if self.method == "max_diversification":
            return self._max_diversification(strategy_names, cov, sharpes)

        return {s: 1.0 / n for s in strategy_names}

    # ── 성과 기반 ────────────────────────────

    def _performance_weights(
        self,
        names:   List[str],
        sharpes: Dict[str, float],
    ) -> Dict[str, float]:
        raw = {s: max(sharpes.get(s, 0.0), 0.0) for s in names}
        total = sum(raw.values())
        if total == 0:
            return {s: 1.0 / len(names) for s in names}
        w = {s: v / total for s, v in raw.items()}
        return self._clip_weights(w, names)

    # ── 공분산 추출 ──────────────────────────

    def _signal_covariance(
        self,
        signal_matrix: pd.DataFrame,
        names:         List[str],
    ) -> np.ndarray:
        """전략 신호 공분산 행렬 (Ledoit-Wolf 축소 적용)"""
        common = [n for n in names if n in signal_matrix.columns]
        if len(common) < 2:
            return np.eye(len(names)) * 0.01

        sub  = signal_matrix[common].dropna()
        if len(sub) < 5:
            return np.eye(len(names)) * 0.01

        cov_raw = sub.cov().values
        # 정규화 추가 (수치 안정성)
        cov = cov_raw + self.regularisation * np.eye(len(common))

        # names 순서에 맞게 재정렬
        n_full = len(names)
        cov_full = np.eye(n_full) * cov.diagonal().mean()
        for i, ni in enumerate(names):
            for j, nj in enumerate(names):
                if ni in common and nj in common:
                    ii = common.index(ni)
                    jj = common.index(nj)
                    cov_full[i, j] = cov[ii, jj]
        return cov_full

    # ── 최소 분산 ────────────────────────────

    def _min_variance(
        self,
        names: List[str],
        cov:   np.ndarray,
    ) -> Dict[str, float]:
        n = len(names)

        def portfolio_var(w):
            return float(w @ cov @ w)

        constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
        bounds      = [(self.min_weight, self.max_weight)] * n
        w0          = np.ones(n) / n

        try:
            result = minimize(
                portfolio_var, w0,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"maxiter": 500, "ftol": 1e-9},
            )
            if result.success:
                w = result.x
            else:
                w = w0
        except Exception:
            w = w0

        w = np.clip(w, self.min_weight, self.max_weight)
        w /= w.sum()
        return dict(zip(names, w.tolist()))

    # ── 리스크 패리티 ────────────────────────

    def _risk_parity(
        self,
        names: List[str],
        cov:   np.ndarray,
    ) -> Dict[str, float]:
        n = len(names)

        def risk_budget_objective(w):
            w     = np.array(w)
            sigma = np.sqrt(w @ cov @ w + 1e-12)
            mrc   = cov @ w / sigma          # 한계 위험 기여
            rc    = w * mrc                  # 위험 기여
            target = sigma / n
            return float(np.sum((rc - target) ** 2))

        constraints = [{"type": "eq", "fun": lambda w: sum(w) - 1.0}]
        bounds      = [(self.min_weight, self.max_weight)] * n
        w0          = np.ones(n) / n

        try:
            result = minimize(
                risk_budget_objective, w0,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"maxiter": 1000, "ftol": 1e-10},
            )
            w = result.x if result.success else w0
        except Exception:
            w = w0

        w = np.clip(w, self.min_weight, self.max_weight)
        w /= w.sum()
        return dict(zip(names, w.tolist()))

    # ── 최대 분산화 ──────────────────────────

    def _max_diversification(
        self,
        names:   List[str],
        cov:     np.ndarray,
        sharpes: Dict[str, float],
    ) -> Dict[str, float]:
        n    = len(names)
        vols = np.sqrt(np.diag(cov))

        def neg_diversification_ratio(w):
            w     = np.array(w)
            port_vol   = np.sqrt(w @ cov @ w + 1e-12)
            weighted_vol = w @ vols
            return -float(weighted_vol / port_vol)

        constraints = [{"type": "eq", "fun": lambda w: sum(w) - 1.0}]
        bounds      = [(self.min_weight, self.max_weight)] * n
        w0          = np.ones(n) / n

        try:
            result = minimize(
                neg_diversification_ratio, w0,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"maxiter": 500},
            )
            w = result.x if result.success else w0
        except Exception:
            w = w0

        w = np.clip(w, self.min_weight, self.max_weight)
        w /= w.sum()
        return dict(zip(names, w.tolist()))

    # ── 가중치 클리핑 ────────────────────────

    def _clip_weights(
        self,
        weights: Dict[str, float],
        names:   List[str],
    ) -> Dict[str, float]:
        w = np.array([weights.get(s, 0.0) for s in names])
        w = np.clip(w, self.min_weight, self.max_weight)
        w /= w.sum()
        return dict(zip(names, w.tolist()))


# ──────────────────────────────────────────────
# 체제별 전략 가중치 테이블
# ──────────────────────────────────────────────

# 시장 체제별 전략 타입 선호도 (AQR / 학술 연구 기반)
REGIME_STRATEGY_PREFERENCES: Dict[MarketRegime, Dict[StrategyType, float]] = {
    MarketRegime.BULL_TREND: {
        # 상승장: 모멘텀 최우선, ML 적극 활용
        StrategyType.MOMENTUM:       0.45,
        StrategyType.FACTOR:         0.25,
        StrategyType.ML_BASED:       0.20,
        StrategyType.MEAN_REVERSION: 0.05,
        StrategyType.ENSEMBLE:       0.05,
    },
    MarketRegime.BEAR_TREND: {
        # 하락장: 팩터 방어 중심, 평균회귀 최소화 (페어트레이딩은 하락장에 불리)
        StrategyType.MOMENTUM:       0.15,
        StrategyType.FACTOR:         0.55,
        StrategyType.ML_BASED:       0.10,
        StrategyType.MEAN_REVERSION: 0.10,  # 0.30→0.10: 하락장 페어트레이딩 회피
        StrategyType.ENSEMBLE:       0.10,
    },
    MarketRegime.HIGH_VOL: {
        # 고변동성: 팩터 방어, 평균회귀 축소 (스프레드 확대 위험)
        StrategyType.MOMENTUM:       0.10,
        StrategyType.FACTOR:         0.45,
        StrategyType.ML_BASED:       0.10,
        StrategyType.MEAN_REVERSION: 0.20,  # 0.45→0.20: 고변동성 시 평균회귀 위험
        StrategyType.ENSEMBLE:       0.15,
    },
    MarketRegime.LOW_VOL: {
        # 저변동성: 균형 배분, 평균회귀 유리
        StrategyType.MOMENTUM:       0.30,
        StrategyType.FACTOR:         0.25,
        StrategyType.ML_BASED:       0.25,
        StrategyType.MEAN_REVERSION: 0.15,
        StrategyType.ENSEMBLE:       0.05,
    },
    MarketRegime.RISK_OFF: {
        # 리스크 오프: 방어적 팩터 집중, ML 최소화, 평균회귀 제한
        StrategyType.MOMENTUM:       0.05,
        StrategyType.FACTOR:         0.60,  # 방어주 팩터에 집중
        StrategyType.ML_BASED:       0.00,
        StrategyType.MEAN_REVERSION: 0.25,  # 0.40→0.25
        StrategyType.ENSEMBLE:       0.10,
    },
    MarketRegime.RISK_ON: {
        # 리스크 온: 모멘텀 + ML 강화
        StrategyType.MOMENTUM:       0.40,
        StrategyType.FACTOR:         0.20,
        StrategyType.ML_BASED:       0.30,
        StrategyType.MEAN_REVERSION: 0.05,
        StrategyType.ENSEMBLE:       0.05,
    },
    MarketRegime.UNKNOWN: {
        # 불명: 모멘텀·팩터 중심, 리스크 균형
        StrategyType.MOMENTUM:       0.30,
        StrategyType.FACTOR:         0.30,
        StrategyType.ML_BASED:       0.25,
        StrategyType.MEAN_REVERSION: 0.10,  # 0.20→0.10
        StrategyType.ENSEMBLE:       0.05,
    },
}


# ──────────────────────────────────────────────
# 신호 충돌 해소기
# ──────────────────────────────────────────────

class SignalConflictResolver:
    """
    전략 간 신호 충돌 해소
    - 다수결 방식
    - 신뢰도 가중 방식
    - 보수적 방식 (약한 신호 우선)
    """

    @staticmethod
    def resolve(
        signals:  Dict[str, Signal],
        weights:  Dict[str, float],
        method:   str = "confidence_weighted",
    ) -> Tuple[float, float, Direction]:
        """
        충돌 신호 해소 → (signal, confidence, direction)

        Parameters
        ----------
        signals : {strategy_name: Signal}
        weights : {strategy_name: weight}
        method  : 'confidence_weighted' | 'majority_vote' | 'conservative'
        """
        if not signals:
            return 0.0, 0.0, Direction.FLAT

        if method == "majority_vote":
            return SignalConflictResolver._majority_vote(signals, weights)
        elif method == "conservative":
            return SignalConflictResolver._conservative(signals, weights)
        else:
            return SignalConflictResolver._confidence_weighted(signals, weights)

    @staticmethod
    def _confidence_weighted(
        signals: Dict[str, Signal],
        weights: Dict[str, float],
    ) -> Tuple[float, float, Direction]:
        total_w     = 0.0
        weighted_s  = 0.0
        weighted_c  = 0.0

        for name, sig in signals.items():
            w = weights.get(name, 1.0 / len(signals))
            # 신호 × 신뢰도 × 가중치
            effective_w  = w * sig.confidence
            weighted_s  += sig.signal * effective_w
            weighted_c  += sig.confidence * w
            total_w     += effective_w

        if total_w == 0:
            return 0.0, 0.0, Direction.FLAT

        final_sig  = weighted_s / total_w
        final_conf = weighted_c / sum(weights.get(n, 1.0 / len(signals)) for n in signals)
        direction  = (Direction.LONG  if final_sig >  0.05 else
                      Direction.SHORT if final_sig < -0.05 else
                      Direction.FLAT)

        return float(np.clip(final_sig, -1.0, 1.0)), float(np.clip(final_conf, 0.0, 1.0)), direction

    @staticmethod
    def _majority_vote(
        signals: Dict[str, Signal],
        weights: Dict[str, float],
    ) -> Tuple[float, float, Direction]:
        vote_long  = sum(weights.get(n, 1.0) for n, s in signals.items() if s.direction == Direction.LONG)
        vote_short = sum(weights.get(n, 1.0) for n, s in signals.items() if s.direction == Direction.SHORT)
        total_vote = sum(weights.get(n, 1.0) for n in signals)

        if vote_long > vote_short:
            direction = Direction.LONG
            strength  = vote_long / (total_vote + 1e-8)
        elif vote_short > vote_long:
            direction = Direction.SHORT
            strength  = -vote_short / (total_vote + 1e-8)
        else:
            return 0.0, 0.3, Direction.FLAT

        conf  = abs(vote_long - vote_short) / (total_vote + 1e-8)
        return float(np.clip(strength, -1.0, 1.0)), float(np.clip(conf, 0.0, 1.0)), direction

    @staticmethod
    def _conservative(
        signals: Dict[str, Signal],
        weights: Dict[str, float],
    ) -> Tuple[float, float, Direction]:
        """보수적: 신호 방향이 일치하는 경우만 포지션"""
        directions = [s.direction for s in signals.values() if s.direction != Direction.FLAT]
        if not directions:
            return 0.0, 0.3, Direction.FLAT

        unique = set(directions)
        if len(unique) > 1:
            # 방향 불일치 → FLAT
            return 0.0, 0.2, Direction.FLAT

        # 전원 일치
        return SignalConflictResolver._confidence_weighted(signals, weights)


# ──────────────────────────────────────────────
# 메인 전략 결합기
# ──────────────────────────────────────────────

class StrategyCombiner(BaseStrategy, SignalSmoothingMixin, PositionSizingMixin):
    """
    전략 앙상블 & 동적 가중치 결합기

    등록된 모든 전략의 신호를 받아
    1. 시장 체제 감지
    2. 체제별 전략 타입 선호도 적용
    3. 개별 전략 성과 기반 가중치 조정
    4. 상관관계 기반 다각화 최적화
    5. 신호 충돌 해소
    6. 포지션 한도 & 위험 예산 적용
    → 최종 포트폴리오 신호 출력

    사용 예시
    ---------
    combiner = StrategyCombiner(...)
    combiner.register(dual_momentum_strategy)
    combiner.register(pairs_trading_strategy)
    combiner.register(multi_factor_strategy)
    combiner.register(lgbm_strategy)

    port_signal = combiner.generate_portfolio_signals(features, universe=tickers)
    """

    STRATEGY_TYPE    = StrategyType.ENSEMBLE
    REQUIRED_COLUMNS = ["close"]
    MIN_HISTORY      = 252

    DEFAULT_PARAMS: Dict[str, Any] = {
        # 가중치 최적화 방식
        "weight_method":       "risk_parity",  # equal/performance/min_variance/risk_parity/max_diversification
        # 체제 반영 강도 [0, 1]
        "regime_blend":        0.60,
        # 개별 전략 성과 반영 강도 [0, 1]
        "performance_blend":   0.30,
        # 성과 측정 윈도우 (거래일)
        "perf_window":         63,
        # 가중치 경계
        "min_strategy_weight": 0.02,
        "max_strategy_weight": 0.60,
        # 신호 충돌 해소 방식
        "conflict_method":     "confidence_weighted",
        # 포지션 한도 — 전체적으로 노출 축소
        "max_position":        0.80,   # 단일 종목 최대 포지션 배율 (기존 1.0)
        "max_net_exposure":    0.60,   # 전체 순 노출 한도 (기존 0.80)
        "max_gross_exposure":  1.50,   # 전체 총 노출 한도 (기존 2.00)
        # 변동성 타겟 — 보수적 조정
        "vol_target":          0.10,
        # 신호 스무딩 강화
        "smooth_span":         5,
        # 가중치 스무딩 (급격한 가중치 변화 방지)
        "weight_smooth_span":  5,
        # 체제 감지 설정
        "vol_window":          21,
        "trend_window":        200,
        "vol_threshold":       0.20,
        # 성과 업데이트 주기
        "update_interval":     1,
    }

    def __init__(
        self,
        name:     str                      = "strategy_combiner",
        universe: Optional[List[str]]      = None,
        params:   Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        merged = {**self.DEFAULT_PARAMS, **(params or {})}
        super().__init__(name=name, universe=universe or [], params=merged, **kwargs)

        # 등록된 전략 목록
        self._strategies:   Dict[str, BaseStrategy] = {}

        # 가중치 최적화기
        self.optimiser = WeightOptimiser(
            method=self.params["weight_method"],
            min_weight=self.params["min_strategy_weight"],
            max_weight=self.params["max_strategy_weight"],
        )

        # 충돌 해소기
        self.resolver = SignalConflictResolver()

        # 전략별 성과 추적
        self._performances: Dict[str, StrategyPerformance] = {}

        # 신호 이력 (상관관계 계산용)
        self._signal_history: Dict[str, List[float]] = {}   # {strategy: [signals]}

        # 가중치 이력
        self._weight_history:   List[Dict[str, float]] = []
        self._current_weights:  Dict[str, float]       = {}
        self._smoothed_weights: Dict[str, float]       = {}

        # 체제 이력
        self._regime_history: List[MarketRegime] = []
        self._current_regime: MarketRegime        = MarketRegime.UNKNOWN

        self._step = 0

    # ══════════════════════════════════════════
    # 전략 등록 / 해제
    # ══════════════════════════════════════════

    def register(
        self,
        strategy:    BaseStrategy,
        alias:       Optional[str] = None,
    ) -> "StrategyCombiner":
        """전략 등록"""
        name = alias or strategy.name
        self._strategies[name]   = strategy
        self._performances[name] = StrategyPerformance(name=name)
        self._signal_history[name] = []
        self.logger.info("[%s] 전략 등록: %s (type=%s)", self.name, name, strategy.STRATEGY_TYPE.value)
        return self

    def unregister(self, name: str) -> "StrategyCombiner":
        """전략 해제"""
        for d in [self._strategies, self._performances, self._signal_history]:
            d.pop(name, None)
        self.logger.info("[%s] 전략 해제: %s", self.name, name)
        return self

    @property
    def strategy_names(self) -> List[str]:
        return list(self._strategies.keys())

    # ══════════════════════════════════════════
    # 체제 감지
    # ══════════════════════════════════════════

    def _detect_regime(
        self,
        features: pd.DataFrame,
    ) -> MarketRegime:
        """현재 시장 체제 감지 (데이터 부족 시 UNKNOWN 대신 단기 신호 기반 폴백)"""
        price_col = "adj_close" if "adj_close" in features.columns else "close"

        if isinstance(features.index, pd.MultiIndex):
            idx_names    = features.index.names
            ticker_level = 0 if idx_names[0] != "date" else 1
            first_ticker = features.index.get_level_values(ticker_level)[0]
            sub          = features.xs(first_ticker, level=ticker_level)
            if price_col in sub.columns:
                returns = sub[price_col].pct_change().dropna()
            else:
                return self._current_regime  # 이전 체제 유지 (UNKNOWN 방지)
        elif price_col in features.columns:
            returns = features[price_col].pct_change().dropna()
        else:
            return self._current_regime  # 이전 체제 유지

        # 최소 21 bar만 있어도 단기 체제 감지 가능하도록 완화 (기존 trend_window=200 요구)
        if len(returns) < 21:
            return self._current_regime

        vol_window    = self.params["vol_window"]
        trend_window  = self.params["trend_window"]
        vol_threshold = self.params["vol_threshold"]

        # 데이터가 trend_window보다 짧으면 사용 가능한 최대 윈도우로 조정
        effective_trend = min(trend_window, len(returns) - 1)
        effective_252   = min(252, len(returns) - 1)

        rv21 = float(returns.rolling(min(vol_window, len(returns))).std().iloc[-1] * np.sqrt(252))
        if np.isnan(rv21):
            rv21 = float(returns.std() * np.sqrt(252))

        cum_ret = (1 + returns).cumprod()
        ma_long = cum_ret.rolling(effective_trend).mean().iloc[-1]
        current = cum_ret.iloc[-1]
        peak    = cum_ret.rolling(effective_252).max().iloc[-1]
        dd      = float((current - peak) / peak) if peak > 0 else 0.0
        mom_short = float(returns.tail(min(63, len(returns))).sum())   # 3M 모멘텀
        mom_long  = float(returns.tail(effective_252).sum()) if len(returns) >= 63 else mom_short

        if np.isnan(ma_long) or np.isnan(current):
            # 이전 체제 유지 또는 기본 RISK_ON
            return self._current_regime if self._current_regime != MarketRegime.UNKNOWN else MarketRegime.RISK_ON

        # 체제 분류
        if dd < -0.15 and rv21 > 0.30:
            regime = MarketRegime.RISK_OFF
        elif rv21 > vol_threshold * 1.5:
            regime = MarketRegime.HIGH_VOL
        elif current < ma_long * 0.97 and mom_short < -0.05:
            regime = MarketRegime.BEAR_TREND
        elif current > ma_long * 1.03 and mom_short > 0.05:
            regime = MarketRegime.BULL_TREND
        elif rv21 < vol_threshold * 0.6:
            regime = MarketRegime.LOW_VOL
        elif current > ma_long and rv21 < vol_threshold:
            regime = MarketRegime.RISK_ON
        else:
            # 마지막 폴백: 모멘텀 방향으로 BULL/BEAR 결정 (UNKNOWN 최소화)
            regime = MarketRegime.BULL_TREND if mom_short >= 0 else MarketRegime.BEAR_TREND

        self._current_regime = regime
        self._regime_history.append(regime)
        return regime

    # ══════════════════════════════════════════
    # 동적 가중치 계산
    # ══════════════════════════════════════════

    def _compute_regime_weights(
        self,
        regime: MarketRegime,
    ) -> Dict[str, float]:
        """체제별 전략 타입 선호도 → 개별 전략 가중치"""
        preferences = REGIME_STRATEGY_PREFERENCES.get(
            regime, REGIME_STRATEGY_PREFERENCES[MarketRegime.UNKNOWN]
        )
        raw: Dict[str, float] = {}
        for strat_name, strategy in self._strategies.items():
            type_pref = preferences.get(strategy.STRATEGY_TYPE, 1.0 / len(StrategyType))
            raw[strat_name] = type_pref

        # 같은 타입이 여러 개이면 균등 분할
        type_counts: Dict[StrategyType, int] = {}
        for s in self._strategies.values():
            type_counts[s.STRATEGY_TYPE] = type_counts.get(s.STRATEGY_TYPE, 0) + 1

        normalised: Dict[str, float] = {}
        for strat_name, strategy in self._strategies.items():
            count = type_counts.get(strategy.STRATEGY_TYPE, 1)
            normalised[strat_name] = raw[strat_name] / count

        total = sum(normalised.values())
        return {k: v / total for k, v in normalised.items()} if total > 0 else {k: 1.0 / len(normalised) for k in normalised}

    def _compute_performance_weights(self) -> Dict[str, float]:
        """개별 전략 Sharpe 기반 성과 가중치"""
        sharpes = {}
        for name, perf in self._performances.items():
            stats = perf.compute_stats(self.params["perf_window"])
            sharpes[name] = max(stats.get("sharpe", 0.0), 0.0)

        return self.optimiser._performance_weights(self.strategy_names, sharpes)

    def _compute_diversification_weights(self) -> Dict[str, float]:
        """신호 상관관계 기반 분산화 최적 가중치"""
        signal_df = self._build_signal_matrix()
        sharpes   = {
            n: max(p.compute_stats(self.params["perf_window"]).get("sharpe", 0.0), 0.0)
            for n, p in self._performances.items()
        }
        return self.optimiser.optimise(self.strategy_names, sharpes, signal_df)

    def _blend_weights(
        self,
        regime_w: Dict[str, float],
        perf_w:   Dict[str, float],
        divers_w: Dict[str, float],
    ) -> Dict[str, float]:
        """
        체제 + 성과 + 분산화 가중치 혼합

        w_final = r×w_regime + p×w_perf + (1-r-p)×w_divers
        """
        r = self.params["regime_blend"]
        p = self.params["performance_blend"]
        d = max(1.0 - r - p, 0.0)

        blended: Dict[str, float] = {}
        for name in self.strategy_names:
            wr = regime_w.get(name, 1.0 / len(self.strategy_names))
            wp = perf_w.get(name,   1.0 / len(self.strategy_names))
            wdv = divers_w.get(name, 1.0 / len(self.strategy_names))
            blended[name] = r * wr + p * wp + d * wdv

        total = sum(blended.values())
        return {k: v / total for k, v in blended.items()} if total > 0 else {k: 1.0 / len(blended) for k in blended}

    def _smooth_weights(
        self,
        new_weights: Dict[str, float],
    ) -> Dict[str, float]:
        """EWM 스무딩으로 급격한 가중치 변화 완화"""
        span = self.params["weight_smooth_span"]
        alpha = 2.0 / (span + 1)

        if not self._smoothed_weights:
            self._smoothed_weights = new_weights.copy()
            return new_weights.copy()

        smoothed = {}
        for name in self.strategy_names:
            prev = self._smoothed_weights.get(name, 1.0 / len(self.strategy_names))
            curr = new_weights.get(name, 1.0 / len(self.strategy_names))
            smoothed[name] = alpha * curr + (1 - alpha) * prev

        total = sum(smoothed.values())
        self._smoothed_weights = {k: v / total for k, v in smoothed.items()}
        return self._smoothed_weights.copy()

    # ══════════════════════════════════════════
    # 포지션 한도 적용
    # ══════════════════════════════════════════

    def _apply_position_limits(
        self,
        signals: Dict[str, Signal],
    ) -> Dict[str, Signal]:
        """
        포지션 한도 & 순/총 노출 한도 적용

        1. 단일 종목 한도 클리핑
        2. 총 노출 (gross) 한도
        3. 순 노출 (net) 한도
        """
        max_pos     = self.params["max_position"]
        max_net     = self.params["max_net_exposure"]
        max_gross   = self.params["max_gross_exposure"]

        # 1. 단일 포지션 클리핑
        clipped: Dict[str, Signal] = {}
        for ticker, sig in signals.items():
            new_val = float(np.clip(sig.signal, -max_pos, max_pos))
            if new_val != sig.signal:
                clipped[ticker] = Signal(
                    signal=new_val,
                    confidence=sig.confidence,
                    direction=self._signal_to_direction(new_val),
                    metadata={**sig.metadata, "clipped": True},
                )
            else:
                clipped[ticker] = sig

        # 2. 총 노출 한도
        gross = sum(abs(s.signal) for s in clipped.values())
        if gross > max_gross:
            scale = max_gross / gross
            clipped = {
                t: Signal(
                    signal=s.signal * scale,
                    confidence=s.confidence,
                    direction=self._signal_to_direction(s.signal * scale),
                    metadata={**s.metadata, "gross_scaled": round(scale, 4)},
                )
                for t, s in clipped.items()
            }

        # 3. 순 노출 한도
        net = sum(s.signal for s in clipped.values())
        if abs(net) > max_net:
            excess  = abs(net) - max_net
            sign    = np.sign(net)
            # 과도 방향 포지션에서 비례 축소
            same_dir = {t: s for t, s in clipped.items() if np.sign(s.signal) == sign}
            total_sd = sum(abs(s.signal) for s in same_dir.values())
            if total_sd > 0:
                reduction = excess / total_sd
                for ticker in same_dir:
                    old_s = clipped[ticker].signal
                    new_s = old_s - sign * abs(old_s) * reduction
                    clipped[ticker] = Signal(
                        signal=self._normalise_signal(new_s),
                        confidence=clipped[ticker].confidence,
                        direction=self._signal_to_direction(new_s),
                        metadata={**clipped[ticker].metadata, "net_scaled": round(1 - reduction, 4)},
                    )

        return clipped

    # ══════════════════════════════════════════
    # 성과 업데이트
    # ══════════════════════════════════════════

    def update_performance(
        self,
        strategy_signals:  Dict[str, Dict[str, float]],  # {strategy: {ticker: signal}}
        realised_returns:  Dict[str, float],              # {ticker: return}
        regime:            str = "unknown",
    ) -> None:
        """
        실현 수익률로 전략별 성과 업데이트

        Parameters
        ----------
        strategy_signals : 각 전략의 신호 딕셔너리
        realised_returns : 종목별 실현 수익률
        regime           : 당시 시장 체제
        """
        for strat_name, ticker_signals in strategy_signals.items():
            if strat_name not in self._performances:
                continue
            # 포트폴리오 수익률 추정 (신호 × 수익률 가중 평균)
            total_signal = sum(abs(v) for v in ticker_signals.values()) + 1e-8
            port_ret = sum(
                ticker_signals.get(t, 0.0) * realised_returns.get(t, 0.0)
                for t in realised_returns
            ) / total_signal

            avg_signal = float(np.mean(list(ticker_signals.values()))) if ticker_signals else 0.0
            self._performances[strat_name].update(avg_signal, port_ret, regime)
            self._signal_history[strat_name].append(avg_signal)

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
        단일 종목 앙상블 신호
        등록된 모든 전략의 신호를 결합
        """
        if not self._strategies:
            return self._flat_signal("no_strategies_registered")

        # 각 전략에서 신호 수집
        strategy_signals: Dict[str, Signal] = {}
        for strat_name, strategy in self._strategies.items():
            try:
                sig = strategy.generate_signal(features, ticker)
                strategy_signals[strat_name] = sig
            except Exception as e:
                self.logger.debug("[%s] 전략 신호 실패 (%s): %s", self.name, strat_name, e)
                strategy_signals[strat_name] = self._flat_signal(str(e))

        # 체제 감지
        regime = self._detect_regime(features)

        # 동적 가중치 계산
        weights = self._get_current_weights(features, regime)

        # 신호 충돌 해소
        final_sig, final_conf, direction = self.resolver.resolve(
            strategy_signals, weights, self.params["conflict_method"]
        )

        return Signal(
            signal=self._normalise_signal(final_sig),
            confidence=self._clip_confidence(final_conf),
            direction=direction,
            metadata={
                "regime":    regime.value,
                "weights":   {k: round(v, 4) for k, v in weights.items()},
                "n_strategies": len(strategy_signals),
                "strategy_signals": {
                    k: round(v.signal, 4) for k, v in strategy_signals.items()
                },
            },
        )

    def generate_portfolio_signals(
        self,
        features:  pd.DataFrame,
        universe:  Optional[List[str]] = None,
        **kwargs:  Any,
    ) -> PortfolioSignal:
        """
        포트폴리오 수준 앙상블 신호

        동작 흐름:
        1. 체제 감지
        2. 등록된 전략들 포트폴리오 신호 수집
        3. 동적 가중치 계산 (체제 + 성과 + 분산화)
        4. 종목별 신호 결합
        5. 포지션 한도 적용
        """
        tickers = universe or self.universe
        if not tickers:
            raise ValueError("universe가 비어있습니다.")
        if not self._strategies:
            return PortfolioSignal(
                signals={t: self._flat_signal("no_strategies_registered") for t in tickers},
                strategy_name=self.name,
            )

        self._step += 1

        # ── 1. 체제 감지 ─────────────────────
        regime = self._detect_regime(features)
        self.logger.info("[%s] Step %d | 체제: %s", self.name, self._step, regime.value)

        # ── 2. 각 전략 포트폴리오 신호 수집 ──
        all_port_signals: Dict[str, PortfolioSignal] = {}
        for strat_name, strategy in self._strategies.items():
            try:
                port_sig = strategy.generate_portfolio_signals(features, universe=tickers)
                all_port_signals[strat_name] = port_sig
            except Exception as e:
                self.logger.error("[%s] 전략 포트폴리오 신호 실패 (%s): %s", self.name, strat_name, e)
                all_port_signals[strat_name] = PortfolioSignal(
                    signals={t: self._flat_signal(str(e)) for t in tickers},
                    strategy_name=strat_name,
                )

        # ── 3. 동적 가중치 계산 ──────────────
        weights = self._get_current_weights(features, regime)
        self._weight_history.append(weights.copy())

        # ── 4. 종목별 신호 결합 ──────────────
        combined_signals: Dict[str, Signal] = {}

        for ticker in tickers:
            ticker_strategy_signals: Dict[str, Signal] = {}
            for strat_name, port_sig in all_port_signals.items():
                if ticker in port_sig.signals:
                    ticker_strategy_signals[strat_name] = port_sig.signals[ticker]
                else:
                    ticker_strategy_signals[strat_name] = self._flat_signal("ticker_not_in_strategy")

            final_sig, final_conf, direction = self.resolver.resolve(
                ticker_strategy_signals, weights, self.params["conflict_method"]
            )

            # 변동성 스케일링
            rv_val = self._get_ticker_vol(features, ticker)
            sized  = self.volatility_scaled_size(final_sig, max(rv_val, 0.005), self.params["vol_target"])

            combined_signals[ticker] = Signal(
                signal=self._normalise_signal(sized),
                confidence=self._clip_confidence(final_conf),
                direction=self._signal_to_direction(sized),
                metadata={
                    "regime":   regime.value,
                    "weights":  {k: round(v, 4) for k, v in weights.items()},
                    "strategy_signals": {
                        k: round(v.signal, 4) for k, v in ticker_strategy_signals.items()
                    },
                    "realised_vol": round(rv_val, 4),
                },
            )

        # ── 5. 포지션 한도 적용 ──────────────
        combined_signals = self._apply_position_limits(combined_signals)

        # ── 포트폴리오 통계 ──────────────────
        n_long    = sum(1 for s in combined_signals.values() if s.direction == Direction.LONG)
        n_short   = sum(1 for s in combined_signals.values() if s.direction == Direction.SHORT)
        net_exp   = sum(s.signal for s in combined_signals.values())
        gross_exp = sum(abs(s.signal) for s in combined_signals.values())
        avg_conf  = float(np.mean([s.confidence for s in combined_signals.values()]))

        # 가중치 기여 (체제별 전략 선호도 설명용)
        regime_weights = self._compute_regime_weights(regime)

        return PortfolioSignal(
            signals=combined_signals,
            regime=regime,
            strategy_name=self.name,
            metadata={
                "regime":             regime.value,
                "n_long":             n_long,
                "n_short":            n_short,
                "n_flat":             len(tickers) - n_long - n_short,
                "net_exposure":       round(net_exp, 4),
                "gross_exposure":     round(gross_exp, 4),
                "avg_confidence":     round(avg_conf, 4),
                "strategy_weights":   {k: round(v, 4) for k, v in weights.items()},
                "regime_preferences": {k: round(v, 4) for k, v in regime_weights.items()},
                "n_strategies":       len(self._strategies),
                "step":               self._step,
            },
        )

    # ══════════════════════════════════════════
    # 분석 유틸리티
    # ══════════════════════════════════════════

    def get_performance_summary(self) -> pd.DataFrame:
        """전략별 성과 요약"""
        rows = []
        for name, perf in self._performances.items():
            stats = perf.compute_stats(self.params["perf_window"])
            rows.append({"strategy": name, **stats})
        return pd.DataFrame(rows) if rows else pd.DataFrame()

    def get_weight_history(self) -> pd.DataFrame:
        """가중치 변화 이력"""
        return pd.DataFrame(self._weight_history) if self._weight_history else pd.DataFrame()

    def get_regime_history(self) -> pd.Series:
        """체제 이력"""
        return pd.Series(
            [r.value for r in self._regime_history],
            name="regime",
        )

    def get_signal_correlation(self) -> pd.DataFrame:
        """전략 간 신호 상관계수"""
        signal_df = self._build_signal_matrix()
        return signal_df.corr() if not signal_df.empty else pd.DataFrame()

    def get_strategy_summary(self) -> pd.DataFrame:
        """등록된 전략 개요"""
        rows = []
        for name, strategy in self._strategies.items():
            w = self._smoothed_weights.get(name, 0.0)
            rows.append({
                "name":      name,
                "type":      strategy.STRATEGY_TYPE.value,
                "fitted":    strategy._is_fitted,
                "weight":    round(w, 4),
            })
        return pd.DataFrame(rows)

    def regime_weight_table(self) -> pd.DataFrame:
        """모든 체제 × 전략 가중치 테이블"""
        rows = []
        for regime in MarketRegime:
            w = self._compute_regime_weights(regime)
            row = {"regime": regime.value, **{k: round(v, 4) for k, v in w.items()}}
            rows.append(row)
        return pd.DataFrame(rows).set_index("regime")

    # ══════════════════════════════════════════
    # 내부 헬퍼
    # ══════════════════════════════════════════

    def _get_current_weights(
        self,
        features: pd.DataFrame,
        regime:   MarketRegime,
    ) -> Dict[str, float]:
        """현재 동적 가중치 계산 (캐싱 + 스무딩 포함)"""
        regime_w  = self._compute_regime_weights(regime)
        perf_w    = self._compute_performance_weights()
        divers_w  = self._compute_diversification_weights()
        blended   = self._blend_weights(regime_w, perf_w, divers_w)
        smoothed  = self._smooth_weights(blended)
        self._current_weights = smoothed
        return smoothed

    def _build_signal_matrix(self) -> pd.DataFrame:
        """전략별 신호 이력 → 행렬 (상관관계 계산용)"""
        min_len  = min((len(v) for v in self._signal_history.values()), default=0)
        if min_len < 5:
            return pd.DataFrame()
        data = {
            name: hist[-min_len:]
            for name, hist in self._signal_history.items()
            if hist
        }
        return pd.DataFrame(data)

    def _get_ticker_vol(
        self,
        features: pd.DataFrame,
        ticker:   str,
    ) -> float:
        """종목별 실현 변동성 추출"""
        price_col = "adj_close" if "adj_close" in features.columns else "close"
        try:
            if isinstance(features.index, pd.MultiIndex):
                idx_names    = features.index.names
                ticker_level = 0 if idx_names[0] != "date" else 1
                sub   = features.xs(ticker, level=ticker_level)
                rets  = sub[price_col].pct_change().dropna() if price_col in sub.columns else pd.Series()
            elif price_col in features.columns:
                rets = features[price_col].pct_change().dropna()
            else:
                return 0.15

            rv = self._realised_vol(rets, window=21)
            if not rv.empty and not np.isnan(rv.iloc[-1]):
                return float(rv.iloc[-1])
        except Exception:
            pass  # vol estimation failed; fall back to 0.15 default
        return 0.15


# ──────────────────────────────────────────────
# 동작 테스트
# ──────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    np.random.seed(42)

    # ── 더미 전략 생성 ──────────────────────
    # 실제 사용 시 아래를 실제 전략 클래스로 대체
    from strategies.base_strategy import BaseStrategy, Signal, PortfolioSignal, StrategyType

    class _DummyMomentum(BaseStrategy):
        STRATEGY_TYPE = StrategyType.MOMENTUM
        REQUIRED_COLUMNS = ["close"]
        def generate_signal(self, features, ticker, **kw):
            ret = features["close"].pct_change(21).iloc[-1]
            s   = float(np.clip(ret / 0.10, -1, 1))
            return Signal(signal=s, confidence=0.6, direction=self._signal_to_direction(s))
        def generate_portfolio_signals(self, features, universe=None, **kw):
            tickers = universe or self.universe
            return PortfolioSignal(
                signals={t: self.generate_signal(features, t) for t in tickers},
                strategy_name=self.name,
            )

    class _DummyMeanRev(BaseStrategy):
        STRATEGY_TYPE = StrategyType.MEAN_REVERSION
        REQUIRED_COLUMNS = ["close"]
        def generate_signal(self, features, ticker, **kw):
            z = (features["close"].iloc[-1] - features["close"].rolling(20).mean().iloc[-1]) \
                / (features["close"].rolling(20).std().iloc[-1] + 1e-8)
            s = float(np.clip(-z / 2, -1, 1))
            return Signal(signal=s, confidence=0.5, direction=self._signal_to_direction(s))
        def generate_portfolio_signals(self, features, universe=None, **kw):
            tickers = universe or self.universe
            return PortfolioSignal(
                signals={t: self.generate_signal(features, t) for t in tickers},
                strategy_name=self.name,
            )

    class _DummyFactor(BaseStrategy):
        STRATEGY_TYPE = StrategyType.FACTOR
        REQUIRED_COLUMNS = ["close"]
        def generate_signal(self, features, ticker, **kw):
            s = float(np.random.uniform(-0.5, 0.5))
            return Signal(signal=s, confidence=0.4, direction=self._signal_to_direction(s))
        def generate_portfolio_signals(self, features, universe=None, **kw):
            tickers = universe or self.universe
            return PortfolioSignal(
                signals={t: self.generate_signal(features, t) for t in tickers},
                strategy_name=self.name,
            )

    class _DummyML(BaseStrategy):
        STRATEGY_TYPE = StrategyType.ML_BASED
        REQUIRED_COLUMNS = ["close"]
        def generate_signal(self, features, ticker, **kw):
            s = float(np.random.uniform(-0.4, 0.7))
            return Signal(signal=s, confidence=0.65, direction=self._signal_to_direction(s))
        def generate_portfolio_signals(self, features, universe=None, **kw):
            tickers = universe or self.universe
            return PortfolioSignal(
                signals={t: self.generate_signal(features, t) for t in tickers},
                strategy_name=self.name,
            )

    # ── 데이터 준비 ──────────────────────────
    dates   = pd.date_range("2021-01-01", periods=500, freq="B")
    n       = len(dates)
    tickers = ["AAPL", "MSFT", "GOOG", "AMZN", "META"]

    all_frames = []
    for tk in tickers:
        price = np.cumprod(1 + np.random.randn(n) * 0.012 + 0.0003) * 100
        df    = pd.DataFrame({"close": price}, index=dates)
        df.index = pd.MultiIndex.from_product([[tk], dates], names=["ticker", "date"])
        all_frames.append(df)
    features = pd.concat(all_frames)

    # ── 결합기 구성 ──────────────────────────
    combiner = StrategyCombiner(
        name="main_combiner",
        universe=tickers,
        params={
            "weight_method":     "risk_parity",
            "regime_blend":      0.50,
            "performance_blend": 0.30,
            "conflict_method":   "confidence_weighted",
            "max_net_exposure":  0.80,
            "max_gross_exposure": 2.00,
        },
    )

    # 전략 등록
    combiner.register(_DummyMomentum("momentum_v1", universe=tickers))
    combiner.register(_DummyMeanRev("mean_reversion_v1", universe=tickers))
    combiner.register(_DummyFactor("factor_v1", universe=tickers))
    combiner.register(_DummyML("ml_v1", universe=tickers))

    # ── 포트폴리오 신호 생성 ─────────────────
    port = combiner.generate_portfolio_signals(features, universe=tickers)
    df_out = port.to_dataframe()

    print("\n" + "=" * 70)
    print("StrategyCombiner 테스트 결과")
    print("=" * 70)
    cols = ["signal", "confidence", "direction", "regime"]
    avail = [c for c in cols if c in df_out.columns]
    print(df_out[avail].to_string())

    print(f"\n[포트폴리오 메타데이터]")
    for k, v in port.metadata.items():
        if k not in ["strategy_signals", "regime_preferences"]:
            print(f"  {k}: {v}")

    print(f"\n[전략 요약]")
    print(combiner.get_strategy_summary().to_string(index=False))

    print(f"\n[체제 × 전략 가중치 테이블]")
    print(combiner.regime_weight_table().to_string())

    print(f"\n[전략 신호 상관관계]")
    corr = combiner.get_signal_correlation()
    if not corr.empty:
        print(corr.round(3).to_string())
