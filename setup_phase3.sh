#!/usr/bin/env bash
# =============================================================================
#  setup_phase3.sh
#  퀀트 AI Agent - Phase 3 전략 엔진 자동 설치 스크립트
#
#  사용법:
#      chmod +x setup_phase3.sh
#      ./setup_phase3.sh
#
#  실행하면 현재 디렉토리 아래에 strategies/ 폴더와 하위 파일이 생성됩니다.
#
#  생성 파일 목록 (17개):
#      strategies/__init__.py
#      strategies/base_strategy.py
#      strategies/momentum/{__init__, dual_momentum,
#          cross_sectional_momentum, time_series_momentum}.py
#      strategies/mean_reversion/{__init__, pairs_trading,
#          statistical_arbitrage}.py
#      strategies/factor/{__init__, multi_factor, factor_timing}.py
#      strategies/ml_based/{__init__, lgbm_predictor, ensemble_model}.py
#      strategies/ensemble/{__init__, strategy_combiner}.py
#
#  의존 패키지:
#      pip install numpy pandas scipy scikit-learn lightgbm xgboost shap \
#                  statsmodels
# =============================================================================
set -euo pipefail

GREEN='\033[0;32m'
BLUE='\033[0;34m'
NC='\033[0m'

log()  { echo -e "${BLUE}[setup]${NC} $*"; }
ok()   { echo -e "${GREEN}[done] ${NC} $*"; }

log "Phase 3 전략 엔진 설치 시작..."
log "기준 디렉토리: $(pwd)"

# 디렉토리 생성
mkdir -p strategies/momentum
mkdir -p strategies/mean_reversion
mkdir -p strategies/factor
mkdir -p strategies/ml_based
mkdir -p strategies/ensemble
log "디렉토리 구조 생성 완료"

# ─────────────────────────────────────────────────────────────────────
log "생성 중: strategies/__init__.py"
cat > 'strategies/__init__.py' << 'PYEOF'
"""
strategies/__init__.py

퀀트 AI Agent - 전략 엔진 (Phase 3)
=====================================

모듈 구조:
    base_strategy       : 추상 기반 클래스 & 공통 데이터 구조
    momentum/           : 모멘텀 전략
    mean_reversion/     : 평균회귀 전략
    factor/             : 팩터 전략
    ml_based/           : ML 기반 전략
    ensemble/           : 전략 앙상블

빠른 시작:
    from strategies import StrategyCombiner, DualMomentumStrategy

    combiner = StrategyCombiner(universe=["AAPL", "MSFT", ...])
    combiner.register(DualMomentumStrategy(universe=[...]))
    signals = combiner.generate_portfolio_signals(features)
"""

# ── 기반 클래스 & 데이터 구조 ──────────────
from strategies.base_strategy import (
    BaseStrategy,
    Signal,
    PortfolioSignal,
    Direction,
    MarketRegime,
    StrategyType,
    SignalSmoothingMixin,
    PositionSizingMixin,
)

# ── 모멘텀 전략 ────────────────────────────
from strategies.momentum.dual_momentum import DualMomentumStrategy
from strategies.momentum.cross_sectional_momentum import CrossSectionalMomentumStrategy
from strategies.momentum.time_series_momentum import (
    TimeSeriesMomentumStrategy,
    MomentumCrashDefense,
)

# ── 평균회귀 전략 ──────────────────────────
from strategies.mean_reversion.pairs_trading import (
    PairsTradingStrategy,
    CointegrationAnalyzer,
    PairInfo,
)
from strategies.mean_reversion.statistical_arbitrage import (
    StatisticalArbitrageStrategy,
    KalmanFilterHedge,
    OUEstimator,
    OUParams,
    PCAResidualExtractor,
)

# ── 팩터 전략 ──────────────────────────────
from strategies.factor.multi_factor import (
    MultiFactorStrategy,
    FactorCalculator,
    FactorCombiner,
    FactorScores,
    FactorName,
)
from strategies.factor.factor_timing import (
    FactorTimingStrategy,
    RegimeDetector,
    RegimeState,
    FactorMomentumTracker,
)

# ── ML 기반 전략 ───────────────────────────
from strategies.ml_based.lgbm_predictor import (
    LGBMPredictorStrategy,
    MLFeatureBuilder,
    PurgedKFold,
)
from strategies.ml_based.ensemble_model import (
    EnsembleModelStrategy,
    StackingMetaLearner,
    DynamicModelWeighter,
    UncertaintyQuantifier,
)

# ── 앙상블 결합기 ──────────────────────────
from strategies.ensemble.strategy_combiner import (
    StrategyCombiner,
    WeightOptimiser,
    SignalConflictResolver,
    StrategyPerformance,
    REGIME_STRATEGY_PREFERENCES,
)

__all__ = [
    # base
    "BaseStrategy", "Signal", "PortfolioSignal",
    "Direction", "MarketRegime", "StrategyType",
    "SignalSmoothingMixin", "PositionSizingMixin",
    # momentum
    "DualMomentumStrategy",
    "CrossSectionalMomentumStrategy",
    "TimeSeriesMomentumStrategy", "MomentumCrashDefense",
    # mean_reversion
    "PairsTradingStrategy", "CointegrationAnalyzer", "PairInfo",
    "StatisticalArbitrageStrategy", "KalmanFilterHedge",
    "OUEstimator", "OUParams", "PCAResidualExtractor",
    # factor
    "MultiFactorStrategy", "FactorCalculator", "FactorCombiner",
    "FactorScores", "FactorName",
    "FactorTimingStrategy", "RegimeDetector", "RegimeState",
    "FactorMomentumTracker",
    # ml_based
    "LGBMPredictorStrategy", "MLFeatureBuilder", "PurgedKFold",
    "EnsembleModelStrategy", "StackingMetaLearner",
    "DynamicModelWeighter", "UncertaintyQuantifier",
    # ensemble
    "StrategyCombiner", "WeightOptimiser",
    "SignalConflictResolver", "StrategyPerformance",
    "REGIME_STRATEGY_PREFERENCES",
]
PYEOF
ok "strategies/__init__.py"

# ─────────────────────────────────────────────────────────────────────
log "생성 중: strategies/base_strategy.py"
cat > 'strategies/base_strategy.py' << 'PYEOF'
"""
strategies/base_strategy.py

추상 기반 클래스 - 모든 전략의 표준 인터페이스 정의
Feature Engineering 모듈의 출력 DataFrame을 입력으로 받아 신호를 생성
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# 열거형 / 상수
# ──────────────────────────────────────────────

class Direction(str, Enum):
    LONG   = "long"
    SHORT  = "short"
    FLAT   = "flat"


class MarketRegime(str, Enum):
    """시장 체제 – strategy_combiner 및 factor_timing에서 공유"""
    BULL_TREND   = "bull_trend"
    BEAR_TREND   = "bear_trend"
    HIGH_VOL     = "high_vol"
    LOW_VOL      = "low_vol"
    RISK_OFF     = "risk_off"
    RISK_ON      = "risk_on"
    UNKNOWN      = "unknown"


class StrategyType(str, Enum):
    MOMENTUM       = "momentum"
    MEAN_REVERSION = "mean_reversion"
    FACTOR         = "factor"
    ML_BASED       = "ml_based"
    ENSEMBLE       = "ensemble"


# ──────────────────────────────────────────────
# 핵심 데이터 구조
# ──────────────────────────────────────────────

@dataclass
class Signal:
    """
    단일 자산에 대한 전략 신호

    Attributes
    ----------
    signal     : float [-1, 1]  음수=매도, 0=중립, 양수=매수
    confidence : float [0, 1]   신호 신뢰도 (0 = 무신뢰, 1 = 최고 신뢰)
    direction  : Direction      LONG / SHORT / FLAT
    timestamp  : datetime       신호 생성 시각
    metadata   : dict           전략별 추가 정보 (이유, 중간값 등)
    """
    signal:     float
    confidence: float
    direction:  Direction
    timestamp:  datetime          = field(default_factory=datetime.utcnow)
    metadata:   Dict[str, Any]    = field(default_factory=dict)

    # ── 후처리 검증 ──
    def __post_init__(self) -> None:
        self.signal     = float(np.clip(self.signal,     -1.0, 1.0))
        self.confidence = float(np.clip(self.confidence,  0.0, 1.0))

        # direction이 문자열로 전달된 경우 자동 변환
        if isinstance(self.direction, str):
            self.direction = Direction(self.direction.lower())

    # ── 편의 프로퍼티 ──
    @property
    def is_actionable(self) -> bool:
        """confidence 임계값 이상이고 FLAT이 아닌 경우 True"""
        return self.direction != Direction.FLAT and self.confidence > 0.0

    @property
    def signed_confidence(self) -> float:
        """방향을 반영한 부호 있는 신뢰도 (= signal × confidence)"""
        return self.signal * self.confidence

    def to_dict(self) -> Dict[str, Any]:
        return {
            "signal":           self.signal,
            "confidence":       self.confidence,
            "direction":        self.direction.value,
            "timestamp":        self.timestamp.isoformat(),
            **self.metadata,
        }

    def __repr__(self) -> str:
        return (
            f"Signal(signal={self.signal:+.3f}, "
            f"confidence={self.confidence:.3f}, "
            f"direction={self.direction.value})"
        )


@dataclass
class PortfolioSignal:
    """
    여러 자산에 대한 포트폴리오 수준 신호 (strategy_combiner 출력)
    """
    signals:        Dict[str, Signal]          # ticker → Signal
    regime:         MarketRegime               = MarketRegime.UNKNOWN
    strategy_name:  str                        = ""
    timestamp:      datetime                   = field(default_factory=datetime.utcnow)
    metadata:       Dict[str, Any]             = field(default_factory=dict)

    def to_dataframe(self) -> pd.DataFrame:
        rows = []
        for ticker, sig in self.signals.items():
            row = {"ticker": ticker, **sig.to_dict()}
            rows.append(row)
        return pd.DataFrame(rows).set_index("ticker")


# ──────────────────────────────────────────────
# 추상 기반 클래스
# ──────────────────────────────────────────────

class BaseStrategy(ABC):
    """
    모든 전략의 추상 기반 클래스

    하위 클래스가 반드시 구현해야 할 메서드
    ─────────────────────────────────────────
    - generate_signal(features, ticker, **kwargs) → Signal
    - generate_portfolio_signals(features, universe, **kwargs) → PortfolioSignal

    선택적 오버라이드
    ─────────────────────────────────────────
    - fit(features, **kwargs)          : 모델 학습 (ML 전략 등)
    - update(new_features, **kwargs)   : 증분 업데이트
    - validate_features(features)      : 필요한 컬럼 검증
    """

    # 하위 클래스에서 설정
    STRATEGY_TYPE:    StrategyType = StrategyType.MOMENTUM
    REQUIRED_COLUMNS: List[str]    = []       # feature 필수 컬럼 목록
    MIN_HISTORY:      int          = 252      # 최소 필요 행(거래일) 수

    def __init__(
        self,
        name:              str,
        universe:          Optional[List[str]] = None,
        confidence_floor:  float               = 0.0,
        confidence_ceil:   float               = 1.0,
        signal_threshold:  float               = 0.0,
        params:            Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Parameters
        ----------
        name              : 전략 고유 이름
        universe          : 거래 대상 종목 리스트 (None이면 동적으로 결정)
        confidence_floor  : 신뢰도 하한 클리핑
        confidence_ceil   : 신뢰도 상한 클리핑
        signal_threshold  : 이 절댓값 미만 신호는 FLAT 처리
        params            : 전략별 하이퍼파라미터 딕셔너리
        """
        self.name             = name
        self.universe         = universe or []
        self.confidence_floor = confidence_floor
        self.confidence_ceil  = confidence_ceil
        self.signal_threshold = signal_threshold
        self.params           = params or {}
        self._is_fitted       = False

        self._setup_logger()
        self.logger.info("Strategy '%s' initialised (type=%s)", self.name, self.STRATEGY_TYPE.value)

    # ── 로거 설정 ──────────────────────────────
    def _setup_logger(self) -> None:
        self.logger = logging.getLogger(f"{__name__}.{self.name}")

    # ══════════════════════════════════════════
    # 추상 메서드 (반드시 구현)
    # ══════════════════════════════════════════

    @abstractmethod
    def generate_signal(
        self,
        features: pd.DataFrame,
        ticker:   str,
        **kwargs: Any,
    ) -> Signal:
        """
        단일 종목에 대한 신호 생성

        Parameters
        ----------
        features : feature_engineering 모듈 출력 DataFrame
                   index = DatetimeIndex, columns = feature 이름
        ticker   : 종목 코드
        **kwargs : 전략별 추가 인자

        Returns
        -------
        Signal
        """
        ...

    @abstractmethod
    def generate_portfolio_signals(
        self,
        features:  pd.DataFrame,
        universe:  Optional[List[str]] = None,
        **kwargs:  Any,
    ) -> PortfolioSignal:
        """
        포트폴리오 전체에 대한 신호 생성

        Parameters
        ----------
        features : feature_engineering 모듈 출력 DataFrame
                   MultiIndex (ticker, date) 또는 단일 인덱스
        universe : 이번 호출에서 사용할 종목 리스트 (None이면 self.universe)
        **kwargs : 전략별 추가 인자

        Returns
        -------
        PortfolioSignal
        """
        ...

    # ══════════════════════════════════════════
    # 선택적 오버라이드
    # ══════════════════════════════════════════

    def fit(self, features: pd.DataFrame, **kwargs: Any) -> "BaseStrategy":
        """
        모델 학습 (ML 기반 전략에서 주로 사용)
        기본 구현은 _is_fitted 플래그만 설정
        """
        self._is_fitted = True
        self.logger.info("Strategy '%s' fitted.", self.name)
        return self

    def update(self, new_features: pd.DataFrame, **kwargs: Any) -> "BaseStrategy":
        """
        증분 업데이트 (온라인 학습 등)
        기본 구현은 재학습(fit) 위임
        """
        return self.fit(new_features, **kwargs)

    # ══════════════════════════════════════════
    # 공통 유틸리티 (하위 클래스에서 활용)
    # ══════════════════════════════════════════

    def validate_features(self, features: pd.DataFrame) -> bool:
        """
        REQUIRED_COLUMNS가 모두 있는지 검증
        누락된 컬럼이 있으면 ValueError 발생
        """
        if not self.REQUIRED_COLUMNS:
            return True

        missing = [c for c in self.REQUIRED_COLUMNS if c not in features.columns]
        if missing:
            raise ValueError(
                f"[{self.name}] 필수 컬럼 누락: {missing}\n"
                f"사용 가능한 컬럼: {list(features.columns)}"
            )
        return True

    def check_min_history(self, features: pd.DataFrame) -> bool:
        """최소 필요 행 수 충족 여부 확인"""
        if len(features) < self.MIN_HISTORY:
            self.logger.warning(
                "[%s] 데이터 부족: %d행 (최소 %d행 필요)",
                self.name, len(features), self.MIN_HISTORY,
            )
            return False
        return True

    # ── 신호 정규화 헬퍼 ──────────────────────

    def _normalise_signal(self, raw: float) -> float:
        """원시 신호를 [-1, 1]로 정규화"""
        return float(np.clip(raw, -1.0, 1.0))

    def _rank_normalise(self, series: pd.Series) -> pd.Series:
        """시계열 / 크로스섹션을 [-1, 1] 랭크 정규화"""
        ranked = series.rank(pct=True)       # [0, 1]
        return (ranked * 2 - 1).clip(-1, 1)  # [-1, 1]

    def _zscore_normalise(
        self,
        series:  pd.Series,
        window:  int = 252,
        clip_at: float = 3.0,
    ) -> pd.Series:
        """롤링 Z-score 정규화 후 clip_at으로 클리핑"""
        mu  = series.rolling(window, min_periods=window // 4).mean()
        std = series.rolling(window, min_periods=window // 4).std()
        z   = (series - mu) / std.replace(0, np.nan)
        return z.clip(-clip_at, clip_at) / clip_at  # [-1, 1]로 스케일

    # ── 방향 결정 헬퍼 ────────────────────────

    def _signal_to_direction(self, signal: float) -> Direction:
        """신호 값을 Direction 열거형으로 변환"""
        if abs(signal) <= self.signal_threshold:
            return Direction.FLAT
        return Direction.LONG if signal > 0 else Direction.SHORT

    # ── 신뢰도 클리핑 헬퍼 ───────────────────

    def _clip_confidence(self, confidence: float) -> float:
        return float(np.clip(confidence, self.confidence_floor, self.confidence_ceil))

    # ── FLAT 신호 팩토리 ─────────────────────

    def _flat_signal(self, reason: str = "") -> Signal:
        """데이터 부족 / 조건 미충족 시 반환할 FLAT 신호"""
        return Signal(
            signal=0.0,
            confidence=0.0,
            direction=Direction.FLAT,
            metadata={"reason": reason or "insufficient_data"},
        )

    # ── 변동성 추정 헬퍼 ─────────────────────

    @staticmethod
    def _realised_vol(
        returns: pd.Series,
        window:  int  = 21,
        annualise: bool = True,
    ) -> pd.Series:
        """
        롤링 실현 변동성 계산

        Parameters
        ----------
        returns   : 일별 수익률 Series
        window    : 롤링 윈도우 (거래일)
        annualise : True이면 √252 스케일

        Returns
        -------
        pd.Series
        """
        vol = returns.rolling(window, min_periods=window // 2).std()
        return vol * (252 ** 0.5) if annualise else vol

    # ── 공적분 / 상관관계 헬퍼 ───────────────

    @staticmethod
    def _rolling_corr(
        s1: pd.Series,
        s2: pd.Series,
        window: int = 63,
    ) -> pd.Series:
        return s1.rolling(window).corr(s2)

    # ── 시장 체제 감지 (기본 구현) ───────────

    @staticmethod
    def detect_regime(
        market_returns: pd.Series,
        vol_window:     int   = 21,
        trend_window:   int   = 200,
        vol_threshold:  float = 0.20,
    ) -> MarketRegime:
        """
        간단한 규칙 기반 시장 체제 감지

        하위 클래스나 strategy_combiner에서 오버라이드 가능
        """
        if market_returns.empty or len(market_returns) < trend_window:
            return MarketRegime.UNKNOWN

        current_price  = market_returns.iloc[-1]
        ma200          = market_returns.rolling(trend_window).mean().iloc[-1]
        realised_vol   = market_returns.rolling(vol_window).std().iloc[-1] * (252 ** 0.5)

        if realised_vol > vol_threshold:
            return MarketRegime.HIGH_VOL

        if current_price > ma200:
            return MarketRegime.BULL_TREND

        return MarketRegime.BEAR_TREND

    # ══════════════════════════════════════════
    # 매직 메서드
    # ══════════════════════════════════════════

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"name='{self.name}', "
            f"type={self.STRATEGY_TYPE.value}, "
            f"fitted={self._is_fitted})"
        )

    def __str__(self) -> str:
        return self.name


# ──────────────────────────────────────────────
# 믹스인: 공통 기능 선택적 상속
# ──────────────────────────────────────────────

class SignalSmoothingMixin:
    """신호 스무딩 기능 믹스인"""

    def smooth_signal(
        self,
        signal_series: pd.Series,
        method:        str = "ewm",
        span:          int = 5,
    ) -> pd.Series:
        """
        신호 시계열을 스무딩

        Parameters
        ----------
        signal_series : 날짜 인덱스 신호 시계열
        method        : 'ewm' | 'sma' | 'median'
        span          : 스무딩 윈도우
        """
        if method == "ewm":
            return signal_series.ewm(span=span, adjust=False).mean()
        elif method == "sma":
            return signal_series.rolling(span, min_periods=1).mean()
        elif method == "median":
            return signal_series.rolling(span, min_periods=1).median()
        else:
            raise ValueError(f"알 수 없는 스무딩 방법: {method}")


class PositionSizingMixin:
    """포지션 사이징 기능 믹스인"""

    def volatility_scaled_size(
        self,
        signal:         float,
        realised_vol:   float,
        target_vol:     float = 0.15,
        max_leverage:   float = 2.0,
    ) -> float:
        """
        변동성 타겟팅 기반 포지션 크기 계산

        size = signal × (target_vol / realised_vol), |size| ≤ max_leverage
        """
        if realised_vol <= 0:
            return 0.0
        raw_size = signal * (target_vol / realised_vol)
        return float(np.clip(raw_size, -max_leverage, max_leverage))

    def kelly_fraction(
        self,
        win_rate:       float,
        avg_win:        float,
        avg_loss:       float,
        fraction:       float = 0.25,   # 풀 켈리의 몇 분의 1
    ) -> float:
        """
        켈리 기준 포지션 크기 (fractional Kelly)

        f* = (p × b - q) / b
        """
        if avg_loss == 0:
            return 0.0
        b  = avg_win / abs(avg_loss)
        q  = 1 - win_rate
        f_star = (win_rate * b - q) / b
        return float(np.clip(f_star * fraction, 0.0, 1.0))


# ──────────────────────────────────────────────
# 간단한 동작 테스트 (직접 실행 시)
# ──────────────────────────────────────────────

if __name__ == "__main__":
    import textwrap

    logging.basicConfig(level=logging.DEBUG, format="%(levelname)s | %(name)s | %(message)s")

    # ── 최소 구현 예시 ──
    class _DummyStrategy(BaseStrategy):
        STRATEGY_TYPE    = StrategyType.MOMENTUM
        REQUIRED_COLUMNS = ["close", "returns"]
        MIN_HISTORY      = 5

        def generate_signal(self, features, ticker, **kwargs):
            self.validate_features(features)
            ret = features["returns"].iloc[-1]
            sig = float(np.clip(ret * 10, -1, 1))
            conf = abs(sig)
            return Signal(
                signal=sig,
                confidence=self._clip_confidence(conf),
                direction=self._signal_to_direction(sig),
                metadata={"last_return": ret},
            )

        def generate_portfolio_signals(self, features, universe=None, **kwargs):
            universe = universe or self.universe or ["TEST"]
            signals  = {}
            for tkr in universe:
                try:
                    signals[tkr] = self.generate_signal(features, tkr)
                except Exception as e:
                    self.logger.error("신호 생성 실패 [%s]: %s", tkr, e)
                    signals[tkr] = self._flat_signal(str(e))
            return PortfolioSignal(signals=signals, strategy_name=self.name)

    # 더미 데이터
    dates = pd.date_range("2024-01-01", periods=20, freq="B")
    df    = pd.DataFrame({
        "close":   np.cumprod(1 + np.random.randn(20) * 0.01) * 100,
        "returns": np.random.randn(20) * 0.01,
    }, index=dates)

    strat  = _DummyStrategy(name="dummy_test", signal_threshold=0.05)
    signal = strat.generate_signal(df, "AAPL")

    print("\n" + "=" * 50)
    print("BaseStrategy 동작 테스트")
    print("=" * 50)
    print(f"전략     : {strat}")
    print(f"신호     : {signal}")
    print(f"실행가능 : {signal.is_actionable}")
    print(f"딕셔너리 : {signal.to_dict()}")

    port = strat.generate_portfolio_signals(df, universe=["AAPL", "MSFT"])
    print("\n포트폴리오 신호:")
    print(port.to_dataframe())
PYEOF
ok "strategies/base_strategy.py"

# ─────────────────────────────────────────────────────────────────────
log "생성 중: strategies/momentum/__init__.py"
cat > 'strategies/momentum/__init__.py' << 'PYEOF'
"""
strategies/momentum/__init__.py
"""

from strategies.momentum.dual_momentum import DualMomentumStrategy
from strategies.momentum.cross_sectional_momentum import CrossSectionalMomentumStrategy
from strategies.momentum.time_series_momentum import (
    TimeSeriesMomentumStrategy,
    MomentumCrashDefense,
)

__all__ = [
    "DualMomentumStrategy",
    "CrossSectionalMomentumStrategy",
    "TimeSeriesMomentumStrategy",
    "MomentumCrashDefense",
]
PYEOF
ok "strategies/momentum/__init__.py"

# ─────────────────────────────────────────────────────────────────────
log "생성 중: strategies/momentum/dual_momentum.py"
cat > 'strategies/momentum/dual_momentum.py' << 'PYEOF'
"""
strategies/momentum/dual_momentum.py

Gary Antonacci 듀얼 모멘텀 전략
- Absolute Momentum (시계열 모멘텀): 자산의 과거 수익률 > 무위험수익률
- Relative Momentum (크로스섹셔널): 자산군 내 상대 수익률 비교
- 두 필터를 모두 통과해야 매수 신호 발생
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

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


class DualMomentumStrategy(BaseStrategy, SignalSmoothingMixin, PositionSizingMixin):
    """
    Gary Antonacci 듀얼 모멘텀 (Dual Momentum)

    원칙
    ----
    1. Relative Momentum : 유니버스 내에서 가장 높은 모멘텀 자산 선택
    2. Absolute Momentum : 선택된 자산의 모멘텀 > 무위험수익률(T-bill)이면 매수
                           그렇지 않으면 채권(안전자산)으로 이동

    입력 DataFrame 컬럼 (feature_engineering 출력 기준)
    -------------------------------------------------------
    필수: 'close' 또는 'adj_close'
    선택: 'risk_free_rate'  (없으면 params에서 상수 사용)
          'volume'          (유동성 필터)
    """

    STRATEGY_TYPE    = StrategyType.MOMENTUM
    REQUIRED_COLUMNS = ["close"]
    MIN_HISTORY      = 252   # 최소 1년 일별 데이터

    # 기본 하이퍼파라미터
    DEFAULT_PARAMS: Dict[str, Any] = {
        "lookback_months":    12,        # 모멘텀 측정 기간 (월)
        "skip_months":         1,        # 최근 1개월 제외 (단기 반전 회피)
        "rebalance_freq":    "M",        # 리밸런싱 주기 ('M'=월, 'W'=주, 'D'=일)
        "risk_free_rate":   0.04,        # 연간 무위험수익률 (fallback)
        "safe_asset":       "BND",       # 절대모멘텀 실패 시 이동할 안전자산
        "top_n":               1,        # 상대모멘텀 상위 N개 선택
        "vol_target":        0.10,       # 변동성 타겟 (포지션 사이징)
        "smooth_span":         3,        # 신호 스무딩 EWM span (0이면 비활성)
    }

    def __init__(
        self,
        name:     str                       = "dual_momentum",
        universe: Optional[List[str]]       = None,
        params:   Optional[Dict[str, Any]]  = None,
        **kwargs: Any,
    ) -> None:
        merged = {**self.DEFAULT_PARAMS, **(params or {})}
        super().__init__(name=name, universe=universe or [], params=merged, **kwargs)

        self.lookback_months  = self.params["lookback_months"]
        self.skip_months      = self.params["skip_months"]
        self.rebalance_freq   = self.params["rebalance_freq"]
        self.risk_free_rate   = self.params["risk_free_rate"]
        self.safe_asset       = self.params["safe_asset"]
        self.top_n            = self.params["top_n"]
        self.vol_target       = self.params["vol_target"]
        self.smooth_span      = self.params["smooth_span"]

        # 리밸런싱 날짜 캐시
        self._last_rebalance: Optional[pd.Timestamp] = None
        self._current_positions: Dict[str, float]    = {}

    # ══════════════════════════════════════════
    # 모멘텀 계산 핵심 로직
    # ══════════════════════════════════════════

    def _calc_momentum_score(
        self,
        price_series: pd.Series,
        as_of:        pd.Timestamp,
    ) -> float:
        """
        (lookback - skip) 개월 수익률로 모멘텀 스코어 계산

        Returns
        -------
        float : 모멘텀 수익률 (연환산)
        """
        # 기간 경계 계산
        end_offset   = pd.DateOffset(months=self.skip_months)
        start_offset = pd.DateOffset(months=self.lookback_months)

        end_date   = as_of - end_offset
        start_date = as_of - start_offset

        # 날짜 범위 내 가격 슬라이싱
        series_slice = price_series.loc[
            price_series.index <= end_date
        ]
        if series_slice.empty:
            return np.nan

        end_price   = series_slice.iloc[-1]
        start_slice = price_series.loc[
            (price_series.index >= start_date) &
            (price_series.index <= start_date + pd.DateOffset(days=10))
        ]
        if start_slice.empty:
            return np.nan

        start_price = start_slice.iloc[0]
        if start_price <= 0:
            return np.nan

        raw_return  = (end_price / start_price) - 1.0

        # 연환산
        months_held = (self.lookback_months - self.skip_months)
        ann_factor  = 12.0 / max(months_held, 1)
        return raw_return * ann_factor

    def _get_risk_free_rate(
        self,
        features: pd.DataFrame,
        as_of:    pd.Timestamp,
    ) -> float:
        """무위험수익률 취득 (feature에 있으면 사용, 없으면 상수)"""
        if "risk_free_rate" in features.columns:
            rf_slice = features.loc[features.index <= as_of, "risk_free_rate"]
            if not rf_slice.empty:
                return float(rf_slice.iloc[-1])
        return self.risk_free_rate

    # ── 절대 모멘텀 ──────────────────────────

    def absolute_momentum(
        self,
        price_series: pd.Series,
        risk_free:    float,
        as_of:        pd.Timestamp,
    ) -> bool:
        """
        절대 모멘텀 필터
        자산 모멘텀 > 무위험수익률 이면 True (매수 허용)
        """
        mom_score = self._calc_momentum_score(price_series, as_of)
        if np.isnan(mom_score):
            return False
        return mom_score > risk_free

    # ── 상대 모멘텀 ──────────────────────────

    def relative_momentum_rank(
        self,
        prices_dict: Dict[str, pd.Series],
        as_of:       pd.Timestamp,
    ) -> pd.Series:
        """
        유니버스 내 상대 모멘텀 랭킹

        Returns
        -------
        pd.Series : ticker → momentum_score, 내림차순 정렬
        """
        scores = {}
        for ticker, series in prices_dict.items():
            score = self._calc_momentum_score(series, as_of)
            scores[ticker] = score

        score_series = pd.Series(scores).dropna()
        return score_series.sort_values(ascending=False)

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
        단일 종목 듀얼 모멘텀 신호
        (포트폴리오 컨텍스트 없이 단독 사용 시)
        """
        self.validate_features(features)
        if not self.check_min_history(features):
            return self._flat_signal("insufficient_history")

        price_col = "adj_close" if "adj_close" in features.columns else "close"
        prices    = features[price_col].dropna()
        as_of     = prices.index[-1]
        rf        = self._get_risk_free_rate(features, as_of)

        mom_score   = self._calc_momentum_score(prices, as_of)
        abs_pass    = self.absolute_momentum(prices, rf, as_of)

        if np.isnan(mom_score):
            return self._flat_signal("momentum_score_nan")

        # 신호 산출
        if abs_pass:
            # 절대모멘텀 통과 → 모멘텀 크기를 신호로
            normalised = float(np.clip(mom_score / 0.30, -1.0, 1.0))  # 30% 기준 정규화
            direction  = Direction.LONG
            confidence = abs(normalised) * (1.0 if abs_pass else 0.3)
        else:
            # 절대모멘텀 실패 → 안전자산 이동 신호
            normalised = -0.5   # 약한 매도
            direction  = Direction.SHORT
            confidence = 0.4

        return Signal(
            signal=normalised,
            confidence=self._clip_confidence(confidence),
            direction=direction,
            metadata={
                "momentum_score":    round(mom_score, 4),
                "risk_free_rate":    round(rf, 4),
                "absolute_momentum": abs_pass,
                "lookback_months":   self.lookback_months,
            },
        )

    def generate_portfolio_signals(
        self,
        features:  pd.DataFrame,
        universe:  Optional[List[str]] = None,
        **kwargs:  Any,
    ) -> PortfolioSignal:
        """
        포트폴리오 수준 듀얼 모멘텀 신호

        Parameters
        ----------
        features : MultiIndex DataFrame (ticker, date) 또는
                   columns에 ticker별 가격이 있는 단일 DataFrame
        universe : 비교 유니버스 종목 리스트
        """
        tickers = universe or self.universe
        if not tickers:
            raise ValueError("universe가 비어있습니다.")

        # ── 데이터 준비 ──────────────────────
        prices_dict = self._extract_prices(features, tickers)
        if not prices_dict:
            return PortfolioSignal(
                signals={t: self._flat_signal("no_price_data") for t in tickers},
                strategy_name=self.name,
            )

        # 공통 as_of 날짜 결정
        as_of = max(s.index[-1] for s in prices_dict.values() if not s.empty)
        rf    = self._get_risk_free_rate(features, as_of)

        # ── 상대 모멘텀 랭킹 ─────────────────
        rel_rank = self.relative_momentum_rank(prices_dict, as_of)
        top_tickers = set(rel_rank.head(self.top_n).index.tolist())

        # ── 신호 생성 ────────────────────────
        signals: Dict[str, Signal] = {}
        regime  = self._infer_regime(prices_dict, as_of)

        for ticker in tickers:
            if ticker not in prices_dict:
                signals[ticker] = self._flat_signal("ticker_not_found")
                continue

            prices    = prices_dict[ticker]
            mom_score = self._calc_momentum_score(prices, as_of)
            abs_pass  = self.absolute_momentum(prices, rf, as_of)
            rel_pass  = ticker in top_tickers

            if np.isnan(mom_score):
                signals[ticker] = self._flat_signal("momentum_score_nan")
                continue

            # 듀얼 모멘텀 조건
            if rel_pass and abs_pass:
                # 상대 + 절대 모두 통과 → 강한 매수
                rel_score = rel_rank.get(ticker, 0.0)
                max_score = rel_rank.max() if not rel_rank.empty else 1.0
                normalised = float(np.clip(rel_score / max(abs(max_score), 0.01), 0.1, 1.0))
                signal_val = normalised
                confidence = 0.75 + 0.25 * abs(normalised)
                direction  = Direction.LONG

            elif rel_pass and not abs_pass:
                # 상대 통과, 절대 실패 → 안전자산으로
                signal_val = 0.0
                confidence = 0.5
                direction  = Direction.FLAT

            else:
                # 상대 모멘텀 탈락
                signal_val = 0.0
                confidence = 0.3
                direction  = Direction.FLAT

            # 변동성 스케일링
            returns      = prices.pct_change().dropna()
            realised_vol = float(self._realised_vol(returns, window=21).iloc[-1]) if len(returns) > 21 else 0.15
            sized        = self.volatility_scaled_size(signal_val, max(realised_vol, 0.01), self.vol_target)

            signals[ticker] = Signal(
                signal=self._normalise_signal(sized),
                confidence=self._clip_confidence(confidence),
                direction=direction,
                metadata={
                    "momentum_score":    round(mom_score, 4),
                    "risk_free_rate":    round(rf, 4),
                    "absolute_momentum": abs_pass,
                    "relative_rank":     int(rel_rank.rank(ascending=False).get(ticker, len(tickers))),
                    "top_n_selected":    rel_pass,
                    "realised_vol":      round(realised_vol, 4),
                },
            )

        return PortfolioSignal(
            signals=signals,
            regime=regime,
            strategy_name=self.name,
            metadata={
                "as_of":           as_of.isoformat(),
                "top_tickers":     list(top_tickers),
                "safe_asset":      self.safe_asset,
                "lookback_months": self.lookback_months,
            },
        )

    # ══════════════════════════════════════════
    # 내부 헬퍼
    # ══════════════════════════════════════════

    def _extract_prices(
        self,
        features: pd.DataFrame,
        tickers:  List[str],
    ) -> Dict[str, pd.Series]:
        """
        feature DataFrame에서 ticker별 가격 Series 추출

        지원 형식
        ---------
        1. MultiIndex (ticker, date) index + 'close' 컬럼
        2. 단일 DatetimeIndex + ticker 이름 컬럼
        3. 단일 DatetimeIndex + 'close' 컬럼 (단일 종목)
        """
        prices_dict: Dict[str, pd.Series] = {}
        price_col = "adj_close" if "adj_close" in features.columns else "close"

        # 형식 1: MultiIndex
        if isinstance(features.index, pd.MultiIndex):
            for ticker in tickers:
                try:
                    subset = features.xs(ticker, level=0) if features.index.names[0] != "date" \
                             else features.xs(ticker, level=1)
                    if price_col in subset.columns:
                        prices_dict[ticker] = subset[price_col].dropna()
                except KeyError:
                    pass
            return prices_dict

        # 형식 2: ticker 이름이 컬럼인 경우
        common = [t for t in tickers if t in features.columns]
        if common:
            for ticker in common:
                prices_dict[ticker] = features[ticker].dropna()
            return prices_dict

        # 형식 3: 단일 종목 (ticker 불문)
        if price_col in features.columns and len(tickers) == 1:
            prices_dict[tickers[0]] = features[price_col].dropna()

        return prices_dict

    def _infer_regime(
        self,
        prices_dict: Dict[str, pd.Series],
        as_of:       pd.Timestamp,
    ) -> MarketRegime:
        """가격 데이터에서 간단한 체제 감지"""
        # 첫 번째 자산으로 proxy 계산
        if not prices_dict:
            return MarketRegime.UNKNOWN
        proxy = next(iter(prices_dict.values()))
        returns = proxy.pct_change().dropna()
        return self.detect_regime(returns)


# ──────────────────────────────────────────────
# 단순 동작 테스트
# ──────────────────────────────────────────────
if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")

    np.random.seed(42)
    dates = pd.date_range("2022-01-01", periods=500, freq="B")

    # 더미 가격 (두 자산)
    price_a = pd.Series(np.cumprod(1 + np.random.randn(500) * 0.008 + 0.0003) * 100, index=dates)
    price_b = pd.Series(np.cumprod(1 + np.random.randn(500) * 0.010 - 0.0001) * 80,  index=dates)

    # MultiIndex DataFrame 생성
    df_a = pd.DataFrame({"close": price_a})
    df_b = pd.DataFrame({"close": price_b})
    df_a.index = pd.MultiIndex.from_product([["AAPL"], dates], names=["ticker", "date"])
    df_b.index = pd.MultiIndex.from_product([["MSFT"], dates], names=["ticker", "date"])
    features = pd.concat([df_a, df_b])

    strat = DualMomentumStrategy(
        name="dual_mom_test",
        universe=["AAPL", "MSFT"],
        params={"lookback_months": 6, "top_n": 1},
    )

    port_signal = strat.generate_portfolio_signals(features, universe=["AAPL", "MSFT"])
    print("\n" + "=" * 55)
    print("DualMomentumStrategy 테스트 결과")
    print("=" * 55)
    print(port_signal.to_dataframe()[["signal", "confidence", "direction"]])
    print(f"\nMetadata: {port_signal.metadata}")
PYEOF
ok "strategies/momentum/dual_momentum.py"

# ─────────────────────────────────────────────────────────────────────
log "생성 중: strategies/momentum/cross_sectional_momentum.py"
cat > 'strategies/momentum/cross_sectional_momentum.py' << 'PYEOF'
"""
strategies/momentum/cross_sectional_momentum.py

12-1개월 크로스섹셔널 모멘텀 전략
- Jegadeesh & Titman (1993) 원형
- 12개월 수익률에서 최근 1개월 제외 (단기 반전 회피)
- 상위 분위 매수 / 하위 분위 매도 (롱-숏)
- 섹터 중립화 옵션 포함
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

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


class CrossSectionalMomentumStrategy(BaseStrategy, SignalSmoothingMixin, PositionSizingMixin):
    """
    크로스섹셔널 모멘텀 (Cross-Sectional Momentum)

    알고리즘
    --------
    1. 매 리밸런싱일에 유니버스 전체의 12-1개월 수익률 계산
    2. 수익률을 Z-score 또는 순위 정규화 → 모멘텀 스코어
    3. 섹터 중립화 (선택): 섹터 내 상대 순위로 조정
    4. 상위 Q% → signal > 0 (LONG), 하위 Q% → signal < 0 (SHORT)
    5. 중간 구간 → FLAT (포지션 없음)
    6. 변동성 스케일링으로 포지션 사이징

    입력 DataFrame 컬럼
    --------------------
    필수  : 'close' 또는 'adj_close'
    선택  : 'sector'        (섹터 중립화)
             'market_cap'   (시가총액 가중)
             'volume'       (유동성 필터)
    """

    STRATEGY_TYPE    = StrategyType.MOMENTUM
    REQUIRED_COLUMNS = ["close"]
    MIN_HISTORY      = 280   # 12개월 + 여유분

    DEFAULT_PARAMS: Dict[str, Any] = {
        "formation_months":  12,     # 수익률 측정 기간 (월)
        "skip_months":        1,     # 최근 제외 기간 (월)
        "holding_months":     1,     # 보유 기간 (월)
        "long_quantile":     0.30,   # 상위 30% 매수
        "short_quantile":    0.30,   # 하위 30% 매도
        "sector_neutral":   False,   # 섹터 중립화 여부
        "score_method":    "zscore", # 'zscore' | 'rank'
        "vol_target":        0.12,   # 변동성 타겟
        "min_stocks":         5,     # 유효 신호를 위한 최소 종목 수
        "liquidity_filter":  True,   # 유동성 필터 (거래량)
        "smooth_span":        2,     # 신호 스무딩
        "winsorise_pct":     0.05,   # 수익률 윈저라이즈 백분위
    }

    def __init__(
        self,
        name:     str                      = "cross_sectional_momentum",
        universe: Optional[List[str]]      = None,
        params:   Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        merged = {**self.DEFAULT_PARAMS, **(params or {})}
        super().__init__(name=name, universe=universe or [], params=merged, **kwargs)

        self.formation_months = self.params["formation_months"]
        self.skip_months      = self.params["skip_months"]
        self.holding_months   = self.params["holding_months"]
        self.long_quantile    = self.params["long_quantile"]
        self.short_quantile   = self.params["short_quantile"]
        self.sector_neutral   = self.params["sector_neutral"]
        self.score_method     = self.params["score_method"]
        self.vol_target       = self.params["vol_target"]
        self.min_stocks       = self.params["min_stocks"]
        self.liquidity_filter = self.params["liquidity_filter"]
        self.smooth_span      = self.params["smooth_span"]
        self.winsorise_pct    = self.params["winsorise_pct"]

    # ══════════════════════════════════════════
    # 모멘텀 스코어 계산
    # ══════════════════════════════════════════

    def _formation_return(
        self,
        prices: pd.Series,
        as_of:  pd.Timestamp,
    ) -> float:
        """(formation - skip)개월 구간 수익률"""
        end_date   = as_of - pd.DateOffset(months=self.skip_months)
        start_date = as_of - pd.DateOffset(months=self.formation_months)

        end_slice   = prices.loc[prices.index <= end_date]
        start_slice = prices.loc[
            (prices.index >= start_date) &
            (prices.index <= start_date + pd.DateOffset(days=15))
        ]

        if end_slice.empty or start_slice.empty:
            return np.nan

        end_p   = end_slice.iloc[-1]
        start_p = start_slice.iloc[0]

        if start_p <= 0:
            return np.nan

        return (end_p / start_p) - 1.0

    def _compute_momentum_scores(
        self,
        prices_dict: Dict[str, pd.Series],
        as_of:       pd.Timestamp,
    ) -> pd.Series:
        """
        전체 유니버스 모멘텀 스코어 계산 (정규화 포함)

        Returns
        -------
        pd.Series : ticker → normalised score [-1, 1]
        """
        raw_returns: Dict[str, float] = {}
        for ticker, prices in prices_dict.items():
            ret = self._formation_return(prices, as_of)
            if not np.isnan(ret):
                raw_returns[ticker] = ret

        if len(raw_returns) < self.min_stocks:
            self.logger.warning(
                "[%s] 유효 종목 수 부족: %d (최소 %d)",
                self.name, len(raw_returns), self.min_stocks,
            )
            return pd.Series(dtype=float)

        ret_series = pd.Series(raw_returns)

        # 윈저라이즈
        if self.winsorise_pct > 0:
            lo = ret_series.quantile(self.winsorise_pct)
            hi = ret_series.quantile(1.0 - self.winsorise_pct)
            ret_series = ret_series.clip(lo, hi)

        # 정규화
        if self.score_method == "zscore":
            mu, sd = ret_series.mean(), ret_series.std()
            if sd == 0:
                return pd.Series(0.0, index=ret_series.index)
            scores = ((ret_series - mu) / sd).clip(-3, 3) / 3.0
        else:  # rank
            scores = (ret_series.rank(pct=True) * 2 - 1).clip(-1, 1)

        return scores

    # ── 섹터 중립화 ──────────────────────────

    def _sector_neutralise(
        self,
        scores:      pd.Series,
        sector_map:  Dict[str, str],
    ) -> pd.Series:
        """
        섹터 내 Z-score 차감으로 섹터 편향 제거

        Parameters
        ----------
        scores     : ticker → raw_score
        sector_map : ticker → sector 이름
        """
        neutralised = scores.copy()
        sectors     = pd.Series(sector_map)

        for sector_name, group in sectors.groupby(sectors):
            group_tickers = [t for t in group.index if t in scores.index]
            if len(group_tickers) < 2:
                continue
            group_scores = scores[group_tickers]
            mu, sd = group_scores.mean(), group_scores.std()
            if sd == 0:
                neutralised[group_tickers] = 0.0
            else:
                neutralised[group_tickers] = ((group_scores - mu) / sd).clip(-3, 3) / 3.0

        return neutralised

    # ── 신호 → 포지션 매핑 ───────────────────

    def _scores_to_signals(
        self,
        scores:      pd.Series,
        prices_dict: Dict[str, pd.Series],
        as_of:       pd.Timestamp,
    ) -> Dict[str, Signal]:
        """
        정규화된 스코어를 개별 Signal 객체로 변환

        상위 long_quantile → LONG, 하위 short_quantile → SHORT
        """
        signals: Dict[str, Signal] = {}
        if scores.empty:
            return signals

        long_threshold  =  scores.quantile(1.0 - self.long_quantile)
        short_threshold =  scores.quantile(self.short_quantile)

        for ticker, score in scores.items():
            prices      = prices_dict.get(ticker)
            realised_vol = 0.15   # 기본값

            if prices is not None and len(prices) > 22:
                returns      = prices.pct_change().dropna()
                rv           = self._realised_vol(returns, window=21)
                if not rv.empty and not np.isnan(rv.iloc[-1]):
                    realised_vol = float(rv.iloc[-1])

            # 방향 결정
            if score >= long_threshold:
                direction = Direction.LONG
                raw_sig   = score          # 양수
                conf      = 0.5 + 0.5 * abs(score)
            elif score <= short_threshold:
                direction = Direction.SHORT
                raw_sig   = score          # 음수
                conf      = 0.5 + 0.5 * abs(score)
            else:
                signals[ticker] = Signal(
                    signal=0.0,
                    confidence=0.2,
                    direction=Direction.FLAT,
                    metadata={"score": round(score, 4), "zone": "middle"},
                )
                continue

            # 변동성 스케일링
            sized = self.volatility_scaled_size(raw_sig, max(realised_vol, 0.005), self.vol_target)

            signals[ticker] = Signal(
                signal=self._normalise_signal(sized),
                confidence=self._clip_confidence(conf),
                direction=direction,
                metadata={
                    "momentum_score":   round(score, 4),
                    "realised_vol":     round(realised_vol, 4),
                    "long_threshold":   round(long_threshold, 4),
                    "short_threshold":  round(short_threshold, 4),
                    "sector_neutral":   self.sector_neutral,
                },
            )

        return signals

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
        단일 종목 크로스섹셔널 신호
        참고: 크로스섹셔널 전략은 유니버스 전체 컨텍스트가 필요하므로
              단독 호출 시에는 절대 모멘텀만으로 대체
        """
        self.validate_features(features)
        if not self.check_min_history(features):
            return self._flat_signal("insufficient_history")

        price_col = "adj_close" if "adj_close" in features.columns else "close"
        prices    = features[price_col].dropna()
        as_of     = prices.index[-1]

        ret = self._formation_return(prices, as_of)
        if np.isnan(ret):
            return self._flat_signal("formation_return_nan")

        # 단독 호출: 절대 모멘텀 기준
        normalised = float(np.clip(ret / 0.25, -1.0, 1.0))
        direction  = self._signal_to_direction(normalised)
        confidence = abs(normalised) * 0.6   # 크로스섹션 컨텍스트 없으므로 신뢰도 낮춤

        return Signal(
            signal=normalised,
            confidence=self._clip_confidence(confidence),
            direction=direction,
            metadata={
                "formation_return":  round(ret, 4),
                "formation_months":  self.formation_months,
                "skip_months":       self.skip_months,
                "note":              "standalone_absolute_momentum",
            },
        )

    def generate_portfolio_signals(
        self,
        features:  pd.DataFrame,
        universe:  Optional[List[str]] = None,
        **kwargs:  Any,
    ) -> PortfolioSignal:
        """
        크로스섹셔널 포트폴리오 신호 생성

        Parameters
        ----------
        features : MultiIndex (ticker, date) 또는 Wide-format DataFrame
        universe : 종목 리스트
        kwargs   : sector_map (Dict[str,str]) — 섹터 중립화에 사용
        """
        tickers = universe or self.universe
        if not tickers:
            raise ValueError("universe가 비어있습니다.")

        prices_dict = self._extract_prices(features, tickers)
        if len(prices_dict) < self.min_stocks:
            return PortfolioSignal(
                signals={t: self._flat_signal("insufficient_universe") for t in tickers},
                strategy_name=self.name,
            )

        # 공통 as_of
        as_of  = max(s.index[-1] for s in prices_dict.values() if not s.empty)
        regime = self._infer_regime(prices_dict)

        # ── 모멘텀 스코어 계산 ───────────────
        scores = self._compute_momentum_scores(prices_dict, as_of)
        if scores.empty:
            return PortfolioSignal(
                signals={t: self._flat_signal("score_computation_failed") for t in tickers},
                strategy_name=self.name,
                regime=regime,
            )

        # ── 섹터 중립화 (선택) ───────────────
        sector_map: Optional[Dict[str, str]] = kwargs.get("sector_map")
        if self.sector_neutral and sector_map:
            scores = self._sector_neutralise(scores, sector_map)

        # ── 포지션 사이징 → Signal ───────────
        signals = self._scores_to_signals(scores, prices_dict, as_of)

        # 유니버스 중 스코어 없는 종목 FLAT 처리
        for ticker in tickers:
            if ticker not in signals:
                signals[ticker] = self._flat_signal("no_score")

        # ── 포트폴리오 통계 ──────────────────
        long_tickers  = [t for t, s in signals.items() if s.direction == Direction.LONG]
        short_tickers = [t for t, s in signals.items() if s.direction == Direction.SHORT]
        net_exposure  = sum(s.signal for s in signals.values())

        return PortfolioSignal(
            signals=signals,
            regime=regime,
            strategy_name=self.name,
            metadata={
                "as_of":           as_of.isoformat(),
                "n_long":          len(long_tickers),
                "n_short":         len(short_tickers),
                "n_flat":          len(tickers) - len(long_tickers) - len(short_tickers),
                "net_exposure":    round(net_exposure, 4),
                "long_tickers":    long_tickers[:10],   # 최대 10개
                "short_tickers":   short_tickers[:10],
                "score_method":    self.score_method,
                "sector_neutral":  self.sector_neutral,
                "formation_months": self.formation_months,
            },
        )

    # ══════════════════════════════════════════
    # 백테스트 유틸리티
    # ══════════════════════════════════════════

    def compute_momentum_matrix(
        self,
        features:  pd.DataFrame,
        tickers:   List[str],
        rebal_dates: Optional[pd.DatetimeIndex] = None,
    ) -> pd.DataFrame:
        """
        시간축에 따른 모멘텀 스코어 행렬 반환 (백테스트용)

        Returns
        -------
        DataFrame : index=rebal_dates, columns=tickers, values=momentum_score
        """
        prices_dict = self._extract_prices(features, tickers)

        # 리밸런싱 날짜 결정
        if rebal_dates is None:
            common_idx   = next(iter(prices_dict.values())).index
            rebal_dates  = pd.date_range(
                start=common_idx[0] + pd.DateOffset(months=self.formation_months + 1),
                end=common_idx[-1],
                freq="MS",    # 월초
            )

        records = []
        for as_of in rebal_dates:
            scores = self._compute_momentum_scores(prices_dict, as_of)
            records.append(scores.rename(as_of))

        return pd.DataFrame(records)

    def information_coefficient(
        self,
        momentum_scores: pd.DataFrame,
        forward_returns: pd.DataFrame,
        horizon:         int = 21,
    ) -> pd.Series:
        """
        IC(Information Coefficient) 계산
        Spearman 순위 상관계수 기반

        Parameters
        ----------
        momentum_scores : 날짜×종목 스코어 행렬
        forward_returns : 날짜×종목 수익률 행렬
        horizon         : 예측 대상 일수

        Returns
        -------
        pd.Series : 날짜별 IC
        """
        ics = []
        dates = momentum_scores.index

        for dt in dates:
            if dt not in forward_returns.index:
                ics.append(np.nan)
                continue
            scores   = momentum_scores.loc[dt].dropna()
            fwd_rets = forward_returns.loc[dt, scores.index].dropna()
            common   = scores.index.intersection(fwd_rets.index)
            if len(common) < 5:
                ics.append(np.nan)
                continue
            ic, _ = stats.spearmanr(scores[common], fwd_rets[common])
            ics.append(ic)

        return pd.Series(ics, index=dates, name="IC")

    # ══════════════════════════════════════════
    # 내부 헬퍼
    # ══════════════════════════════════════════

    def _extract_prices(
        self,
        features: pd.DataFrame,
        tickers:  List[str],
    ) -> Dict[str, pd.Series]:
        """feature DataFrame에서 ticker별 가격 Series 추출"""
        prices_dict: Dict[str, pd.Series] = {}
        price_col = "adj_close" if "adj_close" in features.columns else "close"

        if isinstance(features.index, pd.MultiIndex):
            idx_names = features.index.names
            ticker_level = 0 if idx_names[0] != "date" else 1
            for ticker in tickers:
                try:
                    subset = features.xs(ticker, level=ticker_level)
                    if price_col in subset.columns:
                        prices_dict[ticker] = subset[price_col].dropna()
                except KeyError:
                    pass
            return prices_dict

        # Wide format
        for ticker in tickers:
            if ticker in features.columns:
                prices_dict[ticker] = features[ticker].dropna()

        # 단일 종목 fallback
        if not prices_dict and price_col in features.columns and len(tickers) == 1:
            prices_dict[tickers[0]] = features[price_col].dropna()

        return prices_dict

    def _infer_regime(
        self,
        prices_dict: Dict[str, pd.Series],
    ) -> MarketRegime:
        if not prices_dict:
            return MarketRegime.UNKNOWN
        proxy   = next(iter(prices_dict.values()))
        returns = proxy.pct_change().dropna()
        return self.detect_regime(returns)


# ──────────────────────────────────────────────
# 단순 동작 테스트
# ──────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    np.random.seed(0)

    dates   = pd.date_range("2021-01-01", periods=600, freq="B")
    tickers = ["AAPL", "MSFT", "GOOG", "AMZN", "META", "NVDA", "TSLA", "JPM"]

    # Wide-format 가격 DataFrame
    price_data = {}
    for tk in tickers:
        drift = np.random.uniform(-0.0002, 0.0005)
        price_data[tk] = np.cumprod(1 + np.random.randn(600) * 0.012 + drift) * 100

    features = pd.DataFrame(price_data, index=dates)
    # close 컬럼 추가 (단일 종목 테스트용)
    features["close"] = features["AAPL"]

    strat = CrossSectionalMomentumStrategy(
        name="cs_mom_test",
        universe=tickers,
        params={
            "formation_months": 6,
            "long_quantile":    0.25,
            "short_quantile":   0.25,
            "score_method":     "rank",
        },
    )

    port = strat.generate_portfolio_signals(features, universe=tickers)
    df   = port.to_dataframe()

    print("\n" + "=" * 60)
    print("CrossSectionalMomentumStrategy 테스트 결과")
    print("=" * 60)
    print(df[["signal", "confidence", "direction", "momentum_score"]].to_string())
    print(f"\nMetadata: {port.metadata}")
PYEOF
ok "strategies/momentum/cross_sectional_momentum.py"

# ─────────────────────────────────────────────────────────────────────
log "생성 중: strategies/momentum/time_series_momentum.py"
cat > 'strategies/momentum/time_series_momentum.py' << 'PYEOF'
"""
strategies/momentum/time_series_momentum.py

시계열 모멘텀 (Time-Series Momentum, TSMOM)
- Moskowitz, Ooi & Pedersen (2012) 원형
- 과거 수익률 부호(sign)와 변동성 스케일링 결합
- 모멘텀 크래시 방어: 시장 급락 시 노출도 자동 축소
"""

from __future__ import annotations

import logging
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


# ──────────────────────────────────────────────
# 모멘텀 크래시 방어 모듈 (독립 컴포넌트)
# ──────────────────────────────────────────────

class MomentumCrashDefense:
    """
    모멘텀 크래시 방어 메커니즘
    - 시장 급락 감지 시 모멘텀 신호 감쇠
    - 분산 증가 시 포지션 축소
    - Barroso & Santa-Clara (2015) 변동성 스케일링 차용
    """

    def __init__(
        self,
        vol_target:        float = 0.40,   # 연간 변동성 타겟
        drawdown_floor:    float = -0.20,  # 드로우다운 임계값 (이하면 감쇠)
        bear_market_ma:    int   = 200,    # 베어마켓 판단 MA 기간
        vol_lookback:      int   = 21,     # 변동성 측정 윈도우
        crash_scale:       float = 0.25,   # 크래시 감지 시 배율
    ) -> None:
        self.vol_target     = vol_target
        self.drawdown_floor = drawdown_floor
        self.bear_market_ma = bear_market_ma
        self.vol_lookback   = vol_lookback
        self.crash_scale    = crash_scale

    def compute_vol_scalar(
        self,
        returns:   pd.Series,
        as_of_idx: int = -1,
    ) -> float:
        """
        변동성 역수 스케일링 계수
        scalar = vol_target / realised_vol
        """
        window  = min(self.vol_lookback, len(returns) - 1)
        if window < 5:
            return 1.0

        rv = returns.iloc[max(0, as_of_idx - window): as_of_idx if as_of_idx != -1 else None]
        if rv.empty or rv.std() == 0:
            return 1.0

        ann_vol = rv.std() * (252 ** 0.5)
        return min(self.vol_target / ann_vol, 3.0)   # 최대 3배 레버리지

    def compute_drawdown(
        self,
        prices: pd.Series,
        window: int = 252,
    ) -> float:
        """최근 window 기간 내 최대 드로우다운"""
        recent = prices.iloc[-window:]
        peak   = recent.expanding().max()
        dd     = (recent - peak) / peak
        return float(dd.iloc[-1])

    def is_bear_market(
        self,
        prices: pd.Series,
    ) -> bool:
        """현재 가격이 200일 MA 아래이면 베어마켓"""
        if len(prices) < self.bear_market_ma:
            return False
        ma  = prices.rolling(self.bear_market_ma).mean().iloc[-1]
        cur = prices.iloc[-1]
        return cur < ma

    def crash_multiplier(
        self,
        returns:  pd.Series,
        prices:   pd.Series,
    ) -> Tuple[float, Dict[str, Any]]:
        """
        크래시 방어 배율 계산 [0, 1]
        - 정상: 1.0
        - 베어마켓 진입: 0.5
        - 드로우다운 초과: crash_scale
        - 변동성 급등: 변동성 역수

        Returns
        -------
        (multiplier, debug_info)
        """
        bear  = self.is_bear_market(prices)
        dd    = self.compute_drawdown(prices)
        vol_s = self.compute_vol_scalar(returns)

        # 드로우다운 심각 → 대폭 감쇠
        if dd < self.drawdown_floor:
            mult = self.crash_scale
            reason = f"drawdown_breach({dd:.1%})"
        elif bear:
            mult   = 0.5
            reason = "bear_market"
        else:
            mult   = min(vol_s, 1.5)   # 변동성 스케일링 (최대 150%)
            reason = f"vol_scaled({vol_s:.2f})"

        debug = {
            "is_bear_market":  bear,
            "drawdown":        round(dd, 4),
            "vol_scalar":      round(vol_s, 4),
            "crash_multiplier": round(mult, 4),
            "reason":          reason,
        }
        return float(np.clip(mult, 0.0, 3.0)), debug


# ──────────────────────────────────────────────
# 메인 전략 클래스
# ──────────────────────────────────────────────

class TimeSeriesMomentumStrategy(BaseStrategy, SignalSmoothingMixin, PositionSizingMixin):
    """
    시계열 모멘텀 (TSMOM) + 모멘텀 크래시 방어

    핵심 공식 (Moskowitz et al.)
    ----------------------------
        position_t = sign(r_{t-L:t}) × (vol_target / σ_t)

    확장
    ----
    - 멀티 룩백 앙상블 (1M, 3M, 6M, 12M)
    - 크래시 방어 배율 적용
    - 신호 스무딩 (EWM)

    입력 DataFrame 컬럼
    --------------------
    필수 : 'close' 또는 'adj_close'
    선택 : 'volume', 'market_cap'
    """

    STRATEGY_TYPE    = StrategyType.MOMENTUM
    REQUIRED_COLUMNS = ["close"]
    MIN_HISTORY      = 260

    DEFAULT_PARAMS: Dict[str, Any] = {
        # 룩백 기간 (월): 단일 값 또는 리스트
        "lookback_months":     [1, 3, 6, 12],
        # 각 룩백 가중치 (None이면 균등)
        "lookback_weights":    None,
        # 변동성 타겟 (연간)
        "vol_target":          0.40,
        # 변동성 측정 윈도우 (거래일)
        "vol_window":          21,
        # 모멘텀 크래시 방어 활성화
        "crash_defense":       True,
        # 크래시 방어 파라미터
        "crash_defense_params": {
            "vol_target":     0.40,
            "drawdown_floor": -0.20,
            "bear_market_ma": 200,
            "vol_lookback":   21,
            "crash_scale":    0.25,
        },
        # 신호 스무딩
        "smooth_span":         3,
        # 최대 단일 자산 포지션 배율
        "max_leverage":        2.0,
        # 신호 부호만 사용 여부 (True: ±1, False: 연속값)
        "sign_only":           False,
    }

    def __init__(
        self,
        name:     str                      = "tsmom",
        universe: Optional[List[str]]      = None,
        params:   Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        merged = {**self.DEFAULT_PARAMS, **(params or {})}
        super().__init__(name=name, universe=universe or [], params=merged, **kwargs)

        # 룩백 기간 정규화
        lb = self.params["lookback_months"]
        self.lookback_months: List[int] = lb if isinstance(lb, list) else [lb]

        # 가중치 정규화
        w = self.params["lookback_weights"]
        if w is None:
            n = len(self.lookback_months)
            self.lookback_weights = [1.0 / n] * n
        else:
            total = sum(w)
            self.lookback_weights = [x / total for x in w]

        self.vol_target   = self.params["vol_target"]
        self.vol_window   = self.params["vol_window"]
        self.smooth_span  = self.params["smooth_span"]
        self.max_leverage = self.params["max_leverage"]
        self.sign_only    = self.params["sign_only"]

        # 크래시 방어 모듈
        self.crash_defense_enabled = self.params["crash_defense"]
        self.crash_defense = MomentumCrashDefense(
            **self.params.get("crash_defense_params", {})
        )

    # ══════════════════════════════════════════
    # 핵심 신호 계산
    # ══════════════════════════════════════════

    def _lookback_return(
        self,
        prices:         pd.Series,
        months:         int,
        as_of:          pd.Timestamp,
        skip_days:      int = 0,
    ) -> float:
        """특정 룩백 기간 총 수익률"""
        end_idx   = prices.index.searchsorted(as_of) if as_of in prices.index \
                    else prices.index.searchsorted(as_of, side="right") - 1
        if end_idx < 0 or end_idx >= len(prices):
            return np.nan

        # skip_days 적용
        end_idx  = max(0, end_idx - skip_days)
        end_p    = prices.iloc[end_idx]

        # months 전 날짜
        start_dt  = prices.index[end_idx] - pd.DateOffset(months=months)
        start_idx = prices.index.searchsorted(start_dt)
        if start_idx >= end_idx:
            return np.nan

        start_p = prices.iloc[start_idx]
        if start_p <= 0:
            return np.nan

        return (end_p / start_p) - 1.0

    def _multi_lookback_signal(
        self,
        prices: pd.Series,
        as_of:  pd.Timestamp,
    ) -> Tuple[float, Dict[str, float]]:
        """
        멀티 룩백 앙상블 신호

        Returns
        -------
        (combined_signal [-1,1], {lookback_month: return})
        """
        lb_returns: Dict[str, float] = {}
        weighted_sum = 0.0
        weight_sum   = 0.0

        for lb, w in zip(self.lookback_months, self.lookback_weights):
            ret = self._lookback_return(prices, lb, as_of)
            if np.isnan(ret):
                continue
            lb_returns[f"r_{lb}m"] = round(ret, 4)

            if self.sign_only:
                contribution = np.sign(ret) * w
            else:
                # 연속값: 수익률을 30% 기준으로 정규화
                normalised   = float(np.clip(ret / 0.30, -1.0, 1.0))
                contribution = normalised * w

            weighted_sum += contribution
            weight_sum   += w

        if weight_sum == 0:
            return np.nan, lb_returns

        combined = weighted_sum / weight_sum
        return float(np.clip(combined, -1.0, 1.0)), lb_returns

    def _volatility_scale(
        self,
        returns: pd.Series,
    ) -> float:
        """변동성 스케일 팩터 계산"""
        if len(returns) < self.vol_window // 2:
            return 1.0
        rv = self._realised_vol(returns, window=self.vol_window)
        if rv.empty or rv.iloc[-1] == 0 or np.isnan(rv.iloc[-1]):
            return 1.0
        return min(self.vol_target / rv.iloc[-1], self.max_leverage)

    # ══════════════════════════════════════════
    # BaseStrategy 구현
    # ══════════════════════════════════════════

    def generate_signal(
        self,
        features: pd.DataFrame,
        ticker:   str,
        **kwargs: Any,
    ) -> Signal:
        """단일 종목 TSMOM 신호"""
        self.validate_features(features)
        if not self.check_min_history(features):
            return self._flat_signal("insufficient_history")

        price_col = "adj_close" if "adj_close" in features.columns else "close"
        prices    = features[price_col].dropna()
        returns   = prices.pct_change().dropna()
        as_of     = prices.index[-1]

        # ── 멀티 룩백 신호 ────────────────────
        raw_signal, lb_returns = self._multi_lookback_signal(prices, as_of)
        if np.isnan(raw_signal):
            return self._flat_signal("lookback_return_nan")

        # ── 변동성 스케일링 ───────────────────
        vol_scalar = self._volatility_scale(returns)
        scaled     = float(np.clip(raw_signal * vol_scalar, -self.max_leverage, self.max_leverage))

        # ── 크래시 방어 ───────────────────────
        crash_mult   = 1.0
        crash_debug  = {}
        if self.crash_defense_enabled and len(prices) > 50:
            crash_mult, crash_debug = self.crash_defense.crash_multiplier(returns, prices)
            scaled *= crash_mult

        final_signal = self._normalise_signal(scaled)
        direction    = self._signal_to_direction(final_signal)

        # ── 신뢰도 계산 ───────────────────────
        # 멀티 룩백 일관성 → 신뢰도 부스트
        sign_consistency = self._signal_consistency(lb_returns)
        confidence       = 0.4 + 0.4 * abs(raw_signal) + 0.2 * sign_consistency

        return Signal(
            signal=final_signal,
            confidence=self._clip_confidence(confidence),
            direction=direction,
            metadata={
                **lb_returns,
                "raw_signal":       round(raw_signal, 4),
                "vol_scalar":       round(vol_scalar, 4),
                "crash_mult":       round(crash_mult, 4),
                "sign_consistency": round(sign_consistency, 4),
                **crash_debug,
            },
        )

    def generate_portfolio_signals(
        self,
        features:  pd.DataFrame,
        universe:  Optional[List[str]] = None,
        **kwargs:  Any,
    ) -> PortfolioSignal:
        """포트폴리오 수준 TSMOM 신호"""
        tickers = universe or self.universe
        if not tickers:
            raise ValueError("universe가 비어있습니다.")

        prices_dict = self._extract_prices(features, tickers)
        signals: Dict[str, Signal] = {}
        regime  = MarketRegime.UNKNOWN

        for ticker in tickers:
            if ticker not in prices_dict:
                signals[ticker] = self._flat_signal("price_data_missing")
                continue

            prices  = prices_dict[ticker]
            # 단일 종목용 임시 DataFrame 구성
            ticker_df = prices.to_frame(name="close")

            try:
                sig = self.generate_signal(ticker_df, ticker)
            except Exception as e:
                self.logger.error("[%s] 신호 생성 실패: %s", ticker, e)
                sig = self._flat_signal(str(e))

            signals[ticker] = sig

        # 체제 감지 (첫 번째 자산 proxy)
        if prices_dict:
            proxy   = next(iter(prices_dict.values()))
            returns = proxy.pct_change().dropna()
            regime  = self.detect_regime(returns)

        # 포트폴리오 집계 통계
        all_signals  = [s.signal for s in signals.values()]
        avg_signal   = float(np.mean(all_signals)) if all_signals else 0.0
        net_exposure = float(np.sum(all_signals))

        return PortfolioSignal(
            signals=signals,
            regime=regime,
            strategy_name=self.name,
            metadata={
                "avg_signal":           round(avg_signal, 4),
                "net_exposure":         round(net_exposure, 4),
                "lookback_months":      self.lookback_months,
                "lookback_weights":     [round(w, 3) for w in self.lookback_weights],
                "crash_defense":        self.crash_defense_enabled,
                "vol_target":           self.vol_target,
                "n_long":  sum(1 for s in signals.values() if s.direction == Direction.LONG),
                "n_short": sum(1 for s in signals.values() if s.direction == Direction.SHORT),
            },
        )

    # ══════════════════════════════════════════
    # 분석 유틸리티
    # ══════════════════════════════════════════

    def compute_tsmom_series(
        self,
        prices:   pd.Series,
        rebal_freq: str = "M",
    ) -> pd.DataFrame:
        """
        시계열 전체 TSMOM 신호 이력 계산 (백테스트용)

        Returns
        -------
        DataFrame : columns = [raw_signal, vol_scalar, crash_mult, final_signal]
        """
        rebal_dates = pd.date_range(
            start=prices.index[0] + pd.DateOffset(months=max(self.lookback_months) + 1),
            end=prices.index[-1],
            freq=rebal_freq,
        )

        records = []
        returns = prices.pct_change().dropna()

        for dt in rebal_dates:
            prices_to_dt = prices.loc[prices.index <= dt]
            returns_to_dt = returns.loc[returns.index <= dt]

            raw, lb_rets = self._multi_lookback_signal(prices_to_dt, dt)
            if np.isnan(raw):
                continue

            vol_s = self._volatility_scale(returns_to_dt)

            crash_m = 1.0
            if self.crash_defense_enabled and len(prices_to_dt) > 50:
                crash_m, _ = self.crash_defense.crash_multiplier(returns_to_dt, prices_to_dt)

            final = float(np.clip(raw * vol_s * crash_m, -1, 1))
            records.append({
                "date":         dt,
                "raw_signal":   raw,
                "vol_scalar":   vol_s,
                "crash_mult":   crash_m,
                "final_signal": final,
                **lb_rets,
            })

        return pd.DataFrame(records).set_index("date")

    def signal_decay_analysis(
        self,
        prices:          pd.Series,
        max_hold_days:   int = 126,
    ) -> pd.Series:
        """
        신호 감쇠 분석: 보유 기간별 자기상관계수

        Returns
        -------
        pd.Series : lag(일) → autocorrelation
        """
        signal_ts = self.compute_tsmom_series(prices, rebal_freq="B")
        if "final_signal" not in signal_ts.columns:
            return pd.Series(dtype=float)

        sigs  = signal_ts["final_signal"]
        lags  = range(1, min(max_hold_days, len(sigs) - 1))
        acf   = {lag: sigs.autocorr(lag=lag) for lag in lags}
        return pd.Series(acf, name="signal_autocorr")

    # ══════════════════════════════════════════
    # 내부 헬퍼
    # ══════════════════════════════════════════

    def _signal_consistency(self, lb_returns: Dict[str, float]) -> float:
        """
        멀티 룩백 신호 방향 일관성 [0, 1]
        모든 룩백이 같은 방향이면 1.0
        """
        signs = [np.sign(v) for v in lb_returns.values() if v != 0]
        if not signs:
            return 0.0
        return abs(sum(signs)) / len(signs)

    def _extract_prices(
        self,
        features: pd.DataFrame,
        tickers:  List[str],
    ) -> Dict[str, pd.Series]:
        prices_dict: Dict[str, pd.Series] = {}
        price_col = "adj_close" if "adj_close" in features.columns else "close"

        if isinstance(features.index, pd.MultiIndex):
            idx_names    = features.index.names
            ticker_level = 0 if idx_names[0] != "date" else 1
            for ticker in tickers:
                try:
                    subset = features.xs(ticker, level=ticker_level)
                    if price_col in subset.columns:
                        prices_dict[ticker] = subset[price_col].dropna()
                except KeyError:
                    pass
            return prices_dict

        for ticker in tickers:
            if ticker in features.columns:
                prices_dict[ticker] = features[ticker].dropna()

        if not prices_dict and price_col in features.columns and len(tickers) == 1:
            prices_dict[tickers[0]] = features[price_col].dropna()

        return prices_dict


# ──────────────────────────────────────────────
# 단순 동작 테스트
# ──────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    np.random.seed(7)

    dates   = pd.date_range("2020-01-01", periods=750, freq="B")
    tickers = ["SPY", "QQQ", "IWM", "EFA", "EEM"]

    price_data = {}
    for tk in tickers:
        drift = np.random.uniform(-0.0003, 0.0006)
        price_data[tk] = np.cumprod(1 + np.random.randn(750) * 0.013 + drift) * 100

    features = pd.DataFrame(price_data, index=dates)
    features["close"] = features["SPY"]

    strat = TimeSeriesMomentumStrategy(
        name="tsmom_test",
        universe=tickers,
        params={
            "lookback_months": [1, 3, 6, 12],
            "lookback_weights": [0.1, 0.2, 0.3, 0.4],
            "crash_defense":   True,
            "sign_only":       False,
        },
    )

    port = strat.generate_portfolio_signals(features, universe=tickers)
    df   = port.to_dataframe()

    print("\n" + "=" * 65)
    print("TimeSeriesMomentumStrategy (TSMOM) 테스트 결과")
    print("=" * 65)
    print(df[["signal", "confidence", "direction", "vol_scalar", "crash_mult"]].to_string())
    print(f"\nPortfolio Metadata:")
    for k, v in port.metadata.items():
        print(f"  {k}: {v}")

    # 신호 이력 계산
    spy_prices = features["SPY"]
    spy_series = strat.compute_tsmom_series(spy_prices, rebal_freq="M")
    print(f"\nSPY TSMOM 이력 (마지막 6행):\n{spy_series.tail(6).to_string()}")
PYEOF
ok "strategies/momentum/time_series_momentum.py"

# ─────────────────────────────────────────────────────────────────────
log "생성 중: strategies/mean_reversion/__init__.py"
cat > 'strategies/mean_reversion/__init__.py' << 'PYEOF'
"""
strategies/mean_reversion/__init__.py
"""

from strategies.mean_reversion.pairs_trading import (
    PairsTradingStrategy,
    CointegrationAnalyzer,
    PairInfo,
)
from strategies.mean_reversion.statistical_arbitrage import (
    StatisticalArbitrageStrategy,
    KalmanFilterHedge,
    OUEstimator,
    OUParams,
    PCAResidualExtractor,
)

__all__ = [
    "PairsTradingStrategy",
    "CointegrationAnalyzer",
    "PairInfo",
    "StatisticalArbitrageStrategy",
    "KalmanFilterHedge",
    "OUEstimator",
    "OUParams",
    "PCAResidualExtractor",
]
PYEOF
ok "strategies/mean_reversion/__init__.py"

# ─────────────────────────────────────────────────────────────────────
log "생성 중: strategies/mean_reversion/pairs_trading.py"
cat > 'strategies/mean_reversion/pairs_trading.py' << 'PYEOF'
"""
strategies/mean_reversion/pairs_trading.py

페어 트레이딩 (Pairs Trading)
- Engle-Granger 2단계 공적분 검정
- OLS 헤지 비율 동적 추정 (롤링 OLS)
- 스프레드 Z-score 기반 진입/청산
- 페어 유효성 모니터링 (공적분 붕괴 감지)
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
from statsmodels.tsa.stattools import adfuller, coint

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
warnings.filterwarnings("ignore", category=FutureWarning)


# ──────────────────────────────────────────────
# 페어 메타데이터
# ──────────────────────────────────────────────

@dataclass
class PairInfo:
    """단일 페어의 공적분 분석 결과"""
    ticker_y:       str
    ticker_x:       str
    hedge_ratio:    float             # β (y = α + β·x + ε)
    intercept:      float             # α
    coint_pvalue:   float             # Engle-Granger p-value
    adf_pvalue:     float             # 잔차 ADF 검정 p-value
    half_life:      float             # 평균회귀 반감기 (거래일)
    spread_mean:    float             # 스프레드 평균
    spread_std:     float             # 스프레드 표준편차
    r_squared:      float             # OLS R²
    is_valid:       bool              # 유효 페어 여부
    last_updated:   pd.Timestamp = field(default_factory=pd.Timestamp.utcnow)
    metadata:       Dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        return (
            f"PairInfo({self.ticker_y}/{self.ticker_x} "
            f"β={self.hedge_ratio:.3f} "
            f"hl={self.half_life:.1f}d "
            f"valid={self.is_valid})"
        )


# ──────────────────────────────────────────────
# 공적분 검정 & 헤지 비율 추정
# ──────────────────────────────────────────────

class CointegrationAnalyzer:
    """Engle-Granger 공적분 분석 유틸리티"""

    def __init__(
        self,
        coint_pvalue_threshold: float = 0.05,
        adf_pvalue_threshold:   float = 0.05,
        min_half_life:          float = 5.0,    # 거래일
        max_half_life:          float = 126.0,  # 거래일 (약 6개월)
    ) -> None:
        self.coint_pvalue_threshold = coint_pvalue_threshold
        self.adf_pvalue_threshold   = adf_pvalue_threshold
        self.min_half_life          = min_half_life
        self.max_half_life          = max_half_life

    def fit_pair(
        self,
        y: pd.Series,
        x: pd.Series,
    ) -> PairInfo:
        """
        Engle-Granger 2단계 공적분 검정 + OLS 헤지 비율

        단계
        ----
        1. OLS 회귀: y = α + β·x + ε
        2. 잔차 ε에 ADF 검정 (단위근 없음 = 공적분)
        3. statsmodels coint() 추가 검증
        4. 반감기 계산: AR(1) 모형 기반
        """
        ticker_y = y.name or "Y"
        ticker_x = x.name or "X"

        # 정렬 및 결측치 제거
        df      = pd.concat([y, x], axis=1).dropna()
        y_clean = df.iloc[:, 0]
        x_clean = df.iloc[:, 1]

        if len(df) < 60:
            return self._invalid_pair(ticker_y, ticker_x, "insufficient_data")

        # ── OLS 회귀 ────────────────────────────
        X_mat   = add_constant(x_clean.values)
        model   = OLS(y_clean.values, X_mat).fit()
        alpha   = float(model.params[0])
        beta    = float(model.params[1])
        r2      = float(model.rsquared)
        spread  = y_clean - (alpha + beta * x_clean)

        # ── ADF 검정 (잔차) ──────────────────────
        try:
            adf_result = adfuller(spread.dropna(), autolag="AIC")
            adf_pval   = float(adf_result[1])
        except Exception:
            adf_pval = 1.0

        # ── Engle-Granger 공적분 검정 ────────────
        try:
            _, eg_pval, _ = coint(y_clean, x_clean)
            eg_pval       = float(eg_pval)
        except Exception:
            eg_pval = 1.0

        # ── 반감기 계산 ──────────────────────────
        half_life = self._calc_half_life(spread)

        # ── 유효성 판단 ──────────────────────────
        is_valid = (
            adf_pval  < self.adf_pvalue_threshold   and
            eg_pval   < self.coint_pvalue_threshold  and
            self.min_half_life <= half_life <= self.max_half_life
        )

        return PairInfo(
            ticker_y=ticker_y,
            ticker_x=ticker_x,
            hedge_ratio=beta,
            intercept=alpha,
            coint_pvalue=round(eg_pval, 4),
            adf_pvalue=round(adf_pval, 4),
            half_life=round(half_life, 2),
            spread_mean=round(float(spread.mean()), 6),
            spread_std=round(float(spread.std()), 6),
            r_squared=round(r2, 4),
            is_valid=is_valid,
            metadata={
                "n_obs":      len(df),
                "adf_stat":   round(float(adf_result[0]), 4) if adf_pval < 1.0 else None,
            },
        )

    @staticmethod
    def _calc_half_life(spread: pd.Series) -> float:
        """AR(1) 기반 평균회귀 반감기 (거래일)"""
        spread_lag  = spread.shift(1).dropna()
        delta       = spread.diff().dropna()
        common      = spread_lag.index.intersection(delta.index)
        if len(common) < 10:
            return np.inf

        try:
            ols     = OLS(delta[common].values, add_constant(spread_lag[common].values)).fit()
            rho     = float(ols.params[1])
            if rho >= 0 or np.isnan(rho):
                return np.inf
            return float(-np.log(2) / rho)
        except Exception:
            return np.inf

    @staticmethod
    def _invalid_pair(
        ticker_y: str,
        ticker_x: str,
        reason:   str,
    ) -> PairInfo:
        return PairInfo(
            ticker_y=ticker_y,
            ticker_x=ticker_x,
            hedge_ratio=1.0,
            intercept=0.0,
            coint_pvalue=1.0,
            adf_pvalue=1.0,
            half_life=np.inf,
            spread_mean=0.0,
            spread_std=1.0,
            r_squared=0.0,
            is_valid=False,
            metadata={"reason": reason},
        )

    def rolling_hedge_ratio(
        self,
        y:      pd.Series,
        x:      pd.Series,
        window: int = 63,
    ) -> pd.Series:
        """
        롤링 OLS 헤지 비율 (동적 헤지)

        Returns
        -------
        pd.Series : 날짜별 β
        """
        betas = []
        idx   = []

        for i in range(window, len(y) + 1):
            y_w = y.iloc[i - window: i]
            x_w = x.iloc[i - window: i]

            df_w = pd.concat([y_w, x_w], axis=1).dropna()
            if len(df_w) < window // 2:
                betas.append(np.nan)
            else:
                try:
                    m   = OLS(df_w.iloc[:, 0].values, add_constant(df_w.iloc[:, 1].values)).fit()
                    betas.append(float(m.params[1]))
                except Exception:
                    betas.append(np.nan)
            idx.append(y.index[i - 1])

        return pd.Series(betas, index=idx, name="hedge_ratio")


# ──────────────────────────────────────────────
# 메인 전략 클래스
# ──────────────────────────────────────────────

class PairsTradingStrategy(BaseStrategy, SignalSmoothingMixin, PositionSizingMixin):
    """
    Engle-Granger 공적분 기반 페어 트레이딩

    동작 흐름
    ---------
    1. fit() 단계: 후보 페어 공적분 검정 → 유효 페어 선별
    2. generate_signal() 단계:
       a. 현재 스프레드 계산
       b. Z-score = (spread - μ) / σ
       c. |Z| > entry_z  → 진입 신호
          |Z| < exit_z   → 청산 신호
          |Z| > stop_z   → 손절 (공적분 붕괴)
    3. 헤지 비율은 롤링 OLS로 동적 업데이트

    입력 DataFrame 컬럼
    --------------------
    필수 : 'close' 또는 'adj_close'
    형식 : Wide-format (columns = ticker) 또는 MultiIndex
    """

    STRATEGY_TYPE    = StrategyType.MEAN_REVERSION
    REQUIRED_COLUMNS = ["close"]
    MIN_HISTORY      = 252

    DEFAULT_PARAMS: Dict[str, Any] = {
        "formation_window":   252,    # 공적분 추정 윈도우 (거래일)
        "rolling_hedge":      True,   # 동적 헤지 비율 여부
        "rolling_window":     63,     # 롤링 OLS 윈도우
        "entry_z":            2.0,    # 진입 Z-score 임계값
        "exit_z":             0.5,    # 청산 Z-score 임계값
        "stop_z":             4.0,    # 손절 Z-score 임계값
        "zscore_window":      21,     # Z-score 롤링 윈도우
        "coint_pvalue":       0.05,   # 공적분 p-value 임계값
        "min_half_life":      5.0,    # 최소 반감기 (거래일)
        "max_half_life":      126.0,  # 최대 반감기 (거래일)
        "refit_interval":     63,     # 재학습 주기 (거래일)
        "vol_target":         0.10,   # 변동성 타겟
        "max_pairs":          20,     # 최대 활성 페어 수
        "smooth_span":        2,      # 신호 스무딩
    }

    def __init__(
        self,
        name:          str                       = "pairs_trading",
        pair_list:     Optional[List[Tuple[str, str]]] = None,
        universe:      Optional[List[str]]       = None,
        params:        Optional[Dict[str, Any]]  = None,
        **kwargs:      Any,
    ) -> None:
        merged = {**self.DEFAULT_PARAMS, **(params or {})}
        super().__init__(name=name, universe=universe or [], params=merged, **kwargs)

        self.pair_list         = pair_list or []   # [(y, x), ...] 고정 페어
        self.formation_window  = self.params["formation_window"]
        self.rolling_hedge     = self.params["rolling_hedge"]
        self.rolling_window    = self.params["rolling_window"]
        self.entry_z           = self.params["entry_z"]
        self.exit_z            = self.params["exit_z"]
        self.stop_z            = self.params["stop_z"]
        self.zscore_window     = self.params["zscore_window"]
        self.refit_interval    = self.params["refit_interval"]
        self.vol_target        = self.params["vol_target"]
        self.max_pairs         = self.params["max_pairs"]
        self.smooth_span       = self.params["smooth_span"]

        # 공적분 분석기
        self.analyzer = CointegrationAnalyzer(
            coint_pvalue_threshold=self.params["coint_pvalue"],
            min_half_life=self.params["min_half_life"],
            max_half_life=self.params["max_half_life"],
        )

        # 학습된 페어 정보 캐시
        self._pair_info:  Dict[Tuple[str, str], PairInfo] = {}
        self._hedge_ratios: Dict[Tuple[str, str], pd.Series] = {}
        self._fit_date:   Optional[pd.Timestamp] = None
        self._days_since_fit: int = 0

    # ══════════════════════════════════════════
    # 학습 (공적분 검정)
    # ══════════════════════════════════════════

    def fit(
        self,
        features: pd.DataFrame,
        **kwargs: Any,
    ) -> "PairsTradingStrategy":
        """
        후보 페어 공적분 검정 수행

        Parameters
        ----------
        features : Wide-format DataFrame (columns = ticker, index = date)
                   또는 MultiIndex (ticker, date)
        """
        self.logger.info("[%s] 공적분 검정 시작...", self.name)
        prices_wide = self._to_wide(features)

        if prices_wide.empty:
            self.logger.warning("[%s] 가격 데이터 없음 - fit 스킵", self.name)
            return self

        # 후보 페어 생성
        candidates = self.pair_list if self.pair_list else self._generate_candidates(prices_wide)
        self.logger.info("[%s] 후보 페어 수: %d", self.name, len(candidates))

        self._pair_info.clear()
        self._hedge_ratios.clear()
        valid_count = 0

        for (ty, tx) in candidates:
            if ty not in prices_wide.columns or tx not in prices_wide.columns:
                continue

            y = prices_wide[ty].dropna()
            x = prices_wide[tx].dropna()
            # 공통 인덱스 최근 formation_window 기간
            common = y.index.intersection(x.index)[-self.formation_window:]
            if len(common) < 60:
                continue

            pair_info = self.analyzer.fit_pair(y[common].rename(ty), x[common].rename(tx))
            self._pair_info[(ty, tx)] = pair_info

            if pair_info.is_valid:
                valid_count += 1
                # 롤링 헤지 비율 계산
                if self.rolling_hedge:
                    self._hedge_ratios[(ty, tx)] = self.analyzer.rolling_hedge_ratio(
                        y[common], x[common], window=self.rolling_window
                    )

        self._is_fitted  = True
        self._fit_date   = prices_wide.index[-1]
        self._days_since_fit = 0

        self.logger.info(
            "[%s] 공적분 검정 완료: %d/%d 페어 유효",
            self.name, valid_count, len(candidates),
        )
        return self

    # ══════════════════════════════════════════
    # 스프레드 & Z-score 계산
    # ══════════════════════════════════════════

    def _compute_spread(
        self,
        y:        pd.Series,
        x:        pd.Series,
        pair_key: Tuple[str, str],
    ) -> pd.Series:
        """
        스프레드 시계열 계산
        spread = y - (α + β·x)
        β는 롤링 OLS 또는 고정값 사용
        """
        pair_info = self._pair_info[pair_key]

        if self.rolling_hedge and pair_key in self._hedge_ratios:
            beta_series = self._hedge_ratios[pair_key].reindex(y.index, method="ffill")
        else:
            beta_series = pd.Series(pair_info.hedge_ratio, index=y.index)

        alpha   = pair_info.intercept
        spread  = y - (alpha + beta_series * x)
        return spread.dropna()

    def _compute_zscore(
        self,
        spread: pd.Series,
    ) -> pd.Series:
        """롤링 Z-score"""
        mu  = spread.rolling(self.zscore_window, min_periods=self.zscore_window // 2).mean()
        std = spread.rolling(self.zscore_window, min_periods=self.zscore_window // 2).std()
        return ((spread - mu) / std.replace(0, np.nan)).dropna()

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
        단일 종목 신호 (해당 종목이 포함된 모든 유효 페어의 평균)
        pair_key 를 kwargs로 전달하면 특정 페어 신호만 반환
        """
        if not self._is_fitted:
            self.logger.warning("[%s] fit()을 먼저 실행하세요.", self.name)
            return self._flat_signal("not_fitted")

        pair_key: Optional[Tuple[str, str]] = kwargs.get("pair_key")
        if pair_key:
            return self._single_pair_signal(features, pair_key)

        # ticker가 포함된 모든 유효 페어의 신호 평균
        related_signals = []
        prices_wide = self._to_wide(features)

        for (ty, tx), pair_info in self._pair_info.items():
            if not pair_info.is_valid:
                continue
            if ticker not in (ty, tx):
                continue
            if ty not in prices_wide.columns or tx not in prices_wide.columns:
                continue

            sig = self._single_pair_signal(features, (ty, tx))
            # ticker가 x 포지션이면 신호 반전
            if ticker == tx:
                sig = Signal(
                    signal=-sig.signal,
                    confidence=sig.confidence,
                    direction=Direction.SHORT if sig.direction == Direction.LONG
                              else (Direction.LONG if sig.direction == Direction.SHORT
                                    else Direction.FLAT),
                    metadata=sig.metadata,
                )
            related_signals.append(sig)

        if not related_signals:
            return self._flat_signal("no_valid_pairs")

        # 신뢰도 가중 평균
        weights = [s.confidence for s in related_signals]
        total_w = sum(weights) or 1.0
        avg_sig = sum(s.signal * w for s, w in zip(related_signals, weights)) / total_w
        avg_conf = sum(w for w in weights) / len(weights)
        direction = self._signal_to_direction(avg_sig)

        return Signal(
            signal=self._normalise_signal(avg_sig),
            confidence=self._clip_confidence(avg_conf),
            direction=direction,
            metadata={"n_pairs": len(related_signals)},
        )

    def _single_pair_signal(
        self,
        features: pd.DataFrame,
        pair_key: Tuple[str, str],
    ) -> Signal:
        """단일 페어 신호 생성"""
        pair_info = self._pair_info.get(pair_key)
        if pair_info is None or not pair_info.is_valid:
            return self._flat_signal("invalid_pair")

        ty, tx    = pair_key
        prices_wide = self._to_wide(features)

        if ty not in prices_wide.columns or tx not in prices_wide.columns:
            return self._flat_signal("ticker_not_in_features")

        y = prices_wide[ty].dropna()
        x = prices_wide[tx].dropna()

        common = y.index.intersection(x.index)
        if len(common) < self.zscore_window:
            return self._flat_signal("insufficient_overlap")

        y = y[common]
        x = x[common]

        spread  = self._compute_spread(y, x, pair_key)
        zscore  = self._compute_zscore(spread)

        if zscore.empty:
            return self._flat_signal("zscore_empty")

        current_z = float(zscore.iloc[-1])

        # ── 신호 결정 로직 ────────────────────
        if abs(current_z) > self.stop_z:
            # 공적분 붕괴 의심 → 청산 (신뢰도 낮음)
            return Signal(
                signal=0.0,
                confidence=0.1,
                direction=Direction.FLAT,
                metadata={
                    "zscore":       round(current_z, 4),
                    "trigger":      "stop_loss",
                    "pair":         f"{ty}/{tx}",
                    "half_life":    pair_info.half_life,
                },
            )

        if abs(current_z) > self.entry_z:
            # 진입: z > 0 → y 고평가 → y 매도, x 매수 (신호 음수)
            #        z < 0 → y 저평가 → y 매수, x 매도 (신호 양수)
            raw_sig   = -np.sign(current_z) * min(abs(current_z) / self.stop_z, 1.0)
            direction = Direction.SHORT if current_z > 0 else Direction.LONG
            # 반감기 기반 신뢰도 조정 (짧을수록 빠른 회귀 → 높은 신뢰)
            hl_factor  = min(1.0, 20.0 / max(pair_info.half_life, 1))
            confidence = 0.5 + 0.3 * abs(raw_sig) + 0.2 * hl_factor
            trigger    = "entry"

        elif abs(current_z) < self.exit_z:
            # 청산 구간
            raw_sig    = 0.0
            direction  = Direction.FLAT
            confidence = 0.6
            trigger    = "exit"

        else:
            # 관망 구간
            raw_sig    = -np.sign(current_z) * 0.3
            direction  = Direction.SHORT if current_z > 0 else Direction.LONG
            confidence = 0.3
            trigger    = "hold"

        # 변동성 스케일링
        spread_returns = spread.pct_change().dropna()
        rv = self._realised_vol(spread_returns, window=21)
        rv_val = float(rv.iloc[-1]) if not rv.empty and not np.isnan(rv.iloc[-1]) else 0.15
        sized  = self.volatility_scaled_size(raw_sig, max(rv_val, 0.005), self.vol_target)

        return Signal(
            signal=self._normalise_signal(sized),
            confidence=self._clip_confidence(confidence),
            direction=direction,
            metadata={
                "zscore":           round(current_z, 4),
                "trigger":          trigger,
                "pair":             f"{ty}/{tx}",
                "hedge_ratio":      round(pair_info.hedge_ratio, 4),
                "half_life":        pair_info.half_life,
                "coint_pvalue":     pair_info.coint_pvalue,
                "spread_vol":       round(rv_val, 4),
                "entry_z":          self.entry_z,
                "exit_z":           self.exit_z,
            },
        )

    def generate_portfolio_signals(
        self,
        features:  pd.DataFrame,
        universe:  Optional[List[str]] = None,
        **kwargs:  Any,
    ) -> PortfolioSignal:
        """
        모든 유효 페어에 대한 포트폴리오 신호

        Returns
        -------
        PortfolioSignal : 페어 키(y_x)를 ticker로 사용
        """
        if not self._is_fitted:
            self.logger.warning("[%s] fit()을 먼저 실행하세요.", self.name)
            all_tickers = universe or self.universe
            return PortfolioSignal(
                signals={t: self._flat_signal("not_fitted") for t in all_tickers},
                strategy_name=self.name,
            )

        # 재학습 체크
        self._days_since_fit += 1
        if self._days_since_fit >= self.refit_interval:
            self.logger.info("[%s] 재학습 실행 (days=%d)", self.name, self._days_since_fit)
            self.fit(features)

        signals: Dict[str, Signal] = {}
        valid_pairs = [
            (k, v) for k, v in self._pair_info.items()
            if v.is_valid
        ][:self.max_pairs]

        for pair_key, _ in valid_pairs:
            ty, tx    = pair_key
            pair_label = f"{ty}__{tx}"
            sig        = self._single_pair_signal(features, pair_key)
            signals[pair_label] = sig

        if not signals:
            return PortfolioSignal(
                signals={"no_pairs": self._flat_signal("no_valid_pairs")},
                strategy_name=self.name,
            )

        n_long  = sum(1 for s in signals.values() if s.direction == Direction.LONG)
        n_short = sum(1 for s in signals.values() if s.direction == Direction.SHORT)

        return PortfolioSignal(
            signals=signals,
            strategy_name=self.name,
            metadata={
                "n_valid_pairs":  len(valid_pairs),
                "n_long":         n_long,
                "n_short":        n_short,
                "entry_z":        self.entry_z,
                "exit_z":         self.exit_z,
                "days_since_fit": self._days_since_fit,
            },
        )

    # ══════════════════════════════════════════
    # 페어 분석 유틸리티
    # ══════════════════════════════════════════

    def get_valid_pairs(self) -> List[PairInfo]:
        """유효한 페어 목록 반환"""
        return [v for v in self._pair_info.values() if v.is_valid]

    def get_pair_summary(self) -> pd.DataFrame:
        """전체 페어 분석 결과 요약 DataFrame"""
        rows = []
        for (ty, tx), info in self._pair_info.items():
            rows.append({
                "pair":          f"{ty}/{tx}",
                "ticker_y":      ty,
                "ticker_x":      tx,
                "hedge_ratio":   info.hedge_ratio,
                "half_life":     info.half_life,
                "coint_pvalue":  info.coint_pvalue,
                "adf_pvalue":    info.adf_pvalue,
                "r_squared":     info.r_squared,
                "is_valid":      info.is_valid,
            })
        return pd.DataFrame(rows).sort_values("coint_pvalue") if rows else pd.DataFrame()

    def spread_zscore_history(
        self,
        features:  pd.DataFrame,
        pair_key:  Tuple[str, str],
    ) -> pd.DataFrame:
        """특정 페어의 스프레드 & Z-score 이력 반환"""
        if pair_key not in self._pair_info:
            raise ValueError(f"페어 {pair_key}가 없습니다. fit()을 먼저 실행하세요.")

        prices_wide = self._to_wide(features)
        ty, tx      = pair_key
        y = prices_wide[ty].dropna()
        x = prices_wide[tx].dropna()
        common = y.index.intersection(x.index)
        y, x   = y[common], x[common]

        spread = self._compute_spread(y, x, pair_key)
        zscore = self._compute_zscore(spread)

        return pd.DataFrame({"spread": spread, "zscore": zscore}).dropna()

    # ══════════════════════════════════════════
    # 내부 헬퍼
    # ══════════════════════════════════════════

    def _to_wide(self, features: pd.DataFrame) -> pd.DataFrame:
        """feature DataFrame → Wide-format (index=date, columns=ticker)"""
        price_col = "adj_close" if "adj_close" in features.columns else "close"

        if isinstance(features.index, pd.MultiIndex):
            idx_names    = features.index.names
            ticker_level = 0 if idx_names[0] != "date" else 1
            date_level   = 1 - ticker_level

            tickers = features.index.get_level_values(ticker_level).unique()
            wide    = {}
            for ticker in tickers:
                subset = features.xs(ticker, level=ticker_level)
                if price_col in subset.columns:
                    wide[ticker] = subset[price_col]
            return pd.DataFrame(wide)

        # Wide-format인 경우 그대로
        if price_col in features.columns:
            # 단일 종목 컬럼이 있으면 그대로 반환
            return features[[price_col]].rename(columns={price_col: features.columns[0]}) \
                   if len(features.columns) == 1 else features

        # 컬럼이 이미 ticker인 경우
        return features

    def _generate_candidates(
        self,
        prices: pd.DataFrame,
        max_candidates: int = 100,
    ) -> List[Tuple[str, str]]:
        """
        상관계수 기반 후보 페어 자동 생성
        (상관계수 높은 페어를 우선 검정)
        """
        returns = prices.pct_change().dropna()
        corr    = returns.corr()
        tickers = list(prices.columns)

        candidates: List[Tuple[float, str, str]] = []
        for i, ty in enumerate(tickers):
            for tx in tickers[i + 1:]:
                c = abs(corr.loc[ty, tx]) if (ty in corr.index and tx in corr.columns) else 0
                candidates.append((c, ty, tx))

        # 상관계수 높은 순 정렬
        candidates.sort(reverse=True)
        return [(ty, tx) for _, ty, tx in candidates[:max_candidates]]


# ──────────────────────────────────────────────
# 동작 테스트
# ──────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    np.random.seed(42)

    dates = pd.date_range("2021-01-01", periods=600, freq="B")
    n     = len(dates)

    # 공적분 관계 있는 페어 시뮬레이션
    x_base = np.cumsum(np.random.randn(n) * 0.01) + 100
    y_base = 1.5 * x_base + np.random.randn(n) * 0.5 + 10  # 공적분 O
    z_base = np.cumsum(np.random.randn(n) * 0.01) + 80      # 독립 자산

    features = pd.DataFrame({
        "AAPL": x_base,
        "MSFT": y_base,
        "GOOG": z_base,
        "close": x_base,
    }, index=dates)

    strat = PairsTradingStrategy(
        name="pairs_test",
        pair_list=[("MSFT", "AAPL"), ("GOOG", "AAPL")],
        params={"formation_window": 300, "entry_z": 1.5, "exit_z": 0.3},
    )

    strat.fit(features)

    print("\n" + "=" * 60)
    print("PairsTradingStrategy 테스트 결과")
    print("=" * 60)
    print("\n[페어 요약]")
    print(strat.get_pair_summary().to_string(index=False))

    port = strat.generate_portfolio_signals(features)
    print("\n[포트폴리오 신호]")
    df = port.to_dataframe()
    print(df[["signal", "confidence", "direction", "zscore", "trigger"]].to_string())
    print(f"\nMetadata: {port.metadata}")
PYEOF
ok "strategies/mean_reversion/pairs_trading.py"

# ─────────────────────────────────────────────────────────────────────
log "생성 중: strategies/mean_reversion/statistical_arbitrage.py"
cat > 'strategies/mean_reversion/statistical_arbitrage.py' << 'PYEOF'
"""
strategies/mean_reversion/statistical_arbitrage.py

통계적 차익거래 (Statistical Arbitrage)
- PCA 기반 공통 팩터 제거 → 잔차 평균회귀
- Kalman Filter 동적 헤지 비율 추정
- OU 프로세스 파라미터 추정 (θ, μ, σ)
- 포지션: 잔차 Z-score 기반, 포트폴리오 수준 중립화
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.decomposition import PCA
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

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")


# ──────────────────────────────────────────────
# OU 프로세스 파라미터
# ──────────────────────────────────────────────

@dataclass
class OUParams:
    """Ornstein-Uhlenbeck 프로세스 파라미터"""
    theta:     float   # 평균회귀 속도
    mu:        float   # 장기 평균
    sigma:     float   # 변동성
    half_life: float   # 반감기 = ln(2)/θ
    is_valid:  bool    # 유효 OU 프로세스 여부

    @property
    def entry_band(self) -> float:
        """OU 최적 진입 밴드 (σ/√(2θ))"""
        if self.theta <= 0:
            return 2.0
        return self.sigma / np.sqrt(2 * self.theta)


# ──────────────────────────────────────────────
# Kalman Filter 헤지 비율 추정기
# ──────────────────────────────────────────────

class KalmanFilterHedge:
    """
    Kalman Filter 기반 동적 헤지 비율 추정
    상태벡터: [β, α] (헤지 비율, 절편)
    """

    def __init__(
        self,
        delta:       float = 1e-4,   # 상태 전이 노이즈
        obs_noise:   float = 1e-3,   # 관측 노이즈
    ) -> None:
        self.delta     = delta
        self.obs_noise = obs_noise

    def filter(
        self,
        y: pd.Series,
        x: pd.Series,
    ) -> Tuple[pd.Series, pd.Series]:
        """
        Kalman Filter 실행

        Returns
        -------
        (beta_series, alpha_series) : 날짜별 동적 헤지 비율과 절편
        """
        n    = len(y)
        # 상태벡터 [β, α], 공분산 행렬
        beta  = np.zeros(n)
        alpha = np.zeros(n)
        P     = np.eye(2)                        # 초기 공분산
        Q     = self.delta * np.eye(2)           # 프로세스 노이즈
        R     = self.obs_noise                   # 관측 노이즈

        # 초기 상태
        theta = np.array([1.0, 0.0])             # [β_init, α_init]

        y_arr = y.values
        x_arr = x.values

        for t in range(n):
            F_t = np.array([x_arr[t], 1.0])      # 관측 행렬

            # Predict
            P = P + Q

            # Update
            S     = float(F_t @ P @ F_t) + R
            if abs(S) < 1e-12:
                beta[t]  = theta[0]
                alpha[t] = theta[1]
                continue

            K     = (P @ F_t) / S                # 칼만 이득
            inn   = y_arr[t] - float(F_t @ theta)  # 이노베이션
            theta = theta + K * inn
            P     = (np.eye(2) - np.outer(K, F_t)) @ P

            beta[t]  = theta[0]
            alpha[t] = theta[1]

        idx = y.index
        return pd.Series(beta, index=idx, name="beta"), pd.Series(alpha, index=idx, name="alpha")


# ──────────────────────────────────────────────
# OU 프로세스 파라미터 추정기
# ──────────────────────────────────────────────

class OUEstimator:
    """Ornstein-Uhlenbeck 프로세스 MLE 추정"""

    @staticmethod
    def fit(series: pd.Series) -> OUParams:
        """
        AR(1) 이산 근사로 OU 파라미터 추정
        dX = θ(μ - X)dt + σdW
        이산: X_{t+1} = μ(1-a) + a·X_t + ε
        where a = e^{-θΔt}
        """
        if len(series) < 20:
            return OUParams(theta=0.0, mu=float(series.mean()),
                            sigma=float(series.std()), half_life=np.inf, is_valid=False)

        x    = series.values
        x_t  = x[:-1]
        x_t1 = x[1:]

        # OLS: X_{t+1} = c + a·X_t
        A    = np.column_stack([np.ones(len(x_t)), x_t])
        try:
            res  = np.linalg.lstsq(A, x_t1, rcond=None)
            c, a = res[0]
        except Exception:
            return OUParams(theta=0.0, mu=float(series.mean()),
                            sigma=float(series.std()), half_life=np.inf, is_valid=False)

        if a <= 0 or a >= 1:
            return OUParams(theta=0.0, mu=float(series.mean()),
                            sigma=float(series.std()), half_life=np.inf, is_valid=False)

        # dt = 1 (일별)
        theta      = -np.log(a)
        mu_ou      = c / (1 - a)
        residuals  = x_t1 - (c + a * x_t)
        sigma      = float(np.std(residuals) / np.sqrt(1 - a ** 2))
        half_life  = float(np.log(2) / theta)

        is_valid = (
            theta > 0       and
            0 < half_life < 252    # 1거래일 ~ 1년
        )

        return OUParams(
            theta=round(theta, 6),
            mu=round(mu_ou, 6),
            sigma=round(sigma, 6),
            half_life=round(half_life, 2),
            is_valid=is_valid,
        )


# ──────────────────────────────────────────────
# PCA 잔차 추출기
# ──────────────────────────────────────────────

class PCAResidualExtractor:
    """
    PCA 공통 팩터 제거 후 잔차 추출
    잔차 = 종목 수익률 - 공통 팩터 설명 부분
    """

    def __init__(
        self,
        n_components:  int   = 5,
        window:        int   = 252,
        variance_thresh: float = 0.80,  # 누적 분산 설명 임계값
    ) -> None:
        self.n_components   = n_components
        self.window         = window
        self.variance_thresh = variance_thresh
        self._pca:   Optional[PCA]           = None
        self._scaler: Optional[StandardScaler] = None
        self._loadings: Optional[np.ndarray]  = None

    def fit(self, returns: pd.DataFrame) -> "PCAResidualExtractor":
        """수익률 행렬로 PCA 학습"""
        clean = returns.dropna(axis=1, thresh=len(returns) // 2).fillna(0)

        self._scaler  = StandardScaler()
        scaled        = self._scaler.fit_transform(clean)

        # 누적 분산 기준으로 컴포넌트 수 자동 결정
        pca_full = PCA()
        pca_full.fit(scaled)
        cum_var  = np.cumsum(pca_full.explained_variance_ratio_)
        n_comp   = int(np.searchsorted(cum_var, self.variance_thresh) + 1)
        n_comp   = min(n_comp, self.n_components, clean.shape[1] - 1)

        self._pca  = PCA(n_components=n_comp)
        self._pca.fit(scaled)
        self._loadings = self._pca.components_   # (n_comp, n_tickers)
        self._columns  = clean.columns.tolist()

        return self

    def transform(self, returns: pd.DataFrame) -> pd.DataFrame:
        """
        공통 팩터 제거 후 잔차 반환

        Returns
        -------
        DataFrame : 팩터-중립화된 잔차 수익률
        """
        if self._pca is None or self._scaler is None:
            raise RuntimeError("fit()을 먼저 호출하세요.")

        clean = returns.reindex(columns=self._columns).fillna(0)
        scaled = self._scaler.transform(clean)

        # 팩터 점수 및 재구성
        scores = self._pca.transform(scaled)     # (T, n_comp)
        recon  = self._pca.inverse_transform(scores)  # (T, n_tickers)

        # 잔차 = 원래 - 팩터 재구성
        residuals = scaled - recon
        # 역변환 (스케일 복원)
        residuals_orig = residuals * self._scaler.scale_

        return pd.DataFrame(residuals_orig, index=returns.index, columns=self._columns)

    def rolling_residuals(
        self,
        returns: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        롤링 윈도우로 PCA를 재학습하며 잔차 계산
        """
        all_residuals = []
        n = len(returns)

        for end in range(self.window, n + 1):
            window_ret = returns.iloc[end - self.window: end]
            try:
                extractor = PCAResidualExtractor(
                    n_components=self.n_components,
                    window=self.window,
                    variance_thresh=self.variance_thresh,
                )
                extractor.fit(window_ret)
                last_ret  = returns.iloc[[end - 1]]
                residual  = extractor.transform(last_ret)
                residual.index = [returns.index[end - 1]]
                all_residuals.append(residual)
            except Exception:
                pass

        if not all_residuals:
            return pd.DataFrame()
        return pd.concat(all_residuals)


# ──────────────────────────────────────────────
# 메인 전략 클래스
# ──────────────────────────────────────────────

class StatisticalArbitrageStrategy(BaseStrategy, SignalSmoothingMixin, PositionSizingMixin):
    """
    통계적 차익거래 (Statistical Arbitrage)

    알고리즘
    --------
    1. 수익률 행렬에서 PCA로 공통 팩터 제거
    2. 잔차 누적합 → OU 프로세스 모델링
    3. Kalman Filter로 동적 헤지 비율 추정
    4. OU 파라미터 기반 최적 진입/청산 밴드 결정
    5. 잔차 Z-score로 신호 생성

    입력 DataFrame 컬럼
    --------------------
    필수 : 'close' 또는 'adj_close'
    형식 : Wide-format (columns = ticker) 또는 MultiIndex
    """

    STRATEGY_TYPE    = StrategyType.MEAN_REVERSION
    REQUIRED_COLUMNS = ["close"]
    MIN_HISTORY      = 252

    DEFAULT_PARAMS: Dict[str, Any] = {
        "pca_components":      5,      # PCA 컴포넌트 수
        "pca_variance_thresh": 0.80,   # 누적 분산 설명 임계값
        "pca_window":          252,    # PCA 학습 윈도우
        "use_kalman":          True,   # Kalman Filter 헤지 비율
        "kalman_delta":        1e-4,   # Kalman 상태 전이 노이즈
        "ou_min_halflife":     2.0,    # OU 유효 최소 반감기 (일)
        "ou_max_halflife":     63.0,   # OU 유효 최대 반감기 (일)
        "entry_z":             2.0,    # 진입 Z-score
        "exit_z":              0.5,    # 청산 Z-score
        "stop_z":              4.0,    # 손절 Z-score
        "zscore_window":       21,     # Z-score 계산 윈도우
        "vol_target":          0.10,   # 변동성 타겟
        "refit_interval":      21,     # 재학습 주기 (거래일)
        "smooth_span":         2,      # 신호 스무딩
        "dollar_neutral":      True,   # 달러 중립 포지션
    }

    def __init__(
        self,
        name:     str                      = "stat_arb",
        universe: Optional[List[str]]      = None,
        params:   Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        merged = {**self.DEFAULT_PARAMS, **(params or {})}
        super().__init__(name=name, universe=universe or [], params=merged, **kwargs)

        self.pca_components      = self.params["pca_components"]
        self.pca_variance_thresh = self.params["pca_variance_thresh"]
        self.pca_window          = self.params["pca_window"]
        self.use_kalman          = self.params["use_kalman"]
        self.entry_z             = self.params["entry_z"]
        self.exit_z              = self.params["exit_z"]
        self.stop_z              = self.params["stop_z"]
        self.zscore_window       = self.params["zscore_window"]
        self.vol_target          = self.params["vol_target"]
        self.refit_interval      = self.params["refit_interval"]
        self.smooth_span         = self.params["smooth_span"]
        self.dollar_neutral      = self.params["dollar_neutral"]
        self.ou_min_hl           = self.params["ou_min_halflife"]
        self.ou_max_hl           = self.params["ou_max_halflife"]

        # 모듈 초기화
        self.pca_extractor = PCAResidualExtractor(
            n_components=self.pca_components,
            window=self.pca_window,
            variance_thresh=self.pca_variance_thresh,
        )
        self.kalman_hedge = KalmanFilterHedge(
            delta=self.params["kalman_delta"]
        )
        self.ou_estimator = OUEstimator()

        # 학습 결과 캐시
        self._residuals:    Optional[pd.DataFrame]       = None
        self._ou_params:    Dict[str, OUParams]          = {}
        self._kf_betas:     Dict[str, pd.Series]         = {}
        self._zscore_hist:  Dict[str, pd.Series]         = {}
        self._days_since_fit: int = 0

    # ══════════════════════════════════════════
    # 학습
    # ══════════════════════════════════════════

    def fit(
        self,
        features: pd.DataFrame,
        **kwargs: Any,
    ) -> "StatisticalArbitrageStrategy":
        """
        PCA 학습 + OU 파라미터 추정 + Kalman Filter 실행
        """
        self.logger.info("[%s] StatArb 학습 시작...", self.name)
        prices_wide = self._to_wide(features)

        if prices_wide.empty or len(prices_wide) < self.MIN_HISTORY:
            self.logger.warning("[%s] 데이터 부족 - fit 스킵", self.name)
            return self

        returns = prices_wide.pct_change().dropna()

        # ── PCA 학습 ────────────────────────────
        try:
            self.pca_extractor.fit(returns.iloc[-self.pca_window:])
            residuals = self.pca_extractor.transform(returns)
            self._residuals = residuals.cumsum()   # 잔차 누적합 → mean-reverting 시계열
        except Exception as e:
            self.logger.error("[%s] PCA 실패: %s", self.name, e)
            return self

        # ── OU 파라미터 추정 ─────────────────────
        self._ou_params.clear()
        self._kf_betas.clear()

        for ticker in self._residuals.columns:
            resid_series = self._residuals[ticker].dropna()
            ou           = OUEstimator.fit(resid_series)

            # 유효성 필터
            if ou.is_valid and self.ou_min_hl <= ou.half_life <= self.ou_max_hl:
                self._ou_params[ticker] = ou
            else:
                ou.is_valid = False
                self._ou_params[ticker] = ou

        valid_count = sum(1 for p in self._ou_params.values() if p.is_valid)
        self.logger.info(
            "[%s] OU 추정 완료: %d/%d 종목 유효",
            self.name, valid_count, len(self._ou_params)
        )

        # ── Z-score 이력 계산 ────────────────────
        self._compute_zscore_history()

        self._is_fitted      = True
        self._days_since_fit = 0
        return self

    def _compute_zscore_history(self) -> None:
        """잔차 시계열의 Z-score 이력 계산"""
        if self._residuals is None:
            return
        self._zscore_hist.clear()
        for ticker, resid in self._residuals.items():
            mu  = resid.rolling(self.zscore_window, min_periods=self.zscore_window // 2).mean()
            std = resid.rolling(self.zscore_window, min_periods=self.zscore_window // 2).std()
            zscore = ((resid - mu) / std.replace(0, np.nan)).dropna()
            self._zscore_hist[ticker] = zscore

    # ══════════════════════════════════════════
    # 신호 생성
    # ══════════════════════════════════════════

    def _ticker_signal(self, ticker: str) -> Signal:
        """단일 종목 잔차 Z-score 기반 신호"""
        ou = self._ou_params.get(ticker)
        if ou is None or not ou.is_valid:
            return self._flat_signal(f"{ticker}_invalid_ou")

        zscore_series = self._zscore_hist.get(ticker)
        if zscore_series is None or zscore_series.empty:
            return self._flat_signal(f"{ticker}_no_zscore")

        current_z = float(zscore_series.iloc[-1])
        if np.isnan(current_z):
            return self._flat_signal(f"{ticker}_nan_zscore")

        # OU 기반 동적 진입 밴드 (고정 entry_z 보완)
        ou_band   = ou.entry_band
        eff_entry = max(self.entry_z, ou_band * 0.5)

        # 신호 결정
        if abs(current_z) > self.stop_z:
            return Signal(
                signal=0.0, confidence=0.1, direction=Direction.FLAT,
                metadata={"zscore": round(current_z, 4), "trigger": "stop",
                          "ticker": ticker, "half_life": ou.half_life},
            )

        if abs(current_z) > eff_entry:
            raw_sig   = -np.sign(current_z) * min(abs(current_z) / self.stop_z, 1.0)
            direction = Direction.SHORT if current_z > 0 else Direction.LONG
            # 반감기 기반 신뢰도: 짧을수록 고신뢰
            hl_factor  = min(1.0, 10.0 / max(ou.half_life, 1))
            confidence = 0.5 + 0.3 * abs(raw_sig) + 0.2 * hl_factor
            trigger    = "entry"

        elif abs(current_z) < self.exit_z:
            raw_sig    = 0.0
            direction  = Direction.FLAT
            confidence = 0.6
            trigger    = "exit"

        else:
            raw_sig    = -np.sign(current_z) * 0.2
            direction  = Direction.SHORT if current_z > 0 else Direction.LONG
            confidence = 0.25
            trigger    = "hold"

        # 변동성 스케일링
        resid        = self._residuals[ticker].dropna() if self._residuals is not None else pd.Series()
        resid_ret    = resid.pct_change().dropna()
        rv           = self._realised_vol(resid_ret, window=21) if len(resid_ret) > 21 else pd.Series([0.15])
        rv_val       = float(rv.iloc[-1]) if not rv.empty and not np.isnan(rv.iloc[-1]) else 0.15
        sized        = self.volatility_scaled_size(raw_sig, max(rv_val, 0.005), self.vol_target)

        return Signal(
            signal=self._normalise_signal(sized),
            confidence=self._clip_confidence(confidence),
            direction=direction,
            metadata={
                "zscore":      round(current_z, 4),
                "trigger":     trigger,
                "ticker":      ticker,
                "ou_theta":    round(ou.theta, 4),
                "ou_mu":       round(ou.mu, 4),
                "ou_sigma":    round(ou.sigma, 4),
                "half_life":   round(ou.half_life, 2),
                "entry_band":  round(eff_entry, 4),
                "resid_vol":   round(rv_val, 4),
            },
        )

    def generate_signal(
        self,
        features: pd.DataFrame,
        ticker:   str,
        **kwargs: Any,
    ) -> Signal:
        if not self._is_fitted:
            return self._flat_signal("not_fitted")
        return self._ticker_signal(ticker)

    def generate_portfolio_signals(
        self,
        features:  pd.DataFrame,
        universe:  Optional[List[str]] = None,
        **kwargs:  Any,
    ) -> PortfolioSignal:
        """포트폴리오 수준 StatArb 신호"""
        tickers = universe or self.universe or (
            list(self._ou_params.keys()) if self._ou_params else []
        )

        if not self._is_fitted:
            self.logger.warning("[%s] fit()을 먼저 실행하세요.", self.name)
            return PortfolioSignal(
                signals={t: self._flat_signal("not_fitted") for t in tickers},
                strategy_name=self.name,
            )

        # 재학습 체크
        self._days_since_fit += 1
        if self._days_since_fit >= self.refit_interval:
            self.logger.info("[%s] 재학습 실행 (days=%d)", self.name, self._days_since_fit)
            self.fit(features)

        signals: Dict[str, Signal] = {}
        for ticker in (tickers or list(self._ou_params.keys())):
            signals[ticker] = self._ticker_signal(ticker)

        # ── 달러 중립화 ──────────────────────────
        if self.dollar_neutral:
            signals = self._dollar_neutralise(signals)

        n_long  = sum(1 for s in signals.values() if s.direction == Direction.LONG)
        n_short = sum(1 for s in signals.values() if s.direction == Direction.SHORT)
        n_valid = sum(1 for p in self._ou_params.values() if p.is_valid)
        net_exp = sum(s.signal for s in signals.values())

        return PortfolioSignal(
            signals=signals,
            strategy_name=self.name,
            metadata={
                "n_valid_ou":     n_valid,
                "n_long":         n_long,
                "n_short":        n_short,
                "net_exposure":   round(net_exp, 4),
                "dollar_neutral": self.dollar_neutral,
                "pca_components": self.pca_extractor.n_components,
                "days_since_fit": self._days_since_fit,
            },
        )

    # ══════════════════════════════════════════
    # 달러 중립화
    # ══════════════════════════════════════════

    def _dollar_neutralise(
        self,
        signals: Dict[str, Signal],
    ) -> Dict[str, Signal]:
        """
        롱-숏 달러 노출 중립화
        총 롱 합계 = |총 숏 합계| 가 되도록 비례 조정
        """
        long_sum  = sum(s.signal for s in signals.values() if s.signal > 0)
        short_sum = abs(sum(s.signal for s in signals.values() if s.signal < 0))

        if long_sum == 0 or short_sum == 0:
            return signals

        neutralised = {}
        for ticker, sig in signals.items():
            if sig.signal > 0:
                scale = min(long_sum, short_sum) / long_sum
                new_s = sig.signal * scale
            elif sig.signal < 0:
                scale = min(long_sum, short_sum) / short_sum
                new_s = sig.signal * scale
            else:
                new_s = 0.0

            neutralised[ticker] = Signal(
                signal=self._normalise_signal(new_s),
                confidence=sig.confidence,
                direction=sig.direction,
                metadata={**sig.metadata, "dollar_neutral_scale": round(scale if sig.signal != 0 else 1.0, 4)},
            )
        return neutralised

    # ══════════════════════════════════════════
    # 분석 유틸리티
    # ══════════════════════════════════════════

    def get_ou_summary(self) -> pd.DataFrame:
        """OU 파라미터 요약 DataFrame"""
        rows = []
        for ticker, ou in self._ou_params.items():
            rows.append({
                "ticker":     ticker,
                "theta":      ou.theta,
                "mu":         ou.mu,
                "sigma":      ou.sigma,
                "half_life":  ou.half_life,
                "entry_band": ou.entry_band if ou.is_valid else np.nan,
                "is_valid":   ou.is_valid,
            })
        return pd.DataFrame(rows).sort_values("half_life") if rows else pd.DataFrame()

    def get_zscore_snapshot(self) -> pd.Series:
        """현재 시점의 모든 종목 Z-score"""
        snapshot = {}
        for ticker, zs in self._zscore_hist.items():
            if not zs.empty:
                snapshot[ticker] = round(float(zs.iloc[-1]), 4)
        return pd.Series(snapshot, name="zscore").sort_values()

    def pca_explained_variance(self) -> Optional[pd.Series]:
        """PCA 설명 분산 비율"""
        if self.pca_extractor._pca is None:
            return None
        ratios = self.pca_extractor._pca.explained_variance_ratio_
        return pd.Series(
            ratios,
            index=[f"PC{i+1}" for i in range(len(ratios))],
            name="explained_variance_ratio",
        )

    # ══════════════════════════════════════════
    # 내부 헬퍼
    # ══════════════════════════════════════════

    def _to_wide(self, features: pd.DataFrame) -> pd.DataFrame:
        """feature DataFrame → Wide-format"""
        price_col = "adj_close" if "adj_close" in features.columns else "close"

        if isinstance(features.index, pd.MultiIndex):
            idx_names    = features.index.names
            ticker_level = 0 if idx_names[0] != "date" else 1
            tickers      = features.index.get_level_values(ticker_level).unique()
            wide = {}
            for ticker in tickers:
                subset = features.xs(ticker, level=ticker_level)
                if price_col in subset.columns:
                    wide[ticker] = subset[price_col]
            return pd.DataFrame(wide)

        # Wide-format (컬럼이 ticker)
        if price_col not in features.columns:
            return features

        return features


# ──────────────────────────────────────────────
# 동작 테스트
# ──────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    np.random.seed(99)

    dates   = pd.date_range("2020-01-01", periods=700, freq="B")
    n       = len(dates)
    tickers = [f"STK_{i:02d}" for i in range(15)]

    # 공통 팩터 + 개별 노이즈 시뮬레이션
    market   = np.cumsum(np.random.randn(n) * 0.008)
    sector   = np.cumsum(np.random.randn(n) * 0.005)

    prices = {}
    for tk in tickers:
        b_m  = np.random.uniform(0.5, 1.5)
        b_s  = np.random.uniform(0.0, 0.8)
        idio = np.cumsum(np.random.randn(n) * 0.004)  # 평균회귀 성질 부여
        p    = 100 * np.exp(b_m * market + b_s * sector + idio)
        prices[tk] = p

    features = pd.DataFrame(prices, index=dates)
    features["close"] = features["STK_00"]

    strat = StatisticalArbitrageStrategy(
        name="stat_arb_test",
        universe=tickers,
        params={
            "pca_components":  3,
            "pca_window":      252,
            "entry_z":         1.8,
            "ou_max_halflife": 50.0,
        },
    )

    strat.fit(features)

    print("\n" + "=" * 65)
    print("StatisticalArbitrageStrategy 테스트 결과")
    print("=" * 65)

    print("\n[OU 파라미터 요약]")
    print(strat.get_ou_summary().to_string(index=False))

    print("\n[현재 Z-score]")
    print(strat.get_zscore_snapshot().to_string())

    if strat.pca_explained_variance() is not None:
        print("\n[PCA 설명 분산]")
        print(strat.pca_explained_variance().to_string())

    port = strat.generate_portfolio_signals(features, universe=tickers)
    df   = port.to_dataframe()
    print("\n[포트폴리오 신호 (상위 10)]")
    print(df[["signal", "confidence", "direction", "zscore", "half_life"]].head(10).to_string())
    print(f"\nMetadata: {port.metadata}")
PYEOF
ok "strategies/mean_reversion/statistical_arbitrage.py"

# ─────────────────────────────────────────────────────────────────────
log "생성 중: strategies/factor/__init__.py"
cat > 'strategies/factor/__init__.py' << 'PYEOF'
"""
strategies/factor/__init__.py
"""

from strategies.factor.multi_factor import (
    MultiFactorStrategy,
    FactorCalculator,
    FactorCombiner,
    FactorScores,
    FactorName,
)
from strategies.factor.factor_timing import (
    FactorTimingStrategy,
    RegimeDetector,
    RegimeState,
    FactorMomentumTracker,
)

__all__ = [
    # multi_factor
    "MultiFactorStrategy",
    "FactorCalculator",
    "FactorCombiner",
    "FactorScores",
    "FactorName",
    # factor_timing
    "FactorTimingStrategy",
    "RegimeDetector",
    "RegimeState",
    "FactorMomentumTracker",
]
PYEOF
ok "strategies/factor/__init__.py"

# ─────────────────────────────────────────────────────────────────────
log "생성 중: strategies/factor/multi_factor.py"
cat > 'strategies/factor/multi_factor.py' << 'PYEOF'
"""
strategies/factor/multi_factor.py

AQR 스타일 멀티팩터 전략
- QMJ  (Quality Minus Junk)  : Asness, Frazzini & Pedersen (2019)
- HML  (High Minus Low)      : Fama & French 가치 팩터
- SMB  (Small Minus Big)     : Fama & French 규모 팩터
- MOM  (Momentum)            : Carhart (1997)
- BAB  (Betting Against Beta): Frazzini & Pedersen (2014)

각 팩터는 독립적으로 계산되며, 상관관계 기반 결합으로 최종 신호 생성
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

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
# 팩터 열거형
# ──────────────────────────────────────────────

class FactorName(str, Enum):
    QMJ = "qmj"
    HML = "hml"
    SMB = "smb"
    MOM = "mom"
    BAB = "bab"


# ──────────────────────────────────────────────
# 팩터 스코어 컨테이너
# ──────────────────────────────────────────────

@dataclass
class FactorScores:
    """단일 종목의 모든 팩터 스코어"""
    ticker:    str
    qmj:       Optional[float] = None   # 품질 (높을수록 좋음)
    hml:       Optional[float] = None   # 가치 (높을수록 저평가)
    smb:       Optional[float] = None   # 규모 (낮을수록 소형주)
    mom:       Optional[float] = None   # 모멘텀
    bab:       Optional[float] = None   # 베타 (낮을수록 저베타)
    composite: Optional[float] = None   # 최종 결합 스코어

    def to_dict(self) -> Dict[str, Optional[float]]:
        return {
            "qmj": self.qmj, "hml": self.hml, "smb": self.smb,
            "mom": self.mom, "bab": self.bab, "composite": self.composite,
        }

    def available_factors(self) -> List[str]:
        return [f for f in ["qmj", "hml", "smb", "mom", "bab"]
                if getattr(self, f) is not None]


# ──────────────────────────────────────────────
# 개별 팩터 계산기 (독립 컴포넌트)
# ──────────────────────────────────────────────

class FactorCalculator:
    """
    AQR 스타일 팩터 점수 계산기

    입력: feature_engineering 출력 DataFrame의 컬럼들
    출력: 정규화된 팩터 스코어 [-1, 1]
    """

    # ── QMJ (Quality Minus Junk) ─────────────

    @staticmethod
    def compute_qmj(
        features: pd.DataFrame,
        ticker:   str,
    ) -> Optional[float]:
        """
        품질 팩터 (QMJ)
        수익성 + 성장성 + 안전성 + 배당성향 합산

        필요 컬럼:
        - roe, roa, gross_margin (수익성)
        - earnings_growth, sales_growth (성장성)
        - debt_to_equity, current_ratio (안전성)
        - dividend_yield (배당성향)
        """
        quality_scores = []

        # 수익성
        for col in ["roe", "roa", "gross_margin"]:
            if col in features.columns:
                v = features[col].iloc[-1]
                if pd.notna(v):
                    quality_scores.append(float(v))

        # 안전성 (낮은 부채 = 높은 품질)
        if "debt_to_equity" in features.columns:
            v = features["debt_to_equity"].iloc[-1]
            if pd.notna(v):
                quality_scores.append(-float(v))  # 부채 낮을수록 품질 높음

        if "current_ratio" in features.columns:
            v = features["current_ratio"].iloc[-1]
            if pd.notna(v):
                quality_scores.append(float(v))

        # 배당 안정성
        if "dividend_yield" in features.columns:
            v = features["dividend_yield"].iloc[-1]
            if pd.notna(v):
                quality_scores.append(float(v))

        if not quality_scores:
            # 폴백: 기술적 대용 (변동성 역수 + 수익률 일관성)
            if "close" in features.columns:
                returns = features["close"].pct_change().dropna()
                if len(returns) > 21:
                    vol   = returns.rolling(63).std().iloc[-1]
                    skew  = float(returns.tail(63).skew())
                    quality_scores = [-float(vol), skew * 0.1]

        if not quality_scores:
            return None

        raw = float(np.mean(quality_scores))
        return float(np.clip(raw, -3, 3) / 3)  # [-1, 1] 정규화

    # ── HML (High Minus Low) ─────────────────

    @staticmethod
    def compute_hml(
        features: pd.DataFrame,
        ticker:   str,
    ) -> Optional[float]:
        """
        가치 팩터 (HML)
        B/P, E/P, S/P, CF/P 등 복합 가치 지표

        필요 컬럼:
        - book_to_price, earnings_yield (= E/P = 1/PE)
        - sales_to_price, cf_to_price
        - ev_to_ebitda (낮을수록 저평가)
        """
        value_scores = []

        # Book-to-Price (B/P)
        if "book_to_price" in features.columns:
            v = features["book_to_price"].iloc[-1]
            if pd.notna(v) and v > 0:
                value_scores.append(float(np.log(v + 1e-6)))

        # Earnings Yield (E/P)
        if "earnings_yield" in features.columns:
            v = features["earnings_yield"].iloc[-1]
            if pd.notna(v):
                value_scores.append(float(v))
        elif "pe_ratio" in features.columns:
            v = features["pe_ratio"].iloc[-1]
            if pd.notna(v) and v > 0:
                value_scores.append(float(1.0 / v))

        # Sales-to-Price
        if "sales_to_price" in features.columns:
            v = features["sales_to_price"].iloc[-1]
            if pd.notna(v):
                value_scores.append(float(v))

        # EV/EBITDA (낮을수록 저평가 → 음수화)
        if "ev_to_ebitda" in features.columns:
            v = features["ev_to_ebitda"].iloc[-1]
            if pd.notna(v) and v > 0:
                value_scores.append(-float(np.log(v + 1e-6)))

        if not value_scores:
            return None

        raw = float(np.mean(value_scores))
        return float(np.clip(raw / 2.0, -1.0, 1.0))

    # ── SMB (Small Minus Big) ────────────────

    @staticmethod
    def compute_smb(
        features: pd.DataFrame,
        ticker:   str,
        universe_mcap: Optional[pd.Series] = None,
    ) -> Optional[float]:
        """
        규모 팩터 (SMB)
        시가총액 역수 기반 소형주 선호

        필요 컬럼:
        - market_cap
        - shares_outstanding + close (대체)

        Returns
        -------
        float : 양수 = 소형주, 음수 = 대형주
        """
        mcap = None

        if "market_cap" in features.columns:
            mcap = features["market_cap"].iloc[-1]
        elif "shares_outstanding" in features.columns and "close" in features.columns:
            shares = features["shares_outstanding"].iloc[-1]
            price  = features["close"].iloc[-1]
            if pd.notna(shares) and pd.notna(price):
                mcap = shares * price

        if mcap is None or pd.isna(mcap) or mcap <= 0:
            return None

        # 유니버스 중앙값 기준 정규화
        if universe_mcap is not None and not universe_mcap.empty:
            median_mcap = universe_mcap.median()
            if median_mcap > 0:
                # 중앙값 대비 상대 크기 → 소형주 = 양수
                ratio = float(np.log(median_mcap / mcap))
                return float(np.clip(ratio / 3.0, -1.0, 1.0))

        # 유니버스 없으면 절대 시총 기반 대략적 점수
        log_mcap = np.log10(mcap)
        # 소형주 < 10억달러 ≈ 10^9, 대형주 > 1000억달러 ≈ 10^11
        normalised = (11.0 - log_mcap) / 4.0   # 소형 → 양수
        return float(np.clip(normalised, -1.0, 1.0))

    # ── MOM (Momentum) ───────────────────────

    @staticmethod
    def compute_mom(
        features:        pd.DataFrame,
        ticker:          str,
        formation_months: int = 12,
        skip_months:     int  = 1,
    ) -> Optional[float]:
        """
        모멘텀 팩터 (MOM) — 12-1개월 수익률

        필요 컬럼: 'close' 또는 'adj_close'
        """
        price_col = "adj_close" if "adj_close" in features.columns else "close"
        if price_col not in features.columns:
            return None

        prices = features[price_col].dropna()
        if len(prices) < formation_months * 21:
            return None

        end_idx   = max(0, len(prices) - 1 - skip_months * 21)
        start_idx = max(0, len(prices) - 1 - formation_months * 21)

        if start_idx >= end_idx:
            return None

        start_p = prices.iloc[start_idx]
        end_p   = prices.iloc[end_idx]

        if start_p <= 0:
            return None

        ret = (end_p / start_p) - 1.0
        return float(np.clip(ret / 0.40, -1.0, 1.0))  # 40% 기준 정규화

    # ── BAB (Betting Against Beta) ───────────

    @staticmethod
    def compute_bab(
        features:       pd.DataFrame,
        ticker:         str,
        market_returns: Optional[pd.Series] = None,
        window:         int = 252,
    ) -> Optional[float]:
        """
        베타 팩터 (BAB) — 저베타 선호 (양수 = 저베타)

        필요 컬럼: 'close' 또는 'adj_close'
        market_returns: 시장 수익률 Series (없으면 피어 평균으로 대체)
        """
        price_col = "adj_close" if "adj_close" in features.columns else "close"
        if price_col not in features.columns:
            return None

        prices  = features[price_col].dropna()
        returns = prices.pct_change().dropna()

        if len(returns) < window // 2:
            return None

        asset_rets = returns.iloc[-window:]

        if market_returns is not None and len(market_returns) >= len(asset_rets):
            mkt = market_returns.reindex(asset_rets.index).dropna()
            common = asset_rets.index.intersection(mkt.index)
            if len(common) < 30:
                return None
            cov  = float(asset_rets[common].cov(mkt[common]))
            mvar = float(mkt[common].var())
            beta = cov / mvar if mvar > 0 else 1.0
        else:
            # 시장 없으면 변동성 기반 대용
            vol  = float(asset_rets.std() * np.sqrt(252))
            beta = vol / 0.15  # 시장 변동성 15% 기준

        # 저베타 = 양수 신호
        normalised = -(beta - 1.0)   # β=0.5 → +0.5, β=1.5 → -0.5
        return float(np.clip(normalised, -1.0, 1.0))


# ──────────────────────────────────────────────
# 팩터 결합기
# ──────────────────────────────────────────────

class FactorCombiner:
    """
    멀티팩터 결합 로직
    - 단순 가중 평균
    - 상관관계 디버시파이 가중
    - IC 가중 (신호 품질 기반)
    """

    def __init__(
        self,
        weights:         Optional[Dict[str, float]] = None,
        method:          str = "weighted",    # 'weighted' | 'ic_weighted' | 'equal'
        ic_window:       int = 63,
        corr_shrinkage:  float = 0.5,
    ) -> None:
        # 기본 가중치 (AQR 스타일)
        self.weights = weights or {
            FactorName.QMJ: 0.25,
            FactorName.HML: 0.25,
            FactorName.MOM: 0.25,
            FactorName.BAB: 0.15,
            FactorName.SMB: 0.10,
        }
        self.method         = method
        self.ic_window      = ic_window
        self.corr_shrinkage = corr_shrinkage

        # IC 이력 캐시 {factor_name: [ic_values]}
        self._ic_history: Dict[str, List[float]] = {f: [] for f in self.weights}

    def combine(
        self,
        scores: FactorScores,
        active_factors: Optional[List[str]] = None,
    ) -> float:
        """
        팩터 스코어 결합 → 최종 복합 점수 [-1, 1]
        """
        factors = active_factors or scores.available_factors()
        if not factors:
            return 0.0

        total_w = 0.0
        weighted_sum = 0.0

        for fname in factors:
            score = getattr(scores, fname)
            if score is None or np.isnan(score):
                continue

            w = self.weights.get(fname, 1.0 / len(factors))

            if self.method == "ic_weighted":
                ic_vals = self._ic_history.get(fname, [])
                if ic_vals:
                    ic_mean = np.mean(ic_vals[-self.ic_window:])
                    w = max(w * (1 + ic_mean), 0.01)  # IC > 0이면 가중치 부스트

            weighted_sum += score * w
            total_w      += w

        if total_w == 0:
            return 0.0

        combined = weighted_sum / total_w
        return float(np.clip(combined, -1.0, 1.0))

    def update_ic(self, factor_name: str, ic_value: float) -> None:
        """IC 이력 업데이트 (실시간 팩터 품질 추적)"""
        if factor_name in self._ic_history:
            self._ic_history[factor_name].append(ic_value)

    def get_ic_summary(self) -> pd.DataFrame:
        """팩터별 IC 통계 요약"""
        rows = []
        for fname, ic_list in self._ic_history.items():
            if ic_list:
                rows.append({
                    "factor":   fname,
                    "ic_mean":  round(np.mean(ic_list), 4),
                    "ic_std":   round(np.std(ic_list), 4),
                    "icir":     round(np.mean(ic_list) / (np.std(ic_list) + 1e-6), 4),
                    "n_obs":    len(ic_list),
                })
        return pd.DataFrame(rows)


# ──────────────────────────────────────────────
# 메인 전략 클래스
# ──────────────────────────────────────────────

class MultiFactorStrategy(BaseStrategy, SignalSmoothingMixin, PositionSizingMixin):
    """
    AQR 스타일 멀티팩터 전략

    지원 팩터
    ---------
    QMJ  : 품질 (수익성 + 안전성 + 성장성)
    HML  : 가치 (B/P, E/P, S/P)
    SMB  : 규모 (시가총액 역수)
    MOM  : 모멘텀 (12-1개월 수익률)
    BAB  : 베타 (저베타 선호)

    동작 흐름
    ---------
    1. 각 종목별 5개 팩터 스코어 계산
    2. 유니버스 내 크로스섹션 정규화 (Z-score)
    3. 팩터 가중 결합 → 복합 스코어
    4. 상위/하위 분위로 롱/숏 결정
    5. 변동성 스케일링으로 포지션 사이징

    입력 DataFrame 컬럼
    --------------------
    필수 : 'close' 또는 'adj_close'
    권장 : roe, roa, book_to_price, pe_ratio, market_cap, earnings_yield 등
    형식 : MultiIndex (ticker, date) 또는 Wide-format
    """

    STRATEGY_TYPE    = StrategyType.FACTOR
    REQUIRED_COLUMNS = ["close"]
    MIN_HISTORY      = 252

    DEFAULT_PARAMS: Dict[str, Any] = {
        # 팩터 활성화
        "active_factors":    ["qmj", "hml", "smb", "mom", "bab"],
        # 팩터 가중치 (None이면 균등)
        "factor_weights":    None,
        # 결합 방식
        "combine_method":    "weighted",   # 'weighted' | 'ic_weighted' | 'equal'
        # 포지션 결정
        "long_quantile":     0.30,
        "short_quantile":    0.30,
        # 팩터별 설정
        "mom_formation":     12,
        "mom_skip":           1,
        "bab_window":        252,
        # 크로스섹션 정규화
        "normalise_method":  "zscore",     # 'zscore' | 'rank'
        "winsorise_pct":     0.05,
        # 포지션 사이징
        "vol_target":        0.12,
        # 스무딩
        "smooth_span":       3,
        # 최소 유효 팩터 수
        "min_factors":       2,
    }

    def __init__(
        self,
        name:     str                      = "multi_factor",
        universe: Optional[List[str]]      = None,
        params:   Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        merged = {**self.DEFAULT_PARAMS, **(params or {})}
        super().__init__(name=name, universe=universe or [], params=merged, **kwargs)

        self.active_factors  = self.params["active_factors"]
        self.long_quantile   = self.params["long_quantile"]
        self.short_quantile  = self.params["short_quantile"]
        self.mom_formation   = self.params["mom_formation"]
        self.mom_skip        = self.params["mom_skip"]
        self.bab_window      = self.params["bab_window"]
        self.normalise_method = self.params["normalise_method"]
        self.winsorise_pct   = self.params["winsorise_pct"]
        self.vol_target      = self.params["vol_target"]
        self.smooth_span     = self.params["smooth_span"]
        self.min_factors     = self.params["min_factors"]

        # 팩터 계산기 & 결합기
        self.calc     = FactorCalculator()
        self.combiner = FactorCombiner(
            weights=self.params.get("factor_weights"),
            method=self.params["combine_method"],
        )

        # 캐시
        self._market_returns: Optional[pd.Series] = None
        self._universe_mcap:  Optional[pd.Series] = None

    # ══════════════════════════════════════════
    # 팩터 스코어 계산
    # ══════════════════════════════════════════

    def _compute_factor_scores(
        self,
        features: pd.DataFrame,
        ticker:   str,
    ) -> FactorScores:
        """단일 종목 모든 팩터 스코어 계산"""
        scores = FactorScores(ticker=ticker)

        if "qmj" in self.active_factors:
            scores.qmj = self.calc.compute_qmj(features, ticker)

        if "hml" in self.active_factors:
            scores.hml = self.calc.compute_hml(features, ticker)

        if "smb" in self.active_factors:
            scores.smb = self.calc.compute_smb(
                features, ticker, self._universe_mcap
            )

        if "mom" in self.active_factors:
            scores.mom = self.calc.compute_mom(
                features, ticker, self.mom_formation, self.mom_skip
            )

        if "bab" in self.active_factors:
            scores.bab = self.calc.compute_bab(
                features, ticker, self._market_returns, self.bab_window
            )

        return scores

    def _cross_section_normalise(
        self,
        scores_dict: Dict[str, FactorScores],
    ) -> Dict[str, FactorScores]:
        """
        유니버스 내 크로스섹션 팩터 정규화
        각 팩터를 유니버스 전체 기준으로 Z-score / 랭크 정규화
        """
        for fname in self.active_factors:
            raw_vals = {
                ticker: getattr(s, fname)
                for ticker, s in scores_dict.items()
                if getattr(s, fname) is not None
            }
            if len(raw_vals) < 3:
                continue

            series = pd.Series(raw_vals)

            # 윈저라이즈
            if self.winsorise_pct > 0:
                lo = series.quantile(self.winsorise_pct)
                hi = series.quantile(1 - self.winsorise_pct)
                series = series.clip(lo, hi)

            # 정규화
            if self.normalise_method == "zscore":
                mu, sd = series.mean(), series.std()
                normalised = ((series - mu) / (sd + 1e-9)).clip(-3, 3) / 3.0
            else:
                normalised = (series.rank(pct=True) * 2 - 1).clip(-1, 1)

            for ticker, val in normalised.items():
                setattr(scores_dict[ticker], fname, float(val))

        return scores_dict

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
        단일 종목 멀티팩터 신호
        (크로스섹션 컨텍스트 없이 절대 팩터 기준)
        """
        self.validate_features(features)
        if not self.check_min_history(features):
            return self._flat_signal("insufficient_history")

        scores = self._compute_factor_scores(features, ticker)
        n_avail = len(scores.available_factors())

        if n_avail < self.min_factors:
            return self._flat_signal(f"insufficient_factors({n_avail}<{self.min_factors})")

        composite = self.combiner.combine(scores)
        scores.composite = composite

        direction  = self._signal_to_direction(composite)
        confidence = min(0.3 + 0.5 * abs(composite) + 0.2 * (n_avail / 5.0), 1.0)

        # 변동성 스케일링
        price_col    = "adj_close" if "adj_close" in features.columns else "close"
        returns      = features[price_col].pct_change().dropna() if price_col in features.columns else pd.Series()
        rv           = self._realised_vol(returns, 21) if len(returns) > 21 else pd.Series([0.15])
        rv_val       = float(rv.iloc[-1]) if not rv.empty else 0.15
        sized        = self.volatility_scaled_size(composite, max(rv_val, 0.005), self.vol_target)

        return Signal(
            signal=self._normalise_signal(sized),
            confidence=self._clip_confidence(confidence),
            direction=direction,
            metadata={
                **{f"factor_{k}": (round(v, 4) if v is not None else None)
                   for k, v in scores.to_dict().items()},
                "n_factors":   n_avail,
                "realised_vol": round(rv_val, 4),
            },
        )

    def generate_portfolio_signals(
        self,
        features:  pd.DataFrame,
        universe:  Optional[List[str]] = None,
        **kwargs:  Any,
    ) -> PortfolioSignal:
        """
        포트폴리오 수준 멀티팩터 신호

        kwargs:
            market_returns (pd.Series): BAB 팩터용 시장 수익률
            universe_mcap  (pd.Series): SMB 팩터용 유니버스 시가총액
        """
        tickers = universe or self.universe
        if not tickers:
            raise ValueError("universe가 비어있습니다.")

        # 선택적 컨텍스트 주입
        self._market_returns = kwargs.get("market_returns", self._market_returns)
        self._universe_mcap  = kwargs.get("universe_mcap",  self._universe_mcap)

        # ── 데이터 준비 ──────────────────────
        features_dict = self._extract_ticker_features(features, tickers)

        # ── 팩터 스코어 계산 ─────────────────
        scores_dict: Dict[str, FactorScores] = {}
        for ticker in tickers:
            if ticker not in features_dict:
                continue
            scores_dict[ticker] = self._compute_factor_scores(features_dict[ticker], ticker)

        if not scores_dict:
            return PortfolioSignal(
                signals={t: self._flat_signal("no_features") for t in tickers},
                strategy_name=self.name,
            )

        # ── 크로스섹션 정규화 ────────────────
        scores_dict = self._cross_section_normalise(scores_dict)

        # ── 복합 스코어 결합 ─────────────────
        composite_scores: Dict[str, float] = {}
        for ticker, scores in scores_dict.items():
            n_avail = len(scores.available_factors())
            if n_avail < self.min_factors:
                continue
            composite = self.combiner.combine(scores)
            scores.composite = composite
            composite_scores[ticker] = composite

        if not composite_scores:
            return PortfolioSignal(
                signals={t: self._flat_signal("insufficient_factors") for t in tickers},
                strategy_name=self.name,
            )

        # ── 분위 기반 신호 생성 ──────────────
        comp_series   = pd.Series(composite_scores)
        long_thresh   = comp_series.quantile(1.0 - self.long_quantile)
        short_thresh  = comp_series.quantile(self.short_quantile)

        signals: Dict[str, Signal] = {}
        for ticker in tickers:
            if ticker not in composite_scores:
                signals[ticker] = self._flat_signal("no_composite_score")
                continue

            composite  = composite_scores[ticker]
            scores_obj = scores_dict[ticker]

            # 변동성 스케일링
            rv_val = 0.15
            if ticker in features_dict:
                price_col = "adj_close" if "adj_close" in features_dict[ticker].columns else "close"
                if price_col in features_dict[ticker].columns:
                    ret = features_dict[ticker][price_col].pct_change().dropna()
                    rv  = self._realised_vol(ret, 21)
                    if not rv.empty and not np.isnan(rv.iloc[-1]):
                        rv_val = float(rv.iloc[-1])

            if composite >= long_thresh:
                direction = Direction.LONG
                confidence = 0.5 + 0.5 * abs(composite)
            elif composite <= short_thresh:
                direction = Direction.SHORT
                confidence = 0.5 + 0.5 * abs(composite)
            else:
                signals[ticker] = Signal(
                    signal=0.0, confidence=0.2, direction=Direction.FLAT,
                    metadata={"composite": round(composite, 4), "zone": "middle",
                               **{f"factor_{k}": (round(v, 4) if v is not None else None)
                                  for k, v in scores_obj.to_dict().items()}},
                )
                continue

            sized = self.volatility_scaled_size(composite, max(rv_val, 0.005), self.vol_target)
            signals[ticker] = Signal(
                signal=self._normalise_signal(sized),
                confidence=self._clip_confidence(confidence),
                direction=direction,
                metadata={
                    "composite":    round(composite, 4),
                    "realised_vol": round(rv_val, 4),
                    **{f"factor_{k}": (round(v, 4) if v is not None else None)
                       for k, v in scores_obj.to_dict().items()},
                },
            )

        n_long  = sum(1 for s in signals.values() if s.direction == Direction.LONG)
        n_short = sum(1 for s in signals.values() if s.direction == Direction.SHORT)
        regime  = self._infer_regime(features)

        return PortfolioSignal(
            signals=signals,
            regime=regime,
            strategy_name=self.name,
            metadata={
                "n_long":          n_long,
                "n_short":         n_short,
                "n_flat":          len(tickers) - n_long - n_short,
                "active_factors":  self.active_factors,
                "combine_method":  self.params["combine_method"],
                "long_threshold":  round(long_thresh, 4),
                "short_threshold": round(short_thresh, 4),
            },
        )

    # ══════════════════════════════════════════
    # 분석 유틸리티
    # ══════════════════════════════════════════

    def compute_factor_matrix(
        self,
        features: pd.DataFrame,
        tickers:  List[str],
    ) -> pd.DataFrame:
        """
        유니버스 전체 팩터 스코어 행렬

        Returns
        -------
        DataFrame : index=ticker, columns=factor_names + composite
        """
        features_dict = self._extract_ticker_features(features, tickers)
        scores_dict   = {
            t: self._compute_factor_scores(features_dict[t], t)
            for t in tickers if t in features_dict
        }
        scores_dict = self._cross_section_normalise(scores_dict)

        rows = []
        for ticker, s in scores_dict.items():
            composite = self.combiner.combine(s)
            rows.append({
                "ticker": ticker, **s.to_dict(), "composite": round(composite, 4)
            })
        return pd.DataFrame(rows).set_index("ticker") if rows else pd.DataFrame()

    def factor_correlation(self, factor_matrix: pd.DataFrame) -> pd.DataFrame:
        """팩터 간 상관계수 행렬"""
        cols = [c for c in ["qmj", "hml", "smb", "mom", "bab"] if c in factor_matrix.columns]
        return factor_matrix[cols].corr()

    def get_ic_summary(self) -> pd.DataFrame:
        """팩터별 IC 통계"""
        return self.combiner.get_ic_summary()

    # ══════════════════════════════════════════
    # 내부 헬퍼
    # ══════════════════════════════════════════

    def _extract_ticker_features(
        self,
        features: pd.DataFrame,
        tickers:  List[str],
    ) -> Dict[str, pd.DataFrame]:
        """MultiIndex 또는 Wide-format에서 ticker별 feature DataFrame 추출"""
        result: Dict[str, pd.DataFrame] = {}

        if isinstance(features.index, pd.MultiIndex):
            idx_names    = features.index.names
            ticker_level = 0 if idx_names[0] != "date" else 1
            for ticker in tickers:
                try:
                    subset = features.xs(ticker, level=ticker_level)
                    result[ticker] = subset
                except KeyError:
                    pass
            return result

        # Wide-format: 단일 ticker가 columns인 경우
        price_col = "adj_close" if "adj_close" in features.columns else "close"
        if price_col in features.columns:
            # 모든 종목이 동일 feature를 공유 (단일 종목용)
            for ticker in tickers:
                result[ticker] = features
        else:
            # 컬럼 = ticker인 경우 (가격 전용 wide)
            for ticker in tickers:
                if ticker in features.columns:
                    result[ticker] = features[[ticker]].rename(columns={ticker: "close"})

        return result

    def _infer_regime(self, features: pd.DataFrame) -> MarketRegime:
        price_col = "adj_close" if "adj_close" in features.columns else "close"
        if price_col not in features.columns:
            return MarketRegime.UNKNOWN
        returns = features[price_col].pct_change().dropna()
        return self.detect_regime(returns)


# ──────────────────────────────────────────────
# 동작 테스트
# ──────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    np.random.seed(42)

    dates   = pd.date_range("2020-01-01", periods=600, freq="B")
    n       = len(dates)
    tickers = ["AAPL", "MSFT", "GOOG", "AMZN", "META", "NVDA", "JPM", "BAC"]

    # 더미 feature 데이터 생성 (재무 지표 포함)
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
        }, index=dates)
        df.index = pd.MultiIndex.from_product([[tk], dates], names=["ticker", "date"])
        all_frames.append(df)

    features = pd.concat(all_frames)

    strat = MultiFactorStrategy(
        name="multi_factor_test",
        universe=tickers,
        params={
            "active_factors": ["qmj", "hml", "smb", "mom", "bab"],
            "long_quantile":  0.25,
            "short_quantile": 0.25,
        },
    )

    port = strat.generate_portfolio_signals(features, universe=tickers)
    df   = port.to_dataframe()

    print("\n" + "=" * 70)
    print("MultiFactorStrategy 테스트 결과")
    print("=" * 70)
    cols_to_show = ["signal", "confidence", "direction", "composite",
                    "factor_qmj", "factor_hml", "factor_mom"]
    available_cols = [c for c in cols_to_show if c in df.columns]
    print(df[available_cols].to_string())
    print(f"\nMetadata: {port.metadata}")

    # 팩터 행렬
    fm = strat.compute_factor_matrix(features, tickers)
    print(f"\n[팩터 행렬]\n{fm.to_string()}")
    print(f"\n[팩터 상관관계]\n{strat.factor_correlation(fm).to_string()}")
PYEOF
ok "strategies/factor/multi_factor.py"

# ─────────────────────────────────────────────────────────────────────
log "생성 중: strategies/factor/factor_timing.py"
cat > 'strategies/factor/factor_timing.py' << 'PYEOF'
"""
strategies/factor/factor_timing.py

팩터 타이밍 (Factor Timing)
- 시장 체제(Regime) 감지: HMM + 규칙 기반 하이브리드
- 체제별 팩터 가중치 동적 조정
- 팩터 모멘텀 (최근 IC 기반 가중치 부스트)
- 매크로 변수 기반 체제 전환 신호
"""

from __future__ import annotations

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
PYEOF
ok "strategies/factor/factor_timing.py"

# ─────────────────────────────────────────────────────────────────────
log "생성 중: strategies/ml_based/__init__.py"
cat > 'strategies/ml_based/__init__.py' << 'PYEOF'
"""
strategies/ml_based/__init__.py
"""

from strategies.ml_based.lgbm_predictor import (
    LGBMPredictorStrategy,
    MLFeatureBuilder,
    PurgedKFold,
    LGBMModel,
    ModelResult,
)
from strategies.ml_based.ensemble_model import (
    EnsembleModelStrategy,
    StackingMetaLearner,
    DynamicModelWeighter,
    UncertaintyQuantifier,
    LGBMWrapper,
    XGBWrapper,
    RidgeWrapper,
)

__all__ = [
    # lgbm_predictor
    "LGBMPredictorStrategy",
    "MLFeatureBuilder",
    "PurgedKFold",
    "LGBMModel",
    "ModelResult",
    # ensemble_model
    "EnsembleModelStrategy",
    "StackingMetaLearner",
    "DynamicModelWeighter",
    "UncertaintyQuantifier",
    "LGBMWrapper",
    "XGBWrapper",
    "RidgeWrapper",
]
PYEOF
ok "strategies/ml_based/__init__.py"

# ─────────────────────────────────────────────────────────────────────
log "생성 중: strategies/ml_based/lgbm_predictor.py"
cat > 'strategies/ml_based/lgbm_predictor.py' << 'PYEOF'
"""
strategies/ml_based/lgbm_predictor.py

LightGBM 수익률 예측 전략
- 멀티 호라이즌 예측 (1D, 5D, 21D)
- Purged K-Fold 교차검증 (룩어헤드 바이어스 방지)
- SHAP 기반 피처 중요도 & 설명가능성
- Walk-Forward 재학습 스케줄
- 확률적 예측 → 신뢰도 자동 계산
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import RobustScaler

warnings.filterwarnings("ignore")

try:
    import lightgbm as lgb
    LGB_AVAILABLE = True
except ImportError:
    LGB_AVAILABLE = False
    lgb = None

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    shap = None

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


# ──────────────────────────────────────────────
# Purged K-Fold (시계열 룩어헤드 방지)
# ──────────────────────────────────────────────

class PurgedKFold:
    """
    금융 시계열용 Purged K-Fold 교차검증
    - 훈련/검증 사이 embargo 기간 설정 (룩어헤드 바이어스 제거)
    - López de Prado (2018) "Advances in Financial ML" 기반
    """

    def __init__(
        self,
        n_splits:    int = 5,
        embargo_pct: float = 0.02,   # 전체 데이터의 2%를 embargo
    ) -> None:
        self.n_splits    = n_splits
        self.embargo_pct = embargo_pct

    def split(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
    ):
        """
        Purged train/test 인덱스 생성

        Yields
        ------
        (train_idx, test_idx)
        """
        n         = len(X)
        fold_size = n // self.n_splits
        embargo   = int(n * self.embargo_pct)

        for fold in range(self.n_splits):
            test_start = fold * fold_size
            test_end   = test_start + fold_size if fold < self.n_splits - 1 else n

            # Embargo: test 직전 구간 훈련에서 제외
            purge_start = max(0, test_start - embargo)
            # 훈련: test 이전 (embargo 제외) + test 이후
            train_before = list(range(0, purge_start))
            train_after  = list(range(test_end, n))
            train_idx    = train_before + train_after
            test_idx     = list(range(test_start, test_end))

            if len(train_idx) < 30 or len(test_idx) < 5:
                continue

            yield np.array(train_idx), np.array(test_idx)


# ──────────────────────────────────────────────
# 피처 엔지니어링 (ML 입력용)
# ──────────────────────────────────────────────

class MLFeatureBuilder:
    """
    feature_engineering 모듈 출력을 ML 입력으로 변환
    - 시계열 래깅
    - 수익률 / 변화율 변환
    - 상호작용 피처
    - 결측치 처리
    """

    # 기술적 지표 피처 (feature_engineering 출력 컬럼명 기준)
    PRICE_FEATURES = [
        "close", "open", "high", "low", "volume",
        "adj_close",
    ]
    RETURN_FEATURES = [
        "returns", "log_returns",
        "returns_5d", "returns_21d", "returns_63d",
    ]
    TECHNICAL_FEATURES = [
        "rsi_14", "macd", "macd_signal", "macd_hist",
        "bb_upper", "bb_lower", "bb_width", "bb_pct",
        "atr_14", "adx_14", "cci_20",
        "sma_20", "sma_50", "sma_200",
        "ema_12", "ema_26",
        "volume_ratio", "obv",
    ]
    FACTOR_FEATURES = [
        "momentum_1m", "momentum_3m", "momentum_6m", "momentum_12m",
        "volatility_21d", "volatility_63d",
        "beta_252d", "alpha_252d",
        "roe", "roa", "book_to_price", "earnings_yield",
        "debt_to_equity", "current_ratio",
    ]
    MACRO_FEATURES = [
        "vix", "yield_spread", "credit_spread",
        "market_returns", "risk_free_rate",
    ]

    def __init__(
        self,
        lag_periods:       List[int] = [1, 2, 3, 5, 10, 21],
        use_interactions:  bool      = True,
        scale:             bool      = True,
    ) -> None:
        self.lag_periods      = lag_periods
        self.use_interactions = use_interactions
        self.scale            = scale
        self._scaler          = RobustScaler() if scale else None
        self._feature_cols:   List[str] = []

    def build_features(
        self,
        features: pd.DataFrame,
        target_col: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, List[str]]:
        """
        ML 입력 피처 행렬 구성

        Parameters
        ----------
        features   : feature_engineering 출력 DataFrame
        target_col : 타겟 컬럼명 (제외용)

        Returns
        -------
        (X, feature_names)
        """
        df = features.copy()

        # ── 사용 가능한 컬럼 선별 ────────────
        available = [
            c for c in (
                self.RETURN_FEATURES +
                self.TECHNICAL_FEATURES +
                self.FACTOR_FEATURES +
                self.MACRO_FEATURES
            )
            if c in df.columns and c != target_col
        ]

        if not available:
            # 폴백: 수치형 컬럼 전체 사용
            available = [
                c for c in df.select_dtypes(include=[np.number]).columns
                if c != target_col and "target" not in c.lower()
            ]

        df_feat = df[available].copy()

        # ── 래그 피처 생성 ────────────────────
        lag_cols = []
        for col in available[:15]:  # 상위 15개 컬럼만 래깅 (차원 폭발 방지)
            for lag in self.lag_periods:
                lag_col = f"{col}_lag{lag}"
                df_feat[lag_col] = df_feat[col].shift(lag)
                lag_cols.append(lag_col)

        # ── 롤링 통계 피처 ────────────────────
        if "returns" in df.columns:
            for w in [5, 21, 63]:
                df_feat[f"ret_mean_{w}"] = df["returns"].rolling(w).mean()
                df_feat[f"ret_std_{w}"]  = df["returns"].rolling(w).std()
                df_feat[f"ret_skew_{w}"] = df["returns"].rolling(w).skew()

        # ── 상호작용 피처 (선택) ─────────────
        if self.use_interactions:
            if "momentum_1m" in df.columns and "volatility_21d" in df.columns:
                df_feat["mom_vol_ratio"] = df["momentum_1m"] / (df["volatility_21d"] + 1e-8)
            if "rsi_14" in df.columns and "volume_ratio" in df.columns:
                df_feat["rsi_vol_interact"] = df["rsi_14"] * df["volume_ratio"]

        # ── 결측치 처리 ───────────────────────
        df_feat = df_feat.ffill().bfill()
        df_feat = df_feat.replace([np.inf, -np.inf], np.nan)
        df_feat = df_feat.fillna(0)

        feature_names = [c for c in df_feat.columns]
        self._feature_cols = feature_names

        return df_feat, feature_names

    def build_target(
        self,
        prices:     pd.Series,
        horizon:    int   = 5,
        method:     str   = "return",   # 'return' | 'sign' | 'quantile'
        n_quantiles: int  = 3,
    ) -> pd.Series:
        """
        예측 타겟 생성

        Parameters
        ----------
        prices    : 가격 시계열
        horizon   : 예측 호라이즌 (거래일)
        method    : 타겟 유형
        n_quantiles: 'quantile' 방식일 때 분위 수

        Returns
        -------
        pd.Series : 타겟 값
        """
        fwd_ret = prices.pct_change(horizon).shift(-horizon)

        if method == "return":
            return fwd_ret
        elif method == "sign":
            return np.sign(fwd_ret)
        elif method == "quantile":
            return pd.qcut(
                fwd_ret.dropna(), q=n_quantiles, labels=False, duplicates="drop"
            ).reindex(fwd_ret.index)
        else:
            raise ValueError(f"알 수 없는 method: {method}")

    def fit_scaler(self, X: pd.DataFrame) -> "MLFeatureBuilder":
        if self._scaler is not None:
            self._scaler.fit(X.values)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if self._scaler is not None:
            return self._scaler.transform(X.values)
        return X.values


# ──────────────────────────────────────────────
# LightGBM 모델 래퍼
# ──────────────────────────────────────────────

@dataclass
class ModelResult:
    """단일 호라이즌 모델 학습 결과"""
    horizon:        int
    model:          Any                       # lgb.Booster
    feature_names:  List[str]
    val_scores:     List[float]               # Purged CV 검증 점수
    oos_ic:         float                     # Out-of-sample IC
    feature_importance: Dict[str, float]
    threshold_up:   float = 0.0               # 매수 임계값
    threshold_dn:   float = 0.0               # 매도 임계값


class LGBMModel:
    """LightGBM 단일 모델 래퍼"""

    DEFAULT_PARAMS = {
        "objective":        "regression",
        "metric":           "rmse",
        "boosting_type":    "gbdt",
        "num_leaves":       31,
        "learning_rate":    0.05,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq":     5,
        "min_child_samples": 20,
        "lambda_l1":        0.1,
        "lambda_l2":        0.1,
        "verbose":          -1,
        "n_jobs":           -1,
    }

    def __init__(
        self,
        params:     Optional[Dict[str, Any]] = None,
        n_estimators: int = 200,
        early_stopping: int = 30,
    ) -> None:
        if not LGB_AVAILABLE:
            raise ImportError("lightgbm을 설치하세요: pip install lightgbm")
        self.params          = {**self.DEFAULT_PARAMS, **(params or {})}
        self.n_estimators    = n_estimators
        self.early_stopping  = early_stopping
        self._booster        = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val:   Optional[np.ndarray] = None,
        y_val:   Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None,
    ) -> "LGBMModel":
        train_data = lgb.Dataset(X_train, label=y_train, feature_name=feature_names)
        callbacks  = [lgb.log_evaluation(period=-1)]

        if X_val is not None and y_val is not None:
            val_data  = lgb.Dataset(X_val, label=y_val, reference=train_data)
            callbacks.append(lgb.early_stopping(self.early_stopping, verbose=False))
            self._booster = lgb.train(
                self.params,
                train_data,
                num_boost_round=self.n_estimators,
                valid_sets=[val_data],
                callbacks=callbacks,
            )
        else:
            self._booster = lgb.train(
                self.params,
                train_data,
                num_boost_round=self.n_estimators,
                callbacks=callbacks,
            )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self._booster is None:
            raise RuntimeError("fit()을 먼저 호출하세요.")
        return self._booster.predict(X)

    def feature_importance(self, importance_type: str = "gain") -> np.ndarray:
        if self._booster is None:
            return np.array([])
        return self._booster.feature_importance(importance_type=importance_type)


# ──────────────────────────────────────────────
# 메인 전략 클래스
# ──────────────────────────────────────────────

class LGBMPredictorStrategy(BaseStrategy, SignalSmoothingMixin, PositionSizingMixin):
    """
    LightGBM 수익률 예측 전략

    동작 흐름
    ---------
    1. MLFeatureBuilder로 feature_engineering 출력 → ML 입력 변환
    2. PurgedKFold로 시계열 안전한 교차검증
    3. 멀티 호라이즌 (1D/5D/21D) 모델 독립 학습
    4. 예측값 → 호라이즌 가중 앙상블 → 최종 신호
    5. SHAP 값 기반 신뢰도 계산
    6. Walk-Forward 재학습 스케줄

    입력 DataFrame 컬럼
    --------------------
    필수  : 'close'
    권장  : feature_engineering 모듈 전체 출력
    형식  : 단일 DatetimeIndex (종목별 별도 호출) 또는 MultiIndex
    """

    STRATEGY_TYPE    = StrategyType.ML_BASED
    REQUIRED_COLUMNS = ["close"]
    MIN_HISTORY      = 504   # 최소 2년 (학습 + 검증)

    DEFAULT_PARAMS: Dict[str, Any] = {
        # 예측 호라이즌 (거래일)
        "horizons":          [1, 5, 21],
        # 호라이즌 가중치 (예측 신호 결합용)
        "horizon_weights":   [0.20, 0.50, 0.30],
        # 타겟 유형
        "target_method":     "return",   # 'return' | 'sign' | 'quantile'
        # 학습/검증 분할
        "train_ratio":       0.70,
        "purged_folds":      5,
        "embargo_pct":       0.02,
        # LightGBM 하이퍼파라미터
        "lgbm_params": {
            "num_leaves":     63,
            "learning_rate":  0.03,
            "n_estimators":   300,
            "feature_fraction": 0.7,
            "bagging_fraction": 0.7,
        },
        # 피처 빌더
        "lag_periods":       [1, 2, 3, 5, 10, 21],
        "use_interactions":  True,
        # Walk-Forward 재학습
        "refit_interval":    63,         # 거래일
        "min_train_size":    252,
        # 신호 생성
        "signal_threshold":  0.0,        # 절댓값 이하 FLAT
        "vol_target":        0.12,
        # SHAP 분석
        "compute_shap":      False,      # 느릴 수 있으므로 기본 비활성
        # 스무딩
        "smooth_span":       3,
    }

    def __init__(
        self,
        name:     str                      = "lgbm_predictor",
        universe: Optional[List[str]]      = None,
        params:   Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        merged = {**self.DEFAULT_PARAMS, **(params or {})}
        # lgbm_params를 DEFAULT에서 병합
        if params and "lgbm_params" in params:
            merged["lgbm_params"] = {
                **self.DEFAULT_PARAMS["lgbm_params"],
                **params["lgbm_params"],
            }
        super().__init__(name=name, universe=universe or [], params=merged, **kwargs)

        self.horizons         = self.params["horizons"]
        self.horizon_weights  = self.params["horizon_weights"]
        self.target_method    = self.params["target_method"]
        self.train_ratio      = self.params["train_ratio"]
        self.refit_interval   = self.params["refit_interval"]
        self.min_train_size   = self.params["min_train_size"]
        self.vol_target       = self.params["vol_target"]
        self.compute_shap     = self.params["compute_shap"]
        self.smooth_span      = self.params["smooth_span"]

        # 모듈 초기화
        self.feature_builder = MLFeatureBuilder(
            lag_periods=self.params["lag_periods"],
            use_interactions=self.params["use_interactions"],
        )
        self.cv = PurgedKFold(
            n_splits=self.params["purged_folds"],
            embargo_pct=self.params["embargo_pct"],
        )

        # 모델 저장소 {ticker: {horizon: ModelResult}}
        self._models:         Dict[str, Dict[int, ModelResult]] = {}
        self._shap_values:    Dict[str, np.ndarray]             = {}
        self._last_preds:     Dict[str, Dict[int, float]]       = {}
        self._days_since_fit: Dict[str, int]                    = {}
        self._fit_history:    Dict[str, List[Dict]]             = {}

    # ══════════════════════════════════════════
    # 학습
    # ══════════════════════════════════════════

    def fit(
        self,
        features: pd.DataFrame,
        ticker:   str = "__all__",
        **kwargs: Any,
    ) -> "LGBMPredictorStrategy":
        """
        단일 종목 또는 전체 유니버스 모델 학습

        Parameters
        ----------
        features : feature_engineering 출력 DataFrame
        ticker   : 종목 코드 ('__all__'이면 유니버스 전체)
        """
        if not LGB_AVAILABLE:
            self.logger.error("lightgbm 미설치 - pip install lightgbm")
            return self

        if ticker == "__all__":
            tickers = self.universe or [ticker]
            features_dict = self._extract_ticker_features(features, tickers)
            for tk, feat_df in features_dict.items():
                self._fit_single(feat_df, tk)
        else:
            feat_df = self._get_ticker_features(features, ticker)
            if feat_df is not None:
                self._fit_single(feat_df, ticker)

        self._is_fitted = True
        return self

    def _fit_single(
        self,
        features: pd.DataFrame,
        ticker:   str,
    ) -> None:
        """단일 종목 멀티 호라이즌 모델 학습"""
        self.logger.info("[%s] 학습 시작: %s (%d rows)", self.name, ticker, len(features))

        if len(features) < self.min_train_size:
            self.logger.warning("[%s] 데이터 부족: %s (%d < %d)", self.name, ticker, len(features), self.min_train_size)
            return

        price_col  = "adj_close" if "adj_close" in features.columns else "close"
        prices     = features[price_col].dropna()

        # ── 피처 행렬 구성 ────────────────────
        X_df, feat_names = self.feature_builder.build_features(features)

        self._models[ticker]         = {}
        self._days_since_fit[ticker] = 0

        for horizon in self.horizons:
            y = self.feature_builder.build_target(prices, horizon, self.target_method)

            # 유효 인덱스 (X와 y 모두 유효한 구간)
            valid_idx = X_df.index.intersection(y.dropna().index)
            if len(valid_idx) < self.min_train_size:
                continue

            X_valid = X_df.loc[valid_idx]
            y_valid = y.loc[valid_idx]

            # 스케일러 학습
            train_end   = int(len(X_valid) * self.train_ratio)
            X_train_raw = X_valid.iloc[:train_end]
            self.feature_builder.fit_scaler(X_train_raw)
            X_scaled    = self.feature_builder.transform(X_valid)
            y_arr       = y_valid.values.astype(np.float32)

            # ── Purged K-Fold CV ───────────────
            val_scores: List[float] = []
            oof_preds = np.full(len(y_arr), np.nan)

            for train_idx, val_idx in self.cv.split(X_valid):
                if len(train_idx) < 30:
                    continue
                model_cv = LGBMModel(
                    params={
                        **self.DEFAULT_PARAMS["lgbm_params"],
                        **self.params.get("lgbm_params", {}),
                    },
                    n_estimators=self.params["lgbm_params"].get("n_estimators", 200),
                    early_stopping=20,
                )
                try:
                    model_cv.fit(
                        X_scaled[train_idx], y_arr[train_idx],
                        X_scaled[val_idx],   y_arr[val_idx],
                        feature_names=feat_names,
                    )
                    val_pred = model_cv.predict(X_scaled[val_idx])
                    oof_preds[val_idx] = val_pred

                    # IC 계산
                    ic, _ = stats_spearmanr(y_arr[val_idx], val_pred)
                    if not np.isnan(ic):
                        val_scores.append(float(ic))
                except Exception as e:
                    self.logger.debug("[%s] CV fold 실패 (%s): %s", self.name, ticker, e)

            # ── 전체 데이터 최종 모델 학습 ────────
            final_model = LGBMModel(
                params={**self.DEFAULT_PARAMS["lgbm_params"],
                        **self.params.get("lgbm_params", {})},
                n_estimators=self.params["lgbm_params"].get("n_estimators", 200),
            )
            try:
                final_model.fit(
                    X_scaled, y_arr,
                    feature_names=feat_names,
                )
            except Exception as e:
                self.logger.error("[%s] 최종 모델 학습 실패 (%s, h=%d): %s", self.name, ticker, horizon, e)
                continue

            # ── OOS IC ───────────────────────────
            valid_oof  = ~np.isnan(oof_preds)
            oos_ic     = 0.0
            if valid_oof.sum() > 10:
                ic, _  = stats_spearmanr(y_arr[valid_oof], oof_preds[valid_oof])
                oos_ic = float(ic) if not np.isnan(ic) else 0.0

            # ── 피처 중요도 ───────────────────────
            imp_vals = final_model.feature_importance("gain")
            imp_dict = {
                feat_names[i]: float(imp_vals[i])
                for i in range(min(len(feat_names), len(imp_vals)))
            } if len(imp_vals) > 0 else {}

            # ── 임계값 계산 ───────────────────────
            oof_clean = oof_preds[valid_oof]
            thresh_up = float(np.percentile(oof_clean, 70)) if len(oof_clean) > 10 else 0.0
            thresh_dn = float(np.percentile(oof_clean, 30)) if len(oof_clean) > 10 else 0.0

            self._models[ticker][horizon] = ModelResult(
                horizon=horizon,
                model=final_model,
                feature_names=feat_names,
                val_scores=val_scores,
                oos_ic=oos_ic,
                feature_importance=imp_dict,
                threshold_up=thresh_up,
                threshold_dn=thresh_dn,
            )

            mean_ic = float(np.mean(val_scores)) if val_scores else 0.0
            self.logger.info(
                "[%s] 학습 완료 (%s, h=%dd) | CV IC=%.3f | OOS IC=%.3f",
                self.name, ticker, horizon, mean_ic, oos_ic,
            )

        # 학습 이력 기록
        self._fit_history.setdefault(ticker, []).append({
            "timestamp":  pd.Timestamp.utcnow().isoformat(),
            "n_rows":     len(features),
            "horizons":   self.horizons,
        })

    # ══════════════════════════════════════════
    # 예측 & 신호 생성
    # ══════════════════════════════════════════

    def _predict_ticker(
        self,
        features: pd.DataFrame,
        ticker:   str,
    ) -> Dict[int, float]:
        """단일 종목 멀티 호라이즌 예측"""
        if ticker not in self._models or not self._models[ticker]:
            return {}

        X_df, _ = self.feature_builder.build_features(features)
        X_last  = X_df.iloc[[-1]]   # 최신 행만

        try:
            X_scaled = self.feature_builder.transform(X_last)
        except Exception:
            return {}

        preds: Dict[int, float] = {}
        for horizon, model_result in self._models[ticker].items():
            try:
                pred = float(model_result.model.predict(X_scaled)[0])
                preds[horizon] = pred
            except Exception as e:
                self.logger.debug("[%s] 예측 실패 (%s, h=%d): %s", self.name, ticker, horizon, e)

        self._last_preds[ticker] = preds
        return preds

    def _preds_to_signal(
        self,
        preds:    Dict[int, float],
        ticker:   str,
    ) -> Signal:
        """멀티 호라이즌 예측 → 단일 신호"""
        if not preds:
            return self._flat_signal("no_predictions")

        # 가중 평균 예측
        weights   = {h: w for h, w in zip(self.horizons, self.horizon_weights)}
        total_w   = 0.0
        weighted  = 0.0

        for horizon, pred in preds.items():
            w       = weights.get(horizon, 1.0 / len(self.horizons))
            weighted += pred * w
            total_w  += w

        if total_w == 0:
            return self._flat_signal("zero_weights")

        combined_pred = weighted / total_w

        # 신호 정규화
        raw_signal  = float(np.clip(combined_pred / 0.02, -1.0, 1.0))  # 2% 수익률 기준

        # 신뢰도: OOS IC 평균 + 호라이즌 일관성
        oos_ics    = []
        thresholds = []
        for horizon, pred in preds.items():
            mr = self._models.get(ticker, {}).get(horizon)
            if mr:
                oos_ics.append(mr.oos_ic)
                if pred > mr.threshold_up:
                    thresholds.append(1)
                elif pred < mr.threshold_dn:
                    thresholds.append(-1)
                else:
                    thresholds.append(0)

        mean_ic        = float(np.mean(oos_ics)) if oos_ics else 0.0
        consistency    = abs(np.mean(thresholds)) if thresholds else 0.0
        confidence     = float(np.clip(
            0.3 + 0.4 * max(mean_ic, 0) + 0.3 * consistency, 0.0, 1.0
        ))

        direction = self._signal_to_direction(raw_signal)

        return Signal(
            signal=raw_signal,
            confidence=self._clip_confidence(confidence),
            direction=direction,
            metadata={
                "combined_pred": round(combined_pred, 6),
                "raw_signal":    round(raw_signal, 4),
                "mean_oos_ic":   round(mean_ic, 4),
                "consistency":   round(consistency, 4),
                **{f"pred_h{h}": round(v, 6) for h, v in preds.items()},
            },
        )

    # ══════════════════════════════════════════
    # BaseStrategy 구현
    # ══════════════════════════════════════════

    def generate_signal(
        self,
        features: pd.DataFrame,
        ticker:   str,
        **kwargs: Any,
    ) -> Signal:
        """단일 종목 LightGBM 신호"""
        self.validate_features(features)

        if not self._is_fitted or ticker not in self._models:
            # 자동 학습 시도
            if len(features) >= self.min_train_size:
                self.logger.info("[%s] 자동 학습 시작: %s", self.name, ticker)
                self._fit_single(features, ticker)
            else:
                return self._flat_signal("not_fitted_insufficient_data")

        # 재학습 체크
        days = self._days_since_fit.get(ticker, 0)
        if days >= self.refit_interval and len(features) >= self.min_train_size:
            self.logger.info("[%s] Walk-Forward 재학습: %s", self.name, ticker)
            self._fit_single(features, ticker)

        self._days_since_fit[ticker] = self._days_since_fit.get(ticker, 0) + 1

        # 예측
        preds = self._predict_ticker(features, ticker)
        sig   = self._preds_to_signal(preds, ticker)

        # 변동성 스케일링
        price_col = "adj_close" if "adj_close" in features.columns else "close"
        if price_col in features.columns:
            returns = features[price_col].pct_change().dropna()
            rv      = self._realised_vol(returns, 21)
            rv_val  = float(rv.iloc[-1]) if not rv.empty and not np.isnan(rv.iloc[-1]) else 0.15
        else:
            rv_val  = 0.15

        sized = self.volatility_scaled_size(sig.signal, max(rv_val, 0.005), self.vol_target)

        return Signal(
            signal=self._normalise_signal(sized),
            confidence=sig.confidence,
            direction=sig.direction,
            metadata={**sig.metadata, "realised_vol": round(rv_val, 4)},
        )

    def generate_portfolio_signals(
        self,
        features:  pd.DataFrame,
        universe:  Optional[List[str]] = None,
        **kwargs:  Any,
    ) -> PortfolioSignal:
        """포트폴리오 수준 LightGBM 신호"""
        tickers = universe or self.universe
        if not tickers:
            raise ValueError("universe가 비어있습니다.")

        if not self._is_fitted:
            self.logger.info("[%s] 포트폴리오 일괄 학습 시작...", self.name)
            self.fit(features, ticker="__all__")

        features_dict = self._extract_ticker_features(features, tickers)
        signals: Dict[str, Signal] = {}

        for ticker in tickers:
            feat_df = features_dict.get(ticker)
            if feat_df is None:
                signals[ticker] = self._flat_signal("no_features")
                continue
            try:
                signals[ticker] = self.generate_signal(feat_df, ticker)
            except Exception as e:
                self.logger.error("[%s] 신호 생성 실패 (%s): %s", self.name, ticker, e)
                signals[ticker] = self._flat_signal(str(e))

        n_long  = sum(1 for s in signals.values() if s.direction == Direction.LONG)
        n_short = sum(1 for s in signals.values() if s.direction == Direction.SHORT)

        return PortfolioSignal(
            signals=signals,
            strategy_name=self.name,
            metadata={
                "n_long":       n_long,
                "n_short":      n_short,
                "n_fitted":     len(self._models),
                "horizons":     self.horizons,
                "refit_interval": self.refit_interval,
            },
        )

    # ══════════════════════════════════════════
    # SHAP 분석
    # ══════════════════════════════════════════

    def compute_shap(
        self,
        features: pd.DataFrame,
        ticker:   str,
        horizon:  int = 5,
        n_samples: int = 100,
    ) -> Optional[pd.DataFrame]:
        """
        SHAP 값 계산 (피처 기여도 분석)

        Returns
        -------
        DataFrame : feature → shap_value (최신 예측 기준)
        """
        if not SHAP_AVAILABLE:
            self.logger.warning("shap 미설치 - pip install shap")
            return None

        if ticker not in self._models or horizon not in self._models[ticker]:
            return None

        model_result = self._models[ticker][horizon]
        X_df, _      = self.feature_builder.build_features(features)
        X_sample     = X_df.iloc[-min(n_samples, len(X_df)):]
        X_scaled     = self.feature_builder.transform(X_sample)

        try:
            explainer   = shap.TreeExplainer(model_result.model._booster)
            shap_vals   = explainer.shap_values(X_scaled)
            last_shap   = shap_vals[-1]
            return pd.Series(
                last_shap,
                index=model_result.feature_names[:len(last_shap)],
                name=f"shap_{ticker}_h{horizon}",
            ).sort_values(key=abs, ascending=False).to_frame()
        except Exception as e:
            self.logger.warning("[%s] SHAP 계산 실패: %s", self.name, e)
            return None

    # ══════════════════════════════════════════
    # 모델 분석 유틸리티
    # ══════════════════════════════════════════

    def get_model_summary(self) -> pd.DataFrame:
        """전체 모델 성능 요약"""
        rows = []
        for ticker, horizon_models in self._models.items():
            for horizon, mr in horizon_models.items():
                rows.append({
                    "ticker":      ticker,
                    "horizon":     horizon,
                    "oos_ic":      round(mr.oos_ic, 4),
                    "cv_ic_mean":  round(np.mean(mr.val_scores), 4) if mr.val_scores else np.nan,
                    "cv_ic_std":   round(np.std(mr.val_scores), 4) if mr.val_scores else np.nan,
                    "n_features":  len(mr.feature_names),
                })
        return pd.DataFrame(rows).sort_values(["ticker", "horizon"]) if rows else pd.DataFrame()

    def get_feature_importance(
        self,
        ticker:  str,
        horizon: int = 5,
        top_n:   int = 20,
    ) -> pd.DataFrame:
        """피처 중요도 Top-N"""
        if ticker not in self._models or horizon not in self._models[ticker]:
            return pd.DataFrame()
        imp = self._models[ticker][horizon].feature_importance
        s   = pd.Series(imp).sort_values(ascending=False).head(top_n)
        return s.to_frame("importance")

    # ══════════════════════════════════════════
    # 내부 헬퍼
    # ══════════════════════════════════════════

    def _extract_ticker_features(
        self,
        features: pd.DataFrame,
        tickers:  List[str],
    ) -> Dict[str, pd.DataFrame]:
        result: Dict[str, pd.DataFrame] = {}
        if isinstance(features.index, pd.MultiIndex):
            idx_names    = features.index.names
            ticker_level = 0 if idx_names[0] != "date" else 1
            for ticker in tickers:
                try:
                    result[ticker] = features.xs(ticker, level=ticker_level)
                except KeyError:
                    pass
            return result
        for ticker in tickers:
            result[ticker] = features
        return result

    def _get_ticker_features(
        self,
        features: pd.DataFrame,
        ticker:   str,
    ) -> Optional[pd.DataFrame]:
        if isinstance(features.index, pd.MultiIndex):
            try:
                idx_names    = features.index.names
                ticker_level = 0 if idx_names[0] != "date" else 1
                return features.xs(ticker, level=ticker_level)
            except KeyError:
                return None
        return features


# scipy.stats 임포트 (순환 참조 방지)
from scipy.stats import spearmanr as stats_spearmanr


# ──────────────────────────────────────────────
# 동작 테스트
# ──────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    np.random.seed(42)

    if not LGB_AVAILABLE:
        print("lightgbm 미설치. pip install lightgbm 후 실행하세요.")
    else:
        dates  = pd.date_range("2018-01-01", periods=750, freq="B")
        n      = len(dates)

        # 실제 feature_engineering 출력을 모방한 더미 데이터
        df = pd.DataFrame({
            "close":          np.cumprod(1 + np.random.randn(n) * 0.01 + 0.0003) * 100,
            "returns":        np.random.randn(n) * 0.01,
            "returns_5d":     np.random.randn(n) * 0.02,
            "rsi_14":         np.random.uniform(20, 80, n),
            "macd":           np.random.randn(n) * 0.5,
            "bb_width":       np.random.uniform(0.01, 0.05, n),
            "volume_ratio":   np.random.uniform(0.5, 2.0, n),
            "momentum_1m":    np.random.randn(n) * 0.03,
            "momentum_3m":    np.random.randn(n) * 0.05,
            "volatility_21d": np.random.uniform(0.1, 0.3, n),
            "roe":            np.random.uniform(0.05, 0.25, n),
            "book_to_price":  np.random.uniform(0.1, 2.0, n),
        }, index=dates)

        strat = LGBMPredictorStrategy(
            name="lgbm_test",
            universe=["AAPL"],
            params={
                "horizons":     [1, 5, 21],
                "purged_folds": 3,
                "lgbm_params":  {"n_estimators": 100, "num_leaves": 15},
            },
        )

        strat._fit_single(df, "AAPL")
        sig = strat.generate_signal(df, "AAPL")

        print("\n" + "=" * 60)
        print("LGBMPredictorStrategy 테스트 결과")
        print("=" * 60)
        print(f"신호: {sig}")
        print(f"메타데이터: {sig.metadata}")

        print("\n[모델 성능 요약]")
        print(strat.get_model_summary().to_string(index=False))

        print("\n[피처 중요도 Top-10 (horizon=5)]")
        print(strat.get_feature_importance("AAPL", horizon=5, top_n=10).to_string())
PYEOF
ok "strategies/ml_based/lgbm_predictor.py"

# ─────────────────────────────────────────────────────────────────────
log "생성 중: strategies/ml_based/ensemble_model.py"
cat > 'strategies/ml_based/ensemble_model.py' << 'PYEOF'
"""
strategies/ml_based/ensemble_model.py

앙상블 메타모델 전략
- Stacking: LightGBM + XGBoost + Ridge 기반 메타 러너
- 다양한 베이스 모델 결합 (예측 다양성 확보)
- 동적 모델 가중치 (최근 성과 기반 갱신)
- 불확실성 정량화 (예측 분산 → 신뢰도)
- 온라인 학습 지원 (스트리밍 업데이트)
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Type

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.preprocessing import RobustScaler
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

try:
    import lightgbm as lgb
    LGB_AVAILABLE = True
except ImportError:
    LGB_AVAILABLE = False

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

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
from strategies.ml_based.lgbm_predictor import (
    MLFeatureBuilder,
    PurgedKFold,
    LGBMModel,
)

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# 베이스 모델 래퍼 인터페이스
# ──────────────────────────────────────────────

class BaseModelWrapper:
    """베이스 모델 공통 인터페이스"""

    name: str = "base"

    def fit(self, X: np.ndarray, y: np.ndarray, **kw) -> "BaseModelWrapper":
        raise NotImplementedError

    def predict(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def is_available(self) -> bool:
        return True


class LGBMWrapper(BaseModelWrapper):
    name = "lgbm"

    def __init__(self, params: Optional[Dict] = None) -> None:
        self.params  = params or {}
        self._model: Optional[LGBMModel] = None

    def is_available(self) -> bool:
        return LGB_AVAILABLE

    def fit(self, X, y, X_val=None, y_val=None, feature_names=None, **kw) -> "LGBMWrapper":
        if not LGB_AVAILABLE:
            return self
        self._model = LGBMModel(params=self.params, n_estimators=self.params.get("n_estimators", 200))
        self._model.fit(X, y, X_val, y_val, feature_names=feature_names)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self._model is None:
            return np.zeros(len(X))
        return self._model.predict(X)


class XGBWrapper(BaseModelWrapper):
    name = "xgb"

    def __init__(self, params: Optional[Dict] = None) -> None:
        self.params  = params or {}
        self._model  = None

    def is_available(self) -> bool:
        return XGB_AVAILABLE

    def fit(self, X, y, X_val=None, y_val=None, **kw) -> "XGBWrapper":
        if not XGB_AVAILABLE:
            return self
        import xgboost as xgb_lib
        dtrain = xgb_lib.DMatrix(X, label=y)
        p      = {
            "objective":     "reg:squarederror",
            "max_depth":     4,
            "learning_rate": 0.05,
            "subsample":     0.8,
            "colsample_bytree": 0.8,
            "verbosity":     0,
            **self.params,
        }
        n_rounds = self.params.pop("n_estimators", 200)
        evals    = [(dtrain, "train")]
        if X_val is not None and y_val is not None:
            dval  = xgb_lib.DMatrix(X_val, label=y_val)
            evals = [(dtrain, "train"), (dval, "val")]

        self._model = xgb_lib.train(
            p, dtrain, num_boost_round=n_rounds,
            evals=evals,
            verbose_eval=False,
            early_stopping_rounds=20 if X_val is not None else None,
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self._model is None:
            return np.zeros(len(X))
        import xgboost as xgb_lib
        return self._model.predict(xgb_lib.DMatrix(X))


class RidgeWrapper(BaseModelWrapper):
    name = "ridge"

    def __init__(self, alphas: Optional[List[float]] = None) -> None:
        self.alphas  = alphas or [0.01, 0.1, 1.0, 10.0, 100.0]
        self._model  = RidgeCV(alphas=self.alphas, cv=3)

    def is_available(self) -> bool:
        return True

    def fit(self, X, y, **kw) -> "RidgeWrapper":
        self._model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(X)


# ──────────────────────────────────────────────
# 동적 모델 가중치 추적기
# ──────────────────────────────────────────────

class DynamicModelWeighter:
    """
    최근 예측 성과 기반 모델 가중치 동적 갱신
    - Exponential 감쇠 가중 IC
    - 성과 나쁜 모델 패널티
    """

    def __init__(
        self,
        decay:        float = 0.95,    # 과거 IC 감쇠율
        min_weight:   float = 0.05,    # 최소 가중치 (floor)
        window:       int   = 63,      # 성과 측정 윈도우
    ) -> None:
        self.decay      = decay
        self.min_weight = min_weight
        self.window     = window

        # {model_name: [ic_values]}
        self._ic_history: Dict[str, List[float]] = {}

    def update(
        self,
        model_preds: Dict[str, float],
        realised:    float,
    ) -> None:
        """실현 수익률과 예측값의 상관성으로 IC 업데이트"""
        for name, pred in model_preds.items():
            self._ic_history.setdefault(name, [])
            # 단일 관측 IC → 부호 일치 여부
            ic = float(np.sign(pred) == np.sign(realised))
            self._ic_history[name].append(ic)

    def get_weights(self, model_names: List[str]) -> Dict[str, float]:
        """
        Exponential 감쇠 가중 IC 기반 모델 가중치

        Returns
        -------
        Dict[str, float] : 재정규화된 가중치
        """
        weights: Dict[str, float] = {}

        for name in model_names:
            history = self._ic_history.get(name, [])
            if not history:
                weights[name] = 1.0 / len(model_names)
                continue

            recent = history[-self.window:]
            n      = len(recent)
            # 지수 감쇠 가중치
            exp_w  = np.array([self.decay ** (n - 1 - i) for i in range(n)])
            exp_w /= exp_w.sum()
            ew_ic  = float(np.dot(exp_w, recent))
            weights[name] = max(ew_ic, self.min_weight)

        # 재정규화
        total = sum(weights.values())
        if total > 0:
            weights = {k: v / total for k, v in weights.items()}

        return weights

    def get_ic_summary(self) -> pd.DataFrame:
        rows = []
        for name, ics in self._ic_history.items():
            if ics:
                rows.append({
                    "model":    name,
                    "ic_mean":  round(np.mean(ics[-self.window:]), 4),
                    "ic_std":   round(np.std(ics[-self.window:]), 4),
                    "n_obs":    len(ics),
                })
        return pd.DataFrame(rows)


# ──────────────────────────────────────────────
# 스태킹 메타 러너
# ──────────────────────────────────────────────

class StackingMetaLearner:
    """
    Level-1 베이스 모델 예측 → Level-2 메타 러너 결합

    Level-2: Ridge 회귀 (심플하고 과적합에 강건)
    """

    def __init__(
        self,
        meta_alphas: Optional[List[float]] = None,
        use_original_features: bool = True,
    ) -> None:
        self.use_original_features = use_original_features
        self._meta_model = RidgeCV(
            alphas=meta_alphas or [0.001, 0.01, 0.1, 1.0, 10.0],
            cv=3,
        )
        self._is_fitted  = False

    def fit(
        self,
        base_preds: np.ndarray,   # (n_samples, n_models)
        y:          np.ndarray,
        X_orig:     Optional[np.ndarray] = None,
    ) -> "StackingMetaLearner":
        """메타 러너 학습"""
        if self.use_original_features and X_orig is not None:
            meta_X = np.hstack([base_preds, X_orig[:, :10]])  # 원본 피처 상위 10개
        else:
            meta_X = base_preds

        self._meta_model.fit(meta_X, y)
        self._is_fitted = True
        return self

    def predict(
        self,
        base_preds: np.ndarray,
        X_orig:     Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if not self._is_fitted:
            # 폴백: 단순 평균
            return base_preds.mean(axis=1)

        if self.use_original_features and X_orig is not None:
            meta_X = np.hstack([base_preds, X_orig[:, :10]])
        else:
            meta_X = base_preds

        return self._meta_model.predict(meta_X)

    @property
    def meta_coefficients(self) -> Optional[np.ndarray]:
        """메타 러너 계수 (모델 가중치 해석용)"""
        if self._is_fitted:
            return self._meta_model.coef_
        return None


# ──────────────────────────────────────────────
# 불확실성 정량화
# ──────────────────────────────────────────────

class UncertaintyQuantifier:
    """
    예측 불확실성 정량화
    - 베이스 모델 예측 분산
    - 예측 구간 폭
    - 앙상블 다양성 지수
    """

    @staticmethod
    def prediction_std(
        model_preds: Dict[str, float],
    ) -> float:
        """베이스 모델 예측 표준편차 (불확실성 대용)"""
        vals = list(model_preds.values())
        if len(vals) < 2:
            return 0.0
        return float(np.std(vals))

    @staticmethod
    def diversity_index(
        model_preds: Dict[str, float],
    ) -> float:
        """
        앙상블 다양성 지수 [0, 1]
        모델 예측이 다양할수록 1에 가까움
        """
        vals = list(model_preds.values())
        if len(vals) < 2:
            return 0.0
        # 부호 불일치 비율
        signs    = [np.sign(v) for v in vals]
        n_agree  = sum(1 for s in signs if s == signs[0])
        return float(1.0 - n_agree / len(signs))

    @staticmethod
    def confidence_from_uncertainty(
        pred:     float,
        pred_std: float,
        ic:       float = 0.0,
        diversity: float = 0.0,
    ) -> float:
        """
        예측 불확실성 → 신뢰도 변환

        높은 불확실성 → 낮은 신뢰도
        높은 IC → 높은 신뢰도
        """
        # 예측 크기 대비 불확실성
        snr = abs(pred) / (pred_std + 1e-8)
        snr_conf = min(snr / 3.0, 1.0)  # SNR 3 이상이면 최대 신뢰

        # IC 기여
        ic_conf = max(ic, 0.0)

        # 다양성 패널티 (모델이 너무 불일치하면 신뢰도 하락)
        div_penalty = diversity * 0.2

        confidence = 0.3 + 0.4 * snr_conf + 0.3 * ic_conf - div_penalty
        return float(np.clip(confidence, 0.0, 1.0))


# ──────────────────────────────────────────────
# 메인 전략 클래스
# ──────────────────────────────────────────────

class EnsembleModelStrategy(BaseStrategy, SignalSmoothingMixin, PositionSizingMixin):
    """
    앙상블 메타모델 전략

    아키텍처
    --------
    Level-0 (베이스 모델):
      - LightGBM (단기 / 장기 버전)
      - XGBoost
      - Ridge 회귀 (선형 베이스라인)

    Level-1 (메타 러너):
      - Ridge 스태킹 (베이스 모델 예측 → 최종 예측)

    추가 기능:
      - DynamicModelWeighter: 최근 성과 기반 동적 가중치
      - UncertaintyQuantifier: 예측 분산 → 신뢰도
      - 온라인 갱신: 새 데이터로 점진적 업데이트

    입력 DataFrame 컬럼
    --------------------
    필수  : 'close'
    권장  : feature_engineering 전체 출력
    형식  : 단일 DatetimeIndex 또는 MultiIndex
    """

    STRATEGY_TYPE    = StrategyType.ML_BASED
    REQUIRED_COLUMNS = ["close"]
    MIN_HISTORY      = 504

    DEFAULT_PARAMS: Dict[str, Any] = {
        # 베이스 모델 활성화
        "use_lgbm":          True,
        "use_xgb":           True,
        "use_ridge":         True,
        # 메타 러너
        "use_stacking":      True,
        "meta_original_feat": True,
        # 동적 가중치
        "dynamic_weighting": True,
        "weight_decay":      0.95,
        # 호라이즌
        "horizon":           5,
        # 학습 설정
        "train_ratio":       0.70,
        "purged_folds":      5,
        "embargo_pct":       0.02,
        # 모델 파라미터
        "lgbm_short_params": {
            "num_leaves": 15, "learning_rate": 0.05, "n_estimators": 150,
        },
        "lgbm_long_params": {
            "num_leaves": 63, "learning_rate": 0.02, "n_estimators": 300,
        },
        "xgb_params": {
            "max_depth": 4, "learning_rate": 0.05, "n_estimators": 200,
        },
        # 신호
        "vol_target":        0.12,
        "smooth_span":       3,
        "refit_interval":    63,
        "min_train_size":    252,
    }

    def __init__(
        self,
        name:     str                      = "ensemble_model",
        universe: Optional[List[str]]      = None,
        params:   Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        # 중첩 dict 안전 병합
        merged = {**self.DEFAULT_PARAMS}
        for k, v in (params or {}).items():
            if isinstance(v, dict) and k in merged and isinstance(merged[k], dict):
                merged[k] = {**merged[k], **v}
            else:
                merged[k] = v

        super().__init__(name=name, universe=universe or [], params=merged, **kwargs)

        self.horizon        = self.params["horizon"]
        self.train_ratio    = self.params["train_ratio"]
        self.refit_interval = self.params["refit_interval"]
        self.min_train_size = self.params["min_train_size"]
        self.vol_target     = self.params["vol_target"]
        self.smooth_span    = self.params["smooth_span"]

        # 피처 빌더 & CV
        self.feature_builder = MLFeatureBuilder(use_interactions=True)
        self.cv              = PurgedKFold(
            n_splits=self.params["purged_folds"],
            embargo_pct=self.params["embargo_pct"],
        )

        # 보조 모듈
        self.meta_learner   = StackingMetaLearner(
            use_original_features=self.params["meta_original_feat"]
        ) if self.params["use_stacking"] else None

        self.weighter = DynamicModelWeighter(
            decay=self.params["weight_decay"]
        ) if self.params["dynamic_weighting"] else None

        self.uncertainty = UncertaintyQuantifier()

        # 모델 저장소 {ticker: {model_name: wrapper}}
        self._base_models:    Dict[str, Dict[str, BaseModelWrapper]] = {}
        self._oof_preds:      Dict[str, Dict[str, np.ndarray]]       = {}
        self._oos_ics:        Dict[str, Dict[str, float]]            = {}
        self._days_since_fit: Dict[str, int]                         = {}
        self._scaler:         Dict[str, RobustScaler]                = {}
        self._feature_names:  Dict[str, List[str]]                   = {}

    # ══════════════════════════════════════════
    # 학습
    # ══════════════════════════════════════════

    def fit(
        self,
        features: pd.DataFrame,
        ticker:   str = "__all__",
        **kwargs: Any,
    ) -> "EnsembleModelStrategy":
        if ticker == "__all__":
            tickers = self.universe or []
            feat_dict = self._extract_ticker_features(features, tickers)
            for tk, feat_df in feat_dict.items():
                self._fit_single(feat_df, tk)
        else:
            feat_df = self._get_ticker_features(features, ticker)
            if feat_df is not None:
                self._fit_single(feat_df, ticker)

        self._is_fitted = True
        return self

    def _fit_single(
        self,
        features: pd.DataFrame,
        ticker:   str,
    ) -> None:
        """단일 종목 앙상블 학습"""
        self.logger.info("[%s] 앙상블 학습: %s (%d rows)", self.name, ticker, len(features))

        if len(features) < self.min_train_size:
            return

        price_col = "adj_close" if "adj_close" in features.columns else "close"
        prices    = features[price_col].dropna()

        # ── 피처 & 타겟 준비 ──────────────────
        X_df, feat_names = self.feature_builder.build_features(features)
        y = self.feature_builder.build_target(prices, self.horizon, "return")

        valid_idx = X_df.index.intersection(y.dropna().index)
        if len(valid_idx) < self.min_train_size:
            return

        X_valid = X_df.loc[valid_idx]
        y_valid = y.loc[valid_idx]

        # 스케일링
        scaler = RobustScaler()
        X_scaled = scaler.fit_transform(X_valid.values)
        y_arr    = y_valid.values.astype(np.float32)
        self._scaler[ticker]       = scaler
        self._feature_names[ticker] = feat_names

        train_end = int(len(X_scaled) * self.train_ratio)
        X_tr, X_te = X_scaled[:train_end], X_scaled[train_end:]
        y_tr, y_te = y_arr[:train_end],    y_arr[train_end:]

        # ── 베이스 모델 정의 ──────────────────
        base_wrappers: Dict[str, BaseModelWrapper] = {}

        if self.params["use_lgbm"] and LGB_AVAILABLE:
            base_wrappers["lgbm_short"] = LGBMWrapper(self.params["lgbm_short_params"])
            base_wrappers["lgbm_long"]  = LGBMWrapper(self.params["lgbm_long_params"])

        if self.params["use_xgb"] and XGB_AVAILABLE:
            base_wrappers["xgb"] = XGBWrapper(self.params["xgb_params"].copy())

        if self.params["use_ridge"]:
            base_wrappers["ridge"] = RidgeWrapper()

        if not base_wrappers:
            self.logger.warning("[%s] 사용 가능한 베이스 모델 없음", self.name)
            return

        # ── Purged K-Fold OOF 예측 ────────────
        oof_preds_dict: Dict[str, np.ndarray] = {n: np.full(len(y_arr), np.nan) for n in base_wrappers}

        for train_idx, val_idx in self.cv.split(X_valid):
            X_fold_tr = X_scaled[train_idx]
            y_fold_tr = y_arr[train_idx]
            X_fold_vl = X_scaled[val_idx]
            y_fold_vl = y_arr[val_idx]

            for model_name, wrapper in base_wrappers.items():
                if not wrapper.is_available():
                    continue
                try:
                    wrapper_cv = type(wrapper)(
                        **({} if not hasattr(wrapper, 'params') else {"params": wrapper.params.copy()}
                           if model_name != "ridge" else {})
                    )
                    if model_name.startswith("lgbm"):
                        wrapper_cv.fit(X_fold_tr, y_fold_tr, X_fold_vl, y_fold_vl, feature_names=feat_names)
                    else:
                        wrapper_cv.fit(X_fold_tr, y_fold_tr, X_fold_vl, y_fold_vl)
                    oof_preds_dict[model_name][val_idx] = wrapper_cv.predict(X_fold_vl)
                except Exception as e:
                    self.logger.debug("[%s] Fold 학습 실패 (%s, %s): %s", self.name, ticker, model_name, e)

        # ── 전체 데이터로 최종 베이스 모델 학습 ──
        self._base_models[ticker] = {}
        self._oof_preds[ticker]   = {}
        self._oos_ics[ticker]     = {}

        for model_name, wrapper in base_wrappers.items():
            if not wrapper.is_available():
                continue
            try:
                if model_name.startswith("lgbm"):
                    wrapper.fit(X_tr, y_tr, X_te, y_te, feature_names=feat_names)
                else:
                    wrapper.fit(X_tr, y_tr, X_te, y_te)

                self._base_models[ticker][model_name] = wrapper
                self._oof_preds[ticker][model_name]   = oof_preds_dict[model_name]

                # OOS IC
                te_pred = wrapper.predict(X_te)
                ic, _   = spearmanr(y_te, te_pred)
                self._oos_ics[ticker][model_name] = float(ic) if not np.isnan(ic) else 0.0
                self.logger.info(
                    "[%s] 베이스 모델 학습 완료 (%s, %s) OOS IC=%.3f",
                    self.name, ticker, model_name, self._oos_ics[ticker][model_name]
                )
            except Exception as e:
                self.logger.error("[%s] 베이스 모델 학습 실패 (%s, %s): %s", self.name, ticker, model_name, e)

        # ── 스태킹 메타 러너 학습 ─────────────
        if self.meta_learner is not None and self._base_models.get(ticker):
            valid_mask = np.all([
                ~np.isnan(oof_preds_dict[m])
                for m in self._base_models[ticker]
            ], axis=0)

            if valid_mask.sum() > 30:
                stacking_X = np.column_stack([
                    oof_preds_dict[m][valid_mask]
                    for m in self._base_models[ticker]
                ])
                try:
                    self.meta_learner.fit(stacking_X, y_arr[valid_mask], X_scaled[valid_mask])
                    self.logger.info("[%s] 메타 러너 학습 완료 (%s)", self.name, ticker)
                except Exception as e:
                    self.logger.error("[%s] 메타 러너 학습 실패 (%s): %s", self.name, ticker, e)

        self._days_since_fit[ticker] = 0

    # ══════════════════════════════════════════
    # 예측
    # ══════════════════════════════════════════

    def _predict_ensemble(
        self,
        features: pd.DataFrame,
        ticker:   str,
    ) -> Tuple[float, Dict[str, float], float]:
        """
        앙상블 예측 수행

        Returns
        -------
        (final_pred, {model_name: pred}, uncertainty)
        """
        if ticker not in self._base_models or not self._base_models[ticker]:
            return 0.0, {}, 1.0

        X_df, _  = self.feature_builder.build_features(features)
        X_last   = X_df.iloc[[-1]]
        scaler   = self._scaler.get(ticker)
        if scaler is None:
            return 0.0, {}, 1.0

        X_scaled = scaler.transform(X_last.values)

        # 베이스 모델 예측
        base_preds: Dict[str, float] = {}
        for model_name, wrapper in self._base_models[ticker].items():
            try:
                pred = float(wrapper.predict(X_scaled)[0])
                base_preds[model_name] = pred
            except Exception:
                pass

        if not base_preds:
            return 0.0, {}, 1.0

        pred_arr = np.array(list(base_preds.values()))

        # ── 동적 가중치 결합 ──────────────────
        if self.weighter is not None:
            dyn_weights = self.weighter.get_weights(list(base_preds.keys()))
            weighted_pred = sum(
                base_preds[m] * dyn_weights.get(m, 1.0 / len(base_preds))
                for m in base_preds
            )
        else:
            weighted_pred = float(pred_arr.mean())

        # ── 스태킹 메타 러너 ──────────────────
        if self.meta_learner is not None and self.meta_learner._is_fitted:
            stacking_X = pred_arr.reshape(1, -1)
            try:
                meta_pred     = float(self.meta_learner.predict(stacking_X, X_scaled)[0])
                final_pred    = 0.6 * meta_pred + 0.4 * weighted_pred  # 메타 + 동적가중치 혼합
            except Exception:
                final_pred    = weighted_pred
        else:
            final_pred = weighted_pred

        # 불확실성
        uncertainty = self.uncertainty.prediction_std(base_preds)

        return final_pred, base_preds, uncertainty

    # ══════════════════════════════════════════
    # BaseStrategy 구현
    # ══════════════════════════════════════════

    def generate_signal(
        self,
        features: pd.DataFrame,
        ticker:   str,
        **kwargs: Any,
    ) -> Signal:
        """단일 종목 앙상블 신호"""
        self.validate_features(features)

        if not self._is_fitted or ticker not in self._base_models:
            if len(features) >= self.min_train_size:
                self._fit_single(features, ticker)
            else:
                return self._flat_signal("not_fitted")

        # 재학습 체크
        days = self._days_since_fit.get(ticker, 0)
        if days >= self.refit_interval:
            self.logger.info("[%s] Walk-Forward 재학습: %s", self.name, ticker)
            self._fit_single(features, ticker)
        self._days_since_fit[ticker] = days + 1

        # 예측
        final_pred, base_preds, uncertainty = self._predict_ensemble(features, ticker)

        # 동적 가중치 업데이트 (최신 실현 수익률 사용)
        if self.weighter is not None and base_preds:
            price_col = "adj_close" if "adj_close" in features.columns else "close"
            if price_col in features.columns and len(features) > self.horizon:
                realised = float(features[price_col].pct_change(self.horizon).iloc[-1])
                self.weighter.update(base_preds, realised)

        # 신호 변환
        raw_signal = float(np.clip(final_pred / 0.02, -1.0, 1.0))

        # 신뢰도
        oos_ics    = list(self._oos_ics.get(ticker, {}).values())
        mean_ic    = float(np.mean(oos_ics)) if oos_ics else 0.0
        diversity  = self.uncertainty.diversity_index(base_preds)
        confidence = self.uncertainty.confidence_from_uncertainty(
            final_pred, uncertainty, mean_ic, diversity
        )

        # 변동성 스케일링
        price_col = "adj_close" if "adj_close" in features.columns else "close"
        rv_val    = 0.15
        if price_col in features.columns:
            returns = features[price_col].pct_change().dropna()
            rv      = self._realised_vol(returns, 21)
            if not rv.empty and not np.isnan(rv.iloc[-1]):
                rv_val = float(rv.iloc[-1])

        sized = self.volatility_scaled_size(raw_signal, max(rv_val, 0.005), self.vol_target)
        direction = self._signal_to_direction(sized)

        return Signal(
            signal=self._normalise_signal(sized),
            confidence=self._clip_confidence(confidence),
            direction=direction,
            metadata={
                "final_pred":   round(final_pred, 6),
                "raw_signal":   round(raw_signal, 4),
                "uncertainty":  round(uncertainty, 6),
                "diversity":    round(diversity, 4),
                "mean_ic":      round(mean_ic, 4),
                "realised_vol": round(rv_val, 4),
                **{f"pred_{k}": round(v, 6) for k, v in base_preds.items()},
            },
        )

    def generate_portfolio_signals(
        self,
        features:  pd.DataFrame,
        universe:  Optional[List[str]] = None,
        **kwargs:  Any,
    ) -> PortfolioSignal:
        """포트폴리오 수준 앙상블 신호"""
        tickers = universe or self.universe
        if not tickers:
            raise ValueError("universe가 비어있습니다.")

        if not self._is_fitted:
            self.logger.info("[%s] 포트폴리오 일괄 학습...", self.name)
            self.fit(features, "__all__")

        features_dict = self._extract_ticker_features(features, tickers)
        signals: Dict[str, Signal] = {}

        for ticker in tickers:
            feat_df = features_dict.get(ticker)
            if feat_df is None:
                signals[ticker] = self._flat_signal("no_features")
                continue
            try:
                signals[ticker] = self.generate_signal(feat_df, ticker)
            except Exception as e:
                self.logger.error("[%s] 신호 실패 (%s): %s", self.name, ticker, e)
                signals[ticker] = self._flat_signal(str(e))

        n_long  = sum(1 for s in signals.values() if s.direction == Direction.LONG)
        n_short = sum(1 for s in signals.values() if s.direction == Direction.SHORT)

        # 동적 가중치 요약
        dyn_weights = {}
        if self.weighter and tickers:
            sample_ticker = next(iter(self._base_models), None)
            if sample_ticker:
                model_names = list(self._base_models[sample_ticker].keys())
                dyn_weights = {k: round(v, 4) for k, v in self.weighter.get_weights(model_names).items()}

        return PortfolioSignal(
            signals=signals,
            strategy_name=self.name,
            metadata={
                "n_long":          n_long,
                "n_short":         n_short,
                "n_fitted":        len(self._base_models),
                "horizon":         self.horizon,
                "dynamic_weights": dyn_weights,
                "stacking":        self.meta_learner is not None,
            },
        )

    # ══════════════════════════════════════════
    # 분석 유틸리티
    # ══════════════════════════════════════════

    def get_model_summary(self) -> pd.DataFrame:
        """모델별 OOS IC 요약"""
        rows = []
        for ticker, ics in self._oos_ics.items():
            for model_name, ic in ics.items():
                rows.append({"ticker": ticker, "model": model_name, "oos_ic": round(ic, 4)})
        return pd.DataFrame(rows) if rows else pd.DataFrame()

    def get_dynamic_weights(self) -> Optional[pd.DataFrame]:
        """현재 동적 가중치"""
        if self.weighter is None:
            return None
        return self.weighter.get_ic_summary()

    def get_meta_coefficients(
        self,
        ticker: Optional[str] = None,
    ) -> Optional[pd.Series]:
        """스태킹 메타 러너 계수"""
        if self.meta_learner is None or not self.meta_learner._is_fitted:
            return None
        coef = self.meta_learner.meta_coefficients
        if coef is None:
            return None
        t = ticker or (next(iter(self._base_models), None))
        if t and t in self._base_models:
            model_names = list(self._base_models[t].keys())
            return pd.Series(coef[:len(model_names)], index=model_names, name="meta_coef")
        return pd.Series(coef, name="meta_coef")

    # ══════════════════════════════════════════
    # 내부 헬퍼
    # ══════════════════════════════════════════

    def _extract_ticker_features(self, features, tickers):
        result = {}
        if isinstance(features.index, pd.MultiIndex):
            idx_names    = features.index.names
            ticker_level = 0 if idx_names[0] != "date" else 1
            for ticker in tickers:
                try:
                    result[ticker] = features.xs(ticker, level=ticker_level)
                except KeyError:
                    pass
            return result
        for ticker in tickers:
            result[ticker] = features
        return result

    def _get_ticker_features(self, features, ticker):
        if isinstance(features.index, pd.MultiIndex):
            try:
                idx_names    = features.index.names
                ticker_level = 0 if idx_names[0] != "date" else 1
                return features.xs(ticker, level=ticker_level)
            except KeyError:
                return None
        return features


# ──────────────────────────────────────────────
# 동작 테스트
# ──────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    np.random.seed(99)

    avail = []
    if LGB_AVAILABLE:  avail.append("LightGBM")
    if XGB_AVAILABLE:  avail.append("XGBoost")
    avail.append("Ridge")
    print(f"사용 가능한 모델: {avail}")

    dates = pd.date_range("2018-01-01", periods=750, freq="B")
    n     = len(dates)

    df = pd.DataFrame({
        "close":          np.cumprod(1 + np.random.randn(n) * 0.01 + 0.0002) * 100,
        "returns":        np.random.randn(n) * 0.01,
        "returns_5d":     np.random.randn(n) * 0.02,
        "rsi_14":         np.random.uniform(20, 80, n),
        "macd":           np.random.randn(n) * 0.5,
        "bb_width":       np.random.uniform(0.01, 0.05, n),
        "volume_ratio":   np.random.uniform(0.5, 2.0, n),
        "momentum_1m":    np.random.randn(n) * 0.03,
        "volatility_21d": np.random.uniform(0.1, 0.3, n),
        "roe":            np.random.uniform(0.05, 0.25, n),
        "book_to_price":  np.random.uniform(0.1, 2.0, n),
    }, index=dates)

    strat = EnsembleModelStrategy(
        name="ensemble_test",
        universe=["AAPL"],
        params={
            "use_lgbm":      LGB_AVAILABLE,
            "use_xgb":       XGB_AVAILABLE,
            "use_ridge":     True,
            "use_stacking":  True,
            "horizon":       5,
            "purged_folds":  3,
            "min_train_size": 252,
            "lgbm_short_params": {"n_estimators": 80, "num_leaves": 15},
            "lgbm_long_params":  {"n_estimators": 150, "num_leaves": 31},
        },
    )

    strat._fit_single(df, "AAPL")
    sig = strat.generate_signal(df, "AAPL")

    print("\n" + "=" * 65)
    print("EnsembleModelStrategy 테스트 결과")
    print("=" * 65)
    print(f"신호     : {sig}")
    print(f"메타데이터: {sig.metadata}")

    print("\n[모델 OOS IC 요약]")
    print(strat.get_model_summary().to_string(index=False))

    coef = strat.get_meta_coefficients("AAPL")
    if coef is not None:
        print(f"\n[메타 러너 계수]\n{coef.to_string()}")

    dw = strat.get_dynamic_weights()
    if dw is not None and not dw.empty:
        print(f"\n[동적 모델 가중치]\n{dw.to_string(index=False)}")
PYEOF
ok "strategies/ml_based/ensemble_model.py"

# ─────────────────────────────────────────────────────────────────────
log "생성 중: strategies/ensemble/__init__.py"
cat > 'strategies/ensemble/__init__.py' << 'PYEOF'
"""
strategies/ensemble/__init__.py
"""

from strategies.ensemble.strategy_combiner import (
    StrategyCombiner,
    WeightOptimiser,
    SignalConflictResolver,
    StrategyPerformance,
    REGIME_STRATEGY_PREFERENCES,
)

__all__ = [
    "StrategyCombiner",
    "WeightOptimiser",
    "SignalConflictResolver",
    "StrategyPerformance",
    "REGIME_STRATEGY_PREFERENCES",
]
PYEOF
ok "strategies/ensemble/__init__.py"

# ─────────────────────────────────────────────────────────────────────
log "생성 중: strategies/ensemble/strategy_combiner.py"
cat > 'strategies/ensemble/strategy_combiner.py' << 'PYEOF'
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
        StrategyType.MOMENTUM:       0.40,
        StrategyType.FACTOR:         0.25,
        StrategyType.ML_BASED:       0.20,
        StrategyType.MEAN_REVERSION: 0.10,
        StrategyType.ENSEMBLE:       0.05,
    },
    MarketRegime.BEAR_TREND: {
        StrategyType.MOMENTUM:       0.15,
        StrategyType.FACTOR:         0.35,
        StrategyType.ML_BASED:       0.20,
        StrategyType.MEAN_REVERSION: 0.20,
        StrategyType.ENSEMBLE:       0.10,
    },
    MarketRegime.HIGH_VOL: {
        StrategyType.MOMENTUM:       0.10,
        StrategyType.FACTOR:         0.30,
        StrategyType.ML_BASED:       0.15,
        StrategyType.MEAN_REVERSION: 0.30,
        StrategyType.ENSEMBLE:       0.15,
    },
    MarketRegime.LOW_VOL: {
        StrategyType.MOMENTUM:       0.30,
        StrategyType.FACTOR:         0.25,
        StrategyType.ML_BASED:       0.25,
        StrategyType.MEAN_REVERSION: 0.15,
        StrategyType.ENSEMBLE:       0.05,
    },
    MarketRegime.RISK_OFF: {
        StrategyType.MOMENTUM:       0.05,
        StrategyType.FACTOR:         0.40,
        StrategyType.ML_BASED:       0.10,
        StrategyType.MEAN_REVERSION: 0.35,
        StrategyType.ENSEMBLE:       0.10,
    },
    MarketRegime.RISK_ON: {
        StrategyType.MOMENTUM:       0.35,
        StrategyType.FACTOR:         0.20,
        StrategyType.ML_BASED:       0.25,
        StrategyType.MEAN_REVERSION: 0.15,
        StrategyType.ENSEMBLE:       0.05,
    },
    MarketRegime.UNKNOWN: {
        StrategyType.MOMENTUM:       0.25,
        StrategyType.FACTOR:         0.25,
        StrategyType.ML_BASED:       0.20,
        StrategyType.MEAN_REVERSION: 0.20,
        StrategyType.ENSEMBLE:       0.10,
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
        # 포지션 한도
        "max_position":        1.0,    # 단일 종목 최대 포지션 배율
        "max_net_exposure":    0.80,   # 전체 순 노출 한도 (|long - short|)
        "max_gross_exposure":  2.00,   # 전체 총 노출 한도 (|long| + |short|)
        # 변동성 타겟
        "vol_target":          0.15,
        # 신호 스무딩
        "smooth_span":         3,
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
        """현재 시장 체제 감지"""
        price_col = "adj_close" if "adj_close" in features.columns else "close"

        if isinstance(features.index, pd.MultiIndex):
            idx_names    = features.index.names
            ticker_level = 0 if idx_names[0] != "date" else 1
            first_ticker = features.index.get_level_values(ticker_level)[0]
            sub          = features.xs(first_ticker, level=ticker_level)
            if price_col in sub.columns:
                returns = sub[price_col].pct_change().dropna()
            else:
                return MarketRegime.UNKNOWN
        elif price_col in features.columns:
            returns = features[price_col].pct_change().dropna()
        else:
            return MarketRegime.UNKNOWN

        if len(returns) < self.params["trend_window"]:
            return MarketRegime.UNKNOWN

        vol_window    = self.params["vol_window"]
        trend_window  = self.params["trend_window"]
        vol_threshold = self.params["vol_threshold"]

        rv21    = float(returns.rolling(vol_window).std().iloc[-1] * np.sqrt(252))
        rv63    = float(returns.rolling(63).std().iloc[-1] * np.sqrt(252))
        cum_ret = (1 + returns).cumprod()
        ma200   = cum_ret.rolling(trend_window).mean().iloc[-1]
        current = cum_ret.iloc[-1]
        peak    = cum_ret.rolling(252).max().iloc[-1]
        dd      = float((current - peak) / peak)
        mom12   = float((cum_ret.iloc[-1] / cum_ret.iloc[-252] - 1) if len(cum_ret) >= 252 else 0)

        # 체제 분류
        if dd < -0.15 and rv21 > 0.30:
            regime = MarketRegime.RISK_OFF
        elif rv21 > vol_threshold * 1.5:
            regime = MarketRegime.HIGH_VOL
        elif current < ma200 * 0.97 and mom12 < -0.05:
            regime = MarketRegime.BEAR_TREND
        elif current > ma200 * 1.03 and mom12 > 0.05:
            regime = MarketRegime.BULL_TREND
        elif rv21 < vol_threshold * 0.6:
            regime = MarketRegime.LOW_VOL
        elif current > ma200 and rv21 < vol_threshold:
            regime = MarketRegime.RISK_ON
        else:
            regime = MarketRegime.UNKNOWN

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
            pass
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
PYEOF
ok "strategies/ensemble/strategy_combiner.py"


# =============================================================================
log "설치 완료! 생성된 파일 목록:"
find strategies/ -name "*.py" | sort | sed 's/^/  /'

echo ""
log "빠른 동작 확인:"
echo "  python -c \"from strategies import StrategyCombiner; print('OK')\""
echo ""
log "의존 패키지 설치 (미설치 시):"
echo "  pip install numpy pandas scipy scikit-learn statsmodels lightgbm xgboost shap"
