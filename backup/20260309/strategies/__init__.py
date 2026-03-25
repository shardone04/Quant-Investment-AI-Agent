"""
strategies/__init__.py

퀀트 AI Agent - 전략 엔진 (Phase 3)
=====================================

모듈 구조:
    base_strategy       : 추상 기반 클래스 & 공통 데이터 구조
    momentum/           : 모멘텀 전략
    mean_reversion/     : 평균회귀 전략 (PairsTranding, StatArb, ShortTermReversal)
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
from strategies.mean_reversion.short_term_reversal import (
    ShortTermReversalStrategy,
    OverextensionDetector,
    VolumeConfirmation,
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
    "ShortTermReversalStrategy", "OverextensionDetector", "VolumeConfirmation",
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
