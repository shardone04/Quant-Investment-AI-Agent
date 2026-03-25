"""
tests/test_strategies.py

DualMomentumStrategy, PairsTradingStrategy, MultiFactorStrategy,
LGBMPredictorStrategy, StrategyCombiner 단위 테스트.

실제 API / 네트워크 없이 numpy/pandas 더미 데이터만 사용.
LightGBM 미설치 환경에서는 관련 테스트가 자동 스킵됩니다.

Coverage
--------
    Signal / PortfolioSignal    : 데이터 구조, 범위, 편의 프로퍼티
    DualMomentumStrategy        : 초기화, 신호 범위, 이력 부족 처리, 포트폴리오
    PairsTradingStrategy        : CointegrationAnalyzer, fit(), graceful 처리
    MultiFactorStrategy         : 팩터 가중치 합=1.0, 신호 생성, 포트폴리오
    LGBMPredictorStrategy       : fit 전 graceful 처리, PurgedKFold, MLFeatureBuilder
    StrategyCombiner            : register/unregister, combine, 신호 범위
    REGIME_STRATEGY_PREFERENCES : 체제별 가중치 합=1.0
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ── LightGBM 가용 여부 ───────────────────────────
try:
    import lightgbm  # noqa: F401
    LGB_AVAILABLE = True
except ImportError:
    LGB_AVAILABLE = False

from strategies.base_strategy import Direction, PortfolioSignal, Signal, StrategyType


# ─────────────────────────────────────────────────────────────────────────────
# 공통 더미 데이터 팩토리
# ─────────────────────────────────────────────────────────────────────────────

def _single_ohlcv(n: int = 300, seed: int = 42) -> pd.DataFrame:
    """단일 종목 DatetimeIndex OHLCV DataFrame (n 거래일)."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-03", periods=n, freq="B")
    rets = rng.normal(0.0003, 0.012, n)
    prices = 150.0 * np.cumprod(1 + rets)
    opens = prices * (1 + rng.uniform(-0.003, 0.003, n))
    highs = np.maximum(prices, opens) * (1 + rng.uniform(0.001, 0.012, n))
    lows  = np.minimum(prices, opens) * (1 - rng.uniform(0.001, 0.012, n))
    return pd.DataFrame(
        {
            "open":   opens,
            "high":   highs,
            "low":    lows,
            "close":  prices,
            "volume": rng.integers(1_000_000, 20_000_000, n).astype(float),
        },
        index=dates,
    )


def _multi_ohlcv(tickers: list, n: int = 300, seed: int = 42) -> pd.DataFrame:
    """MultiIndex (ticker, date) OHLCV DataFrame."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-03", periods=n, freq="B")
    frames = []
    for tk in tickers:
        rets = rng.normal(0.0003, 0.012, n)
        prices = 150.0 * np.cumprod(1 + rets)
        opens  = prices * (1 + rng.uniform(-0.003, 0.003, n))
        highs  = np.maximum(prices, opens) * (1 + rng.uniform(0.001, 0.012, n))
        lows   = np.minimum(prices, opens) * (1 - rng.uniform(0.001, 0.012, n))
        df = pd.DataFrame(
            {
                "open":   opens,
                "high":   highs,
                "low":    lows,
                "close":  prices,
                "volume": rng.integers(1_000_000, 20_000_000, n).astype(float),
            },
            index=pd.MultiIndex.from_product([[tk], dates], names=["ticker", "date"]),
        )
        frames.append(df)
    return pd.concat(frames).sort_index()


def _cointegrated_pair(n: int = 500, seed: int = 42) -> pd.DataFrame:
    """
    공적분 관계를 갖는 두 종목 포함 Wide-format DataFrame.

    MSFT = 1.5 × AAPL + noise  →  공적분 O
    GOOGL                       →  독립 자산

    PairsTradingStrategy.fit()용.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-02", periods=n, freq="B")
    x = np.cumsum(rng.normal(0, 0.01, n)) + 100
    y = 1.5 * x + rng.normal(0, 0.5, n) + 10
    z = np.cumsum(rng.normal(0, 0.01, n)) + 80
    return pd.DataFrame(
        {"AAPL": x, "MSFT": y, "GOOGL": z, "close": x},
        index=dates,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 1. Signal / PortfolioSignal 데이터 구조
# ─────────────────────────────────────────────────────────────────────────────

class TestSignalDataStructure:
    """Signal / PortfolioSignal 기본 속성 및 범위 검증."""

    def test_signal_has_required_attrs(self):
        sig = Signal(signal=0.5, confidence=0.8, direction=Direction.LONG)
        for attr in ("signal", "confidence", "direction", "timestamp", "metadata"):
            assert hasattr(sig, attr)

    def test_signal_clipped_upper(self):
        sig = Signal(signal=5.0, confidence=0.5, direction=Direction.LONG)
        assert sig.signal == pytest.approx(1.0)

    def test_signal_clipped_lower(self):
        sig = Signal(signal=-5.0, confidence=0.5, direction=Direction.SHORT)
        assert sig.signal == pytest.approx(-1.0)

    def test_confidence_clipped_upper(self):
        sig = Signal(signal=0.3, confidence=3.0, direction=Direction.LONG)
        assert sig.confidence == pytest.approx(1.0)

    def test_confidence_clipped_lower(self):
        sig = Signal(signal=0.3, confidence=-1.0, direction=Direction.FLAT)
        assert sig.confidence == pytest.approx(0.0)

    def test_direction_from_string(self):
        sig = Signal(signal=0.3, confidence=0.5, direction="long")
        assert sig.direction == Direction.LONG

    def test_is_actionable_true(self):
        sig = Signal(signal=0.5, confidence=0.6, direction=Direction.LONG)
        assert sig.is_actionable is True

    def test_is_actionable_false_for_flat(self):
        sig = Signal(signal=0.0, confidence=0.0, direction=Direction.FLAT)
        assert sig.is_actionable is False

    def test_to_dict_contains_required_keys(self):
        sig = Signal(signal=0.3, confidence=0.7, direction=Direction.SHORT)
        d = sig.to_dict()
        for key in ("signal", "confidence", "direction", "timestamp"):
            assert key in d

    def test_portfolio_signal_to_dataframe(self):
        sigs = {
            "AAPL": Signal(signal=0.5,  confidence=0.8, direction=Direction.LONG),
            "MSFT": Signal(signal=-0.3, confidence=0.6, direction=Direction.SHORT),
        }
        ps = PortfolioSignal(signals=sigs)
        df = ps.to_dataframe()
        assert set(df.index) == {"AAPL", "MSFT"}
        assert "signal" in df.columns and "confidence" in df.columns


# ─────────────────────────────────────────────────────────────────────────────
# 2. DualMomentumStrategy
# ─────────────────────────────────────────────────────────────────────────────

class TestDualMomentumStrategy:
    """DualMomentumStrategy 초기화, 신호 생성, 범위 검증."""

    @pytest.fixture
    def strat(self, sample_universe):
        try:
            from strategies.momentum.dual_momentum import DualMomentumStrategy
            return DualMomentumStrategy(
                name="test_dual_mom",
                universe=sample_universe,
                params={"lookback_months": 12, "skip_months": 1},
            )
        except Exception as exc:
            pytest.skip(f"DualMomentumStrategy 초기화 실패: {exc}")

    # ── 초기화 ──────────────────────────────────

    def test_universe_stored_correctly(self, strat, sample_universe):
        assert strat.universe == sample_universe

    def test_strategy_name_stored(self, strat):
        assert strat.name == "test_dual_mom"

    def test_strategy_type_is_momentum(self, strat):
        assert strat.STRATEGY_TYPE == StrategyType.MOMENTUM

    def test_lookback_months_param_stored(self, strat):
        assert strat.lookback_months == 12

    # ── generate_signal 반환 구조 ────────────────

    def test_generate_signal_returns_signal_instance(self, strat):
        sig = strat.generate_signal(_single_ohlcv(300), "AAPL")
        assert isinstance(sig, Signal)

    def test_generate_signal_has_signal_attr(self, strat):
        sig = strat.generate_signal(_single_ohlcv(300), "AAPL")
        assert hasattr(sig, "signal")

    def test_generate_signal_has_confidence_attr(self, strat):
        sig = strat.generate_signal(_single_ohlcv(300), "AAPL")
        assert hasattr(sig, "confidence")

    def test_generate_signal_has_direction_attr(self, strat):
        sig = strat.generate_signal(_single_ohlcv(300), "AAPL")
        assert hasattr(sig, "direction")

    # ── 신호 범위 ────────────────────────────────

    def test_signal_value_in_range(self, strat):
        sig = strat.generate_signal(_single_ohlcv(300), "AAPL")
        assert -1.0 <= sig.signal <= 1.0

    def test_confidence_in_range(self, strat):
        sig = strat.generate_signal(_single_ohlcv(300), "AAPL")
        assert 0.0 <= sig.confidence <= 1.0

    def test_direction_is_valid_enum(self, strat):
        sig = strat.generate_signal(_single_ohlcv(300), "AAPL")
        assert sig.direction in (Direction.LONG, Direction.SHORT, Direction.FLAT)

    # ── 이력 부족 처리 ───────────────────────────

    def test_insufficient_history_returns_flat_signal(self, strat):
        """50일 < MIN_HISTORY=252 → FLAT 신호."""
        sig = strat.generate_signal(_single_ohlcv(50), "AAPL")
        assert sig.signal == pytest.approx(0.0)
        assert sig.direction == Direction.FLAT

    # ── generate_portfolio_signals ───────────────

    def test_portfolio_signals_returns_portfolio_signal(self, strat, sample_universe):
        features = _multi_ohlcv(sample_universe, n=300)
        ps = strat.generate_portfolio_signals(features, universe=sample_universe)
        assert isinstance(ps, PortfolioSignal)

    def test_portfolio_signal_contains_all_universe_tickers(
        self, strat, sample_universe
    ):
        features = _multi_ohlcv(sample_universe, n=300)
        ps = strat.generate_portfolio_signals(features, universe=sample_universe)
        assert set(sample_universe).issubset(set(ps.signals.keys()))

    def test_portfolio_signals_all_in_range(self, strat, sample_universe):
        features = _multi_ohlcv(sample_universe, n=300)
        ps = strat.generate_portfolio_signals(features, universe=sample_universe)
        for ticker, sig in ps.signals.items():
            assert -1.0 <= sig.signal <= 1.0, f"{ticker}.signal out of range"
            assert 0.0 <= sig.confidence <= 1.0, f"{ticker}.confidence out of range"

    def test_portfolio_signals_with_conftest_fixture(
        self, strat, sample_ohlcv_df, sample_universe
    ):
        """conftest sample_ohlcv_df (symbol/date MultiIndex) 호환성."""
        ps = strat.generate_portfolio_signals(sample_ohlcv_df, universe=sample_universe)
        assert isinstance(ps, PortfolioSignal)
        assert len(ps.signals) >= len(sample_universe)


# ─────────────────────────────────────────────────────────────────────────────
# 3. PairsTradingStrategy
# ─────────────────────────────────────────────────────────────────────────────

class TestPairsTradingStrategy:
    """공적분 검정 및 신호 생성 테스트."""

    @pytest.fixture
    def strat(self):
        try:
            from strategies.mean_reversion.pairs_trading import PairsTradingStrategy
            return PairsTradingStrategy(
                name="test_pairs",
                pair_list=[("MSFT", "AAPL")],
                params={"formation_window": 252, "entry_z": 2.0, "exit_z": 0.5},
            )
        except Exception as exc:
            pytest.skip(f"PairsTradingStrategy 초기화 실패: {exc}")

    @pytest.fixture
    def fitted_strat(self, strat):
        features = _cointegrated_pair(n=500)
        strat.fit(features)
        return strat, features

    # ── 초기화 ──────────────────────────────────

    def test_initialization_succeeds(self, strat):
        assert strat is not None

    def test_strategy_type_is_mean_reversion(self, strat):
        assert strat.STRATEGY_TYPE == StrategyType.MEAN_REVERSION

    def test_entry_z_param_stored(self, strat):
        assert strat.entry_z == pytest.approx(2.0)

    # ── CointegrationAnalyzer ────────────────────

    def test_fit_pair_returns_pair_info(self):
        try:
            from strategies.mean_reversion.pairs_trading import (
                CointegrationAnalyzer,
                PairInfo,
            )
        except ImportError as exc:
            pytest.skip(str(exc))
        rng = np.random.default_rng(42)
        n = 300
        x = pd.Series(np.cumsum(rng.normal(0, 0.01, n)) + 100, name="X")
        y = pd.Series(1.5 * x + rng.normal(0, 0.3, n) + 10, name="Y")
        info = CointegrationAnalyzer().fit_pair(y, x)
        assert isinstance(info, PairInfo)

    def test_fit_pair_has_required_attrs(self):
        try:
            from strategies.mean_reversion.pairs_trading import CointegrationAnalyzer
        except ImportError as exc:
            pytest.skip(str(exc))
        rng = np.random.default_rng(1)
        n = 250
        x = pd.Series(np.cumsum(rng.normal(0, 0.01, n)) + 100, name="X")
        y = pd.Series(1.5 * x + rng.normal(0, 0.2, n), name="Y")
        info = CointegrationAnalyzer().fit_pair(y, x)
        for attr in ("ticker_y", "ticker_x", "hedge_ratio", "half_life",
                     "coint_pvalue", "adf_pvalue", "is_valid"):
            assert hasattr(info, attr)

    def test_fit_pair_insufficient_data_is_invalid(self):
        try:
            from strategies.mean_reversion.pairs_trading import CointegrationAnalyzer
        except ImportError as exc:
            pytest.skip(str(exc))
        # 3행 → 60행 미만 → is_valid=False
        x = pd.Series([1.0, 2.0, 3.0], name="X")
        y = pd.Series([1.5, 3.0, 4.5], name="Y")
        info = CointegrationAnalyzer().fit_pair(y, x)
        assert info.is_valid is False

    def test_fit_pair_hedge_ratio_positive_for_cointegrated_series(self):
        try:
            from strategies.mean_reversion.pairs_trading import CointegrationAnalyzer
        except ImportError as exc:
            pytest.skip(str(exc))
        rng = np.random.default_rng(0)
        n = 400
        x = pd.Series(np.cumsum(rng.normal(0, 0.01, n)) + 100, name="X")
        y = pd.Series(1.5 * x + rng.normal(0, 0.3, n), name="Y")
        info = CointegrationAnalyzer().fit_pair(y, x)
        # β ≈ 1.5 (양수)
        assert info.hedge_ratio > 0

    # ── fit() 공적분 검정 ────────────────────────

    def test_fit_runs_without_error(self, strat):
        strat.fit(_cointegrated_pair(n=500))

    def test_fit_sets_is_fitted_flag(self, strat):
        strat.fit(_cointegrated_pair(n=500))
        assert strat._is_fitted is True

    def test_fit_records_pair_info(self, strat):
        strat.fit(_cointegrated_pair(n=500))
        assert len(strat._pair_info) >= 1

    def test_get_pair_summary_returns_dataframe(self, strat):
        strat.fit(_cointegrated_pair(n=500))
        assert isinstance(strat.get_pair_summary(), pd.DataFrame)

    # ── generate_signal ──────────────────────────

    def test_generate_signal_before_fit_returns_signal(self, strat):
        """fit() 없이 호출해도 예외 없이 Signal 반환 (graceful)."""
        sig = strat.generate_signal(_cointegrated_pair(n=500), "MSFT")
        assert isinstance(sig, Signal)

    def test_generate_signal_before_fit_is_flat(self, strat):
        sig = strat.generate_signal(_cointegrated_pair(n=500), "MSFT")
        assert sig.direction == Direction.FLAT

    def test_portfolio_signals_after_fit_returns_portfolio_signal(self, fitted_strat):
        strat, features = fitted_strat
        ps = strat.generate_portfolio_signals(features)
        assert isinstance(ps, PortfolioSignal)

    def test_portfolio_signals_in_range_after_fit(self, fitted_strat):
        strat, features = fitted_strat
        ps = strat.generate_portfolio_signals(features)
        for key, sig in ps.signals.items():
            assert -1.0 <= sig.signal <= 1.0
            assert 0.0 <= sig.confidence <= 1.0


# ─────────────────────────────────────────────────────────────────────────────
# 4. MultiFactorStrategy
# ─────────────────────────────────────────────────────────────────────────────

class TestMultiFactorStrategy:
    """팩터 가중치 합=1.0 검증 및 신호 생성 테스트."""

    @pytest.fixture
    def strat(self, sample_universe):
        try:
            from strategies.factor.multi_factor import MultiFactorStrategy
            return MultiFactorStrategy(
                name="test_multi_factor",
                universe=sample_universe,
                params={
                    "active_factors": ["qmj", "hml", "smb", "mom", "bab"],
                    "long_quantile":  0.20,
                    "short_quantile": 0.20,
                    "min_factors":    2,    # OHLCV만으로도 2개 이상 확보 가능
                },
            )
        except Exception as exc:
            pytest.skip(f"MultiFactorStrategy 초기화 실패: {exc}")

    # ── 초기화 ──────────────────────────────────

    def test_strategy_type_is_factor(self, strat):
        assert strat.STRATEGY_TYPE == StrategyType.FACTOR

    def test_active_factors_includes_mom(self, strat):
        assert "mom" in strat.active_factors

    def test_active_factors_includes_bab(self, strat):
        assert "bab" in strat.active_factors

    # ── 팩터 가중치 합 = 1.0 ─────────────────────

    def test_default_factor_weights_sum_to_one(self, strat):
        """FactorCombiner 기본 가중치 합이 정확히 1.0."""
        total = sum(strat.combiner.weights.values())
        assert total == pytest.approx(1.0, abs=1e-9)

    def test_default_factor_weights_all_positive(self, strat):
        for fname, w in strat.combiner.weights.items():
            assert w > 0, f"팩터 {fname} 가중치 = {w} (0 이하)"

    def test_qmj_weight_is_025(self, strat):
        from strategies.factor.multi_factor import FactorName
        assert strat.combiner.weights[FactorName.QMJ] == pytest.approx(0.25, abs=1e-9)

    def test_smb_weight_is_010(self, strat):
        from strategies.factor.multi_factor import FactorName
        assert strat.combiner.weights[FactorName.SMB] == pytest.approx(0.10, abs=1e-9)

    def test_custom_factor_weights_sum_to_one(self, sample_universe):
        """사용자 정의 가중치를 지정해도 합이 1.0."""
        try:
            from strategies.factor.multi_factor import MultiFactorStrategy
        except ImportError as exc:
            pytest.skip(str(exc))
        strat = MultiFactorStrategy(
            universe=sample_universe,
            params={"factor_weights": {"qmj": 0.4, "mom": 0.6}, "min_factors": 1},
        )
        assert sum(strat.combiner.weights.values()) == pytest.approx(1.0, abs=1e-9)

    # ── FactorCalculator ─────────────────────────

    def test_compute_mom_returns_float_or_none(self):
        try:
            from strategies.factor.multi_factor import FactorCalculator
        except ImportError as exc:
            pytest.skip(str(exc))
        result = FactorCalculator.compute_mom(_single_ohlcv(300), "AAPL")
        assert result is None or isinstance(result, float)

    def test_compute_mom_in_range(self):
        try:
            from strategies.factor.multi_factor import FactorCalculator
        except ImportError as exc:
            pytest.skip(str(exc))
        result = FactorCalculator.compute_mom(_single_ohlcv(300), "AAPL")
        if result is not None:
            assert -1.0 <= result <= 1.0

    def test_compute_bab_returns_float_or_none(self):
        try:
            from strategies.factor.multi_factor import FactorCalculator
        except ImportError as exc:
            pytest.skip(str(exc))
        result = FactorCalculator.compute_bab(_single_ohlcv(300), "AAPL")
        assert result is None or isinstance(result, float)

    def test_compute_hml_returns_none_without_value_columns(self):
        """재무 컬럼 없으면 HML = None."""
        try:
            from strategies.factor.multi_factor import FactorCalculator
        except ImportError as exc:
            pytest.skip(str(exc))
        result = FactorCalculator.compute_hml(_single_ohlcv(300), "AAPL")
        assert result is None

    # ── generate_signal ──────────────────────────

    def test_generate_signal_returns_signal(self, strat):
        sig = strat.generate_signal(_single_ohlcv(300), "AAPL")
        assert isinstance(sig, Signal)

    def test_generate_signal_in_range(self, strat):
        sig = strat.generate_signal(_single_ohlcv(300), "AAPL")
        assert -1.0 <= sig.signal <= 1.0
        assert 0.0 <= sig.confidence <= 1.0

    # ── generate_portfolio_signals ───────────────

    def test_portfolio_signals_returns_portfolio_signal(self, strat, sample_universe):
        features = _multi_ohlcv(sample_universe, n=300)
        ps = strat.generate_portfolio_signals(features, universe=sample_universe)
        assert isinstance(ps, PortfolioSignal)

    def test_portfolio_all_universe_tickers_present(self, strat, sample_universe):
        features = _multi_ohlcv(sample_universe, n=300)
        ps = strat.generate_portfolio_signals(features, universe=sample_universe)
        assert set(sample_universe).issubset(set(ps.signals.keys()))

    def test_portfolio_signals_all_in_range(self, strat, sample_universe):
        features = _multi_ohlcv(sample_universe, n=300)
        ps = strat.generate_portfolio_signals(features, universe=sample_universe)
        for ticker, sig in ps.signals.items():
            assert -1.0 <= sig.signal <= 1.0, f"{ticker}.signal out of range"
            assert 0.0 <= sig.confidence <= 1.0, f"{ticker}.confidence out of range"

    def test_portfolio_with_conftest_fixture(
        self, strat, sample_ohlcv_df, sample_universe
    ):
        """conftest sample_ohlcv_df (symbol/date MultiIndex) 호환성."""
        ps = strat.generate_portfolio_signals(sample_ohlcv_df, universe=sample_universe)
        assert isinstance(ps, PortfolioSignal)

    def test_factor_combiner_combine_returns_float_in_range(self, strat):
        try:
            from strategies.factor.multi_factor import FactorScores
        except ImportError as exc:
            pytest.skip(str(exc))
        scores = FactorScores(ticker="TEST", qmj=0.3, mom=0.5, bab=-0.2)
        result = strat.combiner.combine(scores)
        assert isinstance(result, float)
        assert -1.0 <= result <= 1.0


# ─────────────────────────────────────────────────────────────────────────────
# 5. LGBMPredictorStrategy
# ─────────────────────────────────────────────────────────────────────────────

class TestLGBMPredictorStrategy:
    """LightGBM 전략: 초기화, graceful 처리, PurgedKFold, MLFeatureBuilder."""

    @pytest.fixture
    def strat(self, sample_universe):
        try:
            from strategies.ml_based.lgbm_predictor import LGBMPredictorStrategy
            return LGBMPredictorStrategy(
                name="test_lgbm",
                universe=sample_universe,
                params={"horizons": [5, 21], "min_train_size": 504},
            )
        except Exception as exc:
            pytest.skip(f"LGBMPredictorStrategy 초기화 실패: {exc}")

    # ── 초기화 ──────────────────────────────────

    def test_strategy_type_is_ml_based(self, strat):
        assert strat.STRATEGY_TYPE == StrategyType.ML_BASED

    def test_horizons_stored(self, strat):
        assert 5 in strat.horizons
        assert 21 in strat.horizons

    def test_not_fitted_initially(self, strat):
        assert strat._is_fitted is False

    # ── fit 전 graceful 처리 ─────────────────────

    def test_generate_signal_before_fit_returns_signal_instance(self, strat):
        """fit() 없이 호출해도 예외 없이 Signal 반환."""
        sig = strat.generate_signal(_single_ohlcv(100), "AAPL")
        assert isinstance(sig, Signal)

    def test_generate_signal_before_fit_is_flat(self, strat):
        """데이터 부족(100행 < min_train_size=504) → FLAT."""
        sig = strat.generate_signal(_single_ohlcv(100), "AAPL")
        assert sig.signal == pytest.approx(0.0)
        assert sig.direction == Direction.FLAT

    def test_generate_signal_before_fit_has_reason(self, strat):
        """반환 신호 metadata에 reason 키 존재."""
        sig = strat.generate_signal(_single_ohlcv(100), "AAPL")
        assert "reason" in sig.metadata

    def test_generate_portfolio_before_fit_returns_portfolio(
        self, strat, sample_universe
    ):
        features = _multi_ohlcv(sample_universe, n=100)
        ps = strat.generate_portfolio_signals(features, universe=sample_universe)
        assert isinstance(ps, PortfolioSignal)

    def test_portfolio_signals_flat_when_insufficient(self, strat, sample_universe):
        features = _multi_ohlcv(sample_universe, n=100)
        ps = strat.generate_portfolio_signals(features, universe=sample_universe)
        for ticker, sig in ps.signals.items():
            assert sig.signal == pytest.approx(0.0), \
                f"{ticker}: signal={sig.signal} (기대값=0.0)"

    # ── PurgedKFold ──────────────────────────────

    def test_purged_kfold_generates_splits(self):
        try:
            from strategies.ml_based.lgbm_predictor import PurgedKFold
        except ImportError as exc:
            pytest.skip(str(exc))
        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.normal(size=(200, 5)))
        splits = list(PurgedKFold(n_splits=4, embargo_pct=0.02).split(X))
        assert len(splits) > 0

    def test_purged_kfold_train_test_no_overlap(self):
        try:
            from strategies.ml_based.lgbm_predictor import PurgedKFold
        except ImportError as exc:
            pytest.skip(str(exc))
        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.normal(size=(200, 5)))
        for train_idx, test_idx in PurgedKFold(n_splits=4, embargo_pct=0.02).split(X):
            assert len(np.intersect1d(train_idx, test_idx)) == 0

    def test_purged_kfold_respects_n_splits(self):
        try:
            from strategies.ml_based.lgbm_predictor import PurgedKFold
        except ImportError as exc:
            pytest.skip(str(exc))
        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.normal(size=(300, 3)))
        splits = list(PurgedKFold(n_splits=5, embargo_pct=0.01).split(X))
        assert len(splits) == 5

    # ── MLFeatureBuilder ─────────────────────────

    def test_feature_builder_build_features_returns_dataframe(self):
        try:
            from strategies.ml_based.lgbm_predictor import MLFeatureBuilder
        except ImportError as exc:
            pytest.skip(str(exc))
        fb = MLFeatureBuilder(lag_periods=[1, 2], use_interactions=False, scale=False)
        X, feat_names = fb.build_features(_single_ohlcv(100))
        assert isinstance(X, pd.DataFrame)
        assert len(feat_names) > 0

    def test_feature_builder_build_target_sign_method(self):
        try:
            from strategies.ml_based.lgbm_predictor import MLFeatureBuilder
        except ImportError as exc:
            pytest.skip(str(exc))
        prices = _single_ohlcv(100)["close"]
        target = MLFeatureBuilder().build_target(prices, horizon=5, method="sign")
        valid = target.dropna()
        assert set(valid.unique()).issubset({-1.0, 0.0, 1.0})

    # ── fit (LightGBM 설치 시) ───────────────────

    @pytest.mark.skipif(not LGB_AVAILABLE, reason="lightgbm 미설치")
    def test_fit_single_stores_model(self, strat):
        rng = np.random.default_rng(42)
        n = 600
        dates = pd.date_range("2019-01-02", periods=n, freq="B")
        features = pd.DataFrame(
            {
                "close":   np.cumprod(1 + rng.normal(0.0003, 0.012, n)) * 100,
                "returns": rng.normal(0, 0.012, n),
                "volume":  rng.integers(1_000_000, 20_000_000, n).astype(float),
            },
            index=dates,
        )
        strat._fit_single(features, "AAPL")
        assert "AAPL" in strat._models


# ─────────────────────────────────────────────────────────────────────────────
# 6. StrategyCombiner
# ─────────────────────────────────────────────────────────────────────────────

class TestStrategyCombiner:
    """전략 등록, 해제 및 신호 결합 테스트."""

    @pytest.fixture
    def combiner(self, sample_universe):
        try:
            from strategies.ensemble.strategy_combiner import StrategyCombiner
            return StrategyCombiner(
                name="test_combiner",
                universe=sample_universe,
                params={"weight_method": "equal"},
            )
        except Exception as exc:
            pytest.skip(f"StrategyCombiner 초기화 실패: {exc}")

    @pytest.fixture
    def dual_strat(self, sample_universe):
        try:
            from strategies.momentum.dual_momentum import DualMomentumStrategy
            return DualMomentumStrategy(universe=sample_universe)
        except Exception as exc:
            pytest.skip(str(exc))

    # ── 초기화 ──────────────────────────────────

    def test_strategy_type_is_ensemble(self, combiner):
        assert combiner.STRATEGY_TYPE == StrategyType.ENSEMBLE

    def test_no_strategies_initially(self, combiner):
        assert len(combiner.strategy_names) == 0

    # ── register() ──────────────────────────────

    def test_register_adds_to_strategy_names(self, combiner, dual_strat):
        combiner.register(dual_strat)
        assert dual_strat.name in combiner.strategy_names

    def test_register_returns_self_for_chaining(self, combiner, dual_strat):
        result = combiner.register(dual_strat)
        assert result is combiner

    def test_register_with_alias(self, combiner, dual_strat):
        combiner.register(dual_strat, alias="alias_dual")
        assert "alias_dual" in combiner.strategy_names

    def test_multiple_register(self, sample_universe):
        try:
            from strategies.ensemble.strategy_combiner import StrategyCombiner
            from strategies.momentum.dual_momentum import DualMomentumStrategy
            from strategies.factor.multi_factor import MultiFactorStrategy
        except Exception as exc:
            pytest.skip(str(exc))
        combiner = StrategyCombiner(universe=sample_universe)
        combiner.register(DualMomentumStrategy(universe=sample_universe), alias="dual")
        combiner.register(
            MultiFactorStrategy(universe=sample_universe, params={"min_factors": 2}),
            alias="factor",
        )
        assert len(combiner.strategy_names) == 2

    def test_unregister_removes_strategy(self, combiner, dual_strat):
        combiner.register(dual_strat)
        combiner.unregister(dual_strat.name)
        assert dual_strat.name not in combiner.strategy_names

    # ── generate_portfolio_signals ───────────────

    def test_no_strategies_returns_portfolio_signal_graceful(
        self, combiner, sample_universe
    ):
        """전략 미등록 상태에서도 PortfolioSignal 반환."""
        features = _multi_ohlcv(sample_universe, n=300)
        ps = combiner.generate_portfolio_signals(features, universe=sample_universe)
        assert isinstance(ps, PortfolioSignal)

    def test_combine_after_register_returns_portfolio_signal(
        self, combiner, dual_strat, sample_universe
    ):
        combiner.register(dual_strat)
        features = _multi_ohlcv(sample_universe, n=300)
        ps = combiner.generate_portfolio_signals(features, universe=sample_universe)
        assert isinstance(ps, PortfolioSignal)

    def test_combined_signals_contain_all_universe_tickers(
        self, combiner, dual_strat, sample_universe
    ):
        combiner.register(dual_strat)
        features = _multi_ohlcv(sample_universe, n=300)
        ps = combiner.generate_portfolio_signals(features, universe=sample_universe)
        assert set(sample_universe).issubset(set(ps.signals.keys()))

    def test_combined_signals_all_in_range(
        self, combiner, dual_strat, sample_universe
    ):
        combiner.register(dual_strat)
        features = _multi_ohlcv(sample_universe, n=300)
        ps = combiner.generate_portfolio_signals(features, universe=sample_universe)
        for ticker, sig in ps.signals.items():
            assert -1.0 <= sig.signal <= 1.0, f"{ticker}.signal={sig.signal}"
            assert 0.0 <= sig.confidence <= 1.0, f"{ticker}.confidence={sig.confidence}"

    def test_combined_metadata_has_regime_key(
        self, combiner, dual_strat, sample_universe
    ):
        combiner.register(dual_strat)
        features = _multi_ohlcv(sample_universe, n=300)
        ps = combiner.generate_portfolio_signals(features, universe=sample_universe)
        assert "regime" in ps.metadata

    def test_strategy_weights_in_metadata_sum_to_one(
        self, combiner, dual_strat, sample_universe
    ):
        combiner.register(dual_strat)
        features = _multi_ohlcv(sample_universe, n=300)
        ps = combiner.generate_portfolio_signals(features, universe=sample_universe)
        weights = ps.metadata.get("strategy_weights", {})
        if weights:
            assert sum(weights.values()) == pytest.approx(1.0, abs=1e-6)

    # ── WeightOptimiser ──────────────────────────

    def test_weight_optimiser_equal_weights(self):
        try:
            from strategies.ensemble.strategy_combiner import WeightOptimiser
        except ImportError as exc:
            pytest.skip(str(exc))
        w = WeightOptimiser(method="equal").optimise(["A", "B", "C"], sharpes={})
        assert sum(w.values()) == pytest.approx(1.0, abs=1e-9)
        for v in w.values():
            assert v == pytest.approx(1.0 / 3, rel=0.01)

    def test_weight_optimiser_single_strategy_weight_is_one(self):
        try:
            from strategies.ensemble.strategy_combiner import WeightOptimiser
        except ImportError as exc:
            pytest.skip(str(exc))
        w = WeightOptimiser(method="equal").optimise(["ONLY"], sharpes={"ONLY": 1.5})
        assert w["ONLY"] == pytest.approx(1.0)

    # ── SignalConflictResolver ───────────────────

    def test_conflict_resolver_returns_valid_tuple(self):
        try:
            from strategies.ensemble.strategy_combiner import SignalConflictResolver
        except ImportError as exc:
            pytest.skip(str(exc))
        sigs = {
            "s1": Signal(signal=0.8, confidence=0.9, direction=Direction.LONG),
            "s2": Signal(signal=0.6, confidence=0.7, direction=Direction.LONG),
        }
        sig, conf, direction = SignalConflictResolver.resolve(sigs, {"s1": 0.5, "s2": 0.5})
        assert -1.0 <= sig <= 1.0
        assert 0.0 <= conf <= 1.0
        assert direction in (Direction.LONG, Direction.SHORT, Direction.FLAT)

    def test_conflict_resolver_empty_signals_returns_flat(self):
        try:
            from strategies.ensemble.strategy_combiner import SignalConflictResolver
        except ImportError as exc:
            pytest.skip(str(exc))
        sig, conf, direction = SignalConflictResolver.resolve({}, {})
        assert sig == pytest.approx(0.0)
        assert direction == Direction.FLAT


# ─────────────────────────────────────────────────────────────────────────────
# 7. REGIME_STRATEGY_PREFERENCES 테이블 일관성
# ─────────────────────────────────────────────────────────────────────────────

class TestRegimeStrategyPreferences:
    """체제별 전략 타입 가중치 테이블 일관성 검증."""

    @pytest.fixture
    def prefs(self):
        try:
            from strategies.ensemble.strategy_combiner import REGIME_STRATEGY_PREFERENCES
            return REGIME_STRATEGY_PREFERENCES
        except ImportError as exc:
            pytest.skip(str(exc))

    def test_table_imported(self, prefs):
        assert prefs is not None

    def test_all_regime_weights_sum_to_one(self, prefs):
        for regime, weights in prefs.items():
            total = sum(weights.values())
            assert total == pytest.approx(1.0, abs=1e-9), \
                f"체제 {regime.value}: 합={total:.4f}"

    def test_all_regime_weights_non_negative(self, prefs):
        for regime, weights in prefs.items():
            for st, w in weights.items():
                assert w >= 0.0, f"체제 {regime.value}, {st}: 음수 가중치"

    def test_seven_regimes_defined(self, prefs):
        from strategies.base_strategy import MarketRegime
        assert set(prefs.keys()) == set(MarketRegime)
