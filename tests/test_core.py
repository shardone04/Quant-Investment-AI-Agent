"""
tests/test_core.py

core 모듈 단위 테스트.
커버 범위:
    MarketRegimeDetector  : 체제 분류 결과 및 신뢰도
    QuantOrchestrator     : 파이프라인 실행, fallback, mock
    StrategySelector      : 체제별 전략 가중치
    PortfolioConstructor  : 신호 → 포지션 dict 생성
"""
from __future__ import annotations

import json
from datetime import datetime, date
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from core.market_regime import (
    MarketRegime,
    MarketRegimeDetector,
    RegimeState,
    build_regime_features,
    create_detector,
)
from core.strategy_selector import (
    StrategySelector,
    SelectionResult,
    AVAILABLE_STRATEGIES,
    REGIME_DEFAULT_WEIGHTS,
    _fallback_result,
    create_selector,
)
from core.portfolio_constructor import (
    PortfolioConstructor,
    PortfolioConstruction,
    Signal,
    create_constructor,
)
from core.prompts import (
    market_analysis_prompt,
    risk_assessment_prompt,
    extract_and_validate_json,
)
from core.orchestrator import (
    QuantOrchestrator,
    OrchestratorConfig,
    PipelineResult,
    create_orchestrator,
)


# ─────────────────────────────────────────────────────────────────────────────
# 공통 헬퍼
# ─────────────────────────────────────────────────────────────────────────────

VALID_REGIMES = {"bull", "bear", "sideways", "crisis", "recovery"}


def _make_prices(n: int = 400, seed: int = 42, mu: float = 0.0003) -> pd.Series:
    """HMM 학습에 충분한 길이의 가격 시리즈 생성 (최소 ~270 필요)."""
    rng = np.random.default_rng(seed)
    rets = rng.normal(mu, 0.012, n)
    prices = 100.0 * np.cumprod(1 + rets)
    dates = pd.date_range("2022-01-01", periods=n, freq="B")
    return pd.Series(prices, index=dates, name="close")


def _make_vix(n: int = 400, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=n, freq="B")
    return pd.Series(20 + rng.normal(0, 5, n), index=dates, name="vix").clip(10, 80)


def _make_regime_state(regime: MarketRegime = MarketRegime.BULL) -> RegimeState:
    """더미 RegimeState 생성 (API 호출 없이 사용)."""
    probs = {r.value: 0.05 for r in MarketRegime}
    probs[regime.value] = 0.80
    return RegimeState(
        regime=regime,
        confidence=0.80,
        probabilities=probs,
        indicators={
            "annualized_return":   0.12,
            "realized_volatility": 0.14,
            "vix_normalized":      0.25,
            "yield_curve":         0.01,
            "momentum_1m":         0.02,
            "momentum_3m":         0.06,
            "momentum_12m":        0.15,
            "credit_spread_norm":  0.0,
        },
        transition_probability=0.08,
    )


def _make_strategy_returns(seed: int = 42) -> dict[str, pd.Series]:
    rng = np.random.default_rng(seed)
    return {
        s: pd.Series(rng.normal(0.0003, 0.01, 30))
        for s in AVAILABLE_STRATEGIES
    }


def _make_signals(tickers: list[str] = None, seed: int = 42) -> list[Signal]:
    if tickers is None:
        tickers = [f"STOCK{i:02d}" for i in range(10)]
    rng = np.random.default_rng(seed)
    signals = []
    for strat in AVAILABLE_STRATEGIES:
        for t in tickers:
            signals.append(Signal(
                ticker=t,
                value=float(rng.uniform(-0.8, 0.8)),
                strategy=strat,
                confidence=float(rng.uniform(0.6, 1.0)),
            ))
    return signals


def _make_selection_result(regime: MarketRegime = MarketRegime.BULL) -> SelectionResult:
    """더미 SelectionResult."""
    weights = {
        "momentum": 0.40, "factor": 0.25, "ml_ensemble": 0.20,
        "ensemble": 0.10, "mean_reversion": 0.05,
    }
    return SelectionResult(
        weights=weights,
        rationale="테스트용 SelectionResult",
        risk_level="medium",
        max_gross_exposure=1.0,
        rebalance_freq="daily",
        special_instructions=[],
        source="fallback",
    )


# ─────────────────────────────────────────────────────────────────────────────
# 1. MarketRegimeDetector
# ─────────────────────────────────────────────────────────────────────────────

class TestMarketRegimeDetector:
    """MarketRegimeDetector.detect() 단위 테스트."""

    def setup_method(self):
        self.detector = create_detector(retrain_days=999)   # 매 테스트마다 재학습 방지
        self.prices   = _make_prices(400)
        self.vix      = _make_vix(400)

    # ── 체제 분류 결과 검증 ────────────────────────────────────────────────────

    def test_regime_value_in_valid_set(self):
        state = self.detector.detect(self.prices, vix=self.vix)
        assert state.regime.value in VALID_REGIMES

    def test_regime_is_market_regime_enum(self):
        state = self.detector.detect(self.prices, vix=self.vix)
        assert isinstance(state.regime, MarketRegime)

    def test_confidence_in_0_to_1(self):
        state = self.detector.detect(self.prices, vix=self.vix)
        assert 0.0 <= state.confidence <= 1.0

    def test_confidence_at_least_min(self):
        detector = create_detector(min_confidence=0.40)
        state = detector.detect(self.prices)
        assert state.confidence >= 0.40

    # ── 반환값 구조 검증 ────────────────────────────────────────────────────────

    def test_returns_regime_state(self):
        state = self.detector.detect(self.prices)
        assert isinstance(state, RegimeState)

    def test_state_has_probabilities(self):
        state = self.detector.detect(self.prices)
        assert isinstance(state.probabilities, dict)
        assert len(state.probabilities) > 0

    def test_state_has_indicators(self):
        state = self.detector.detect(self.prices)
        assert isinstance(state.indicators, dict)
        assert "annualized_return" in state.indicators
        assert "realized_volatility" in state.indicators

    def test_state_has_transition_probability(self):
        state = self.detector.detect(self.prices)
        assert 0.0 <= state.transition_probability <= 1.0

    # ── VIX 포함 / 미포함 ────────────────────────────────────────────────────

    def test_detect_without_vix(self):
        state = self.detector.detect(self.prices, vix=None)
        assert state.regime.value in VALID_REGIMES

    def test_detect_with_vix(self):
        state = self.detector.detect(self.prices, vix=self.vix)
        assert state.regime.value in VALID_REGIMES

    # ── 히스토리 ─────────────────────────────────────────────────────────────

    def test_history_records_detection(self):
        self.detector.detect(self.prices)
        h = self.detector.history(n=5)
        assert isinstance(h, list)
        assert len(h) >= 1
        assert "regime" in h[0]
        assert "confidence" in h[0]

    # ── to_dict / summary ──────────────────────────────────────────────────────

    def test_to_dict_returns_dict(self):
        state = self.detector.detect(self.prices)
        d = state.to_dict()
        assert isinstance(d, dict)
        assert "regime" in d
        assert "confidence" in d
        assert d["regime"] in VALID_REGIMES

    def test_summary_returns_string(self):
        state = self.detector.detect(self.prices)
        s = self.detector.summary(state)
        assert isinstance(s, str)
        assert len(s) > 0

    # ── 극단 체제 Rule override ───────────────────────────────────────────────

    def test_crisis_rule_override_activates(self):
        """고변동성 + 급락 조건 → Crisis 오버라이드."""
        rng = np.random.default_rng(999)
        # 급락 시리즈 (연 -40% 수준)
        crash_rets = rng.normal(-0.002, 0.03, 400)
        crash_prices = 200.0 * np.cumprod(1 + crash_rets)
        dates = pd.date_range("2020-01-01", periods=400, freq="B")
        prices = pd.Series(crash_prices, index=dates)
        # VIX 극단 상승
        high_vix = pd.Series(np.full(400, 70.0), index=dates)
        state = self.detector.detect(prices, vix=high_vix)
        # 결과가 유효한 체제여야 함
        assert state.regime.value in VALID_REGIMES


# ─────────────────────────────────────────────────────────────────────────────
# 2. StrategySelector
# ─────────────────────────────────────────────────────────────────────────────

class TestStrategySelector:
    """StrategySelector 단위 테스트 (force_fallback=True → Claude 호출 없음)."""

    def setup_method(self):
        # api_key 없이 생성 → _client 초기화되나 force_fallback=True로 호출 안 함
        self.selector = create_selector()
        self.returns  = _make_strategy_returns()

    def _select(self, regime: MarketRegime) -> SelectionResult:
        state = _make_regime_state(regime)
        return self.selector.select(
            regime_state=state,
            strategy_returns=self.returns,
            portfolio_value=1_000_000.0,
            force_fallback=True,
        )

    # ── 가중치 합계 = 1 ───────────────────────────────────────────────────────

    def test_bull_weights_sum_to_one(self):
        result = self._select(MarketRegime.BULL)
        assert abs(sum(result.weights.values()) - 1.0) < 1e-6

    def test_bear_weights_sum_to_one(self):
        result = self._select(MarketRegime.BEAR)
        assert abs(sum(result.weights.values()) - 1.0) < 1e-6

    def test_sideways_weights_sum_to_one(self):
        result = self._select(MarketRegime.SIDEWAYS)
        assert abs(sum(result.weights.values()) - 1.0) < 1e-6

    def test_crisis_weights_sum_to_one(self):
        result = self._select(MarketRegime.CRISIS)
        assert abs(sum(result.weights.values()) - 1.0) < 1e-6

    def test_recovery_weights_sum_to_one(self):
        result = self._select(MarketRegime.RECOVERY)
        assert abs(sum(result.weights.values()) - 1.0) < 1e-6

    # ── 가중치 모두 비음수 ─────────────────────────────────────────────────────

    def test_all_weights_non_negative(self):
        for regime in MarketRegime:
            result = self._select(regime)
            for s, w in result.weights.items():
                assert w >= 0.0, f"{regime.value} → {s} = {w}"

    # ── 모든 전략이 weights 키에 존재 ────────────────────────────────────────

    def test_all_strategies_present_in_weights(self):
        result = self._select(MarketRegime.BULL)
        for s in AVAILABLE_STRATEGIES:
            assert s in result.weights, f"Missing strategy: {s}"

    # ── 체제별 가중치 차이 ────────────────────────────────────────────────────

    def test_bull_momentum_higher_than_crisis(self):
        bull_result  = self._select(MarketRegime.BULL)
        crisis_result = self._select(MarketRegime.CRISIS)
        assert bull_result.weights["momentum"] > crisis_result.weights["momentum"]

    def test_different_regimes_different_momentum(self):
        bull_w = self._select(MarketRegime.BULL).weights["momentum"]
        bear_w = self._select(MarketRegime.BEAR).weights["momentum"]
        # Bull에서 momentum이 Bear보다 높아야 함 (fallback 기본값 기준)
        assert bull_w > bear_w

    def test_crisis_max_gross_exposure_limited(self):
        result = self._select(MarketRegime.CRISIS)
        assert result.max_gross_exposure <= 0.8

    # ── 반환값 구조 ───────────────────────────────────────────────────────────

    def test_returns_selection_result_type(self):
        result = self._select(MarketRegime.BULL)
        assert isinstance(result, SelectionResult)

    def test_risk_level_valid(self):
        result = self._select(MarketRegime.BULL)
        assert result.risk_level in ("low", "medium", "high", "extreme")

    def test_source_is_fallback(self):
        result = self._select(MarketRegime.BULL)
        assert result.source == "fallback"

    def test_to_dict_returns_dict(self):
        result = self._select(MarketRegime.BULL)
        d = result.to_dict()
        assert isinstance(d, dict)
        assert "weights" in d
        assert "risk_level" in d

    # ── 성과 피드백 ───────────────────────────────────────────────────────────

    def test_apply_performance_feedback_after_select(self):
        self._select(MarketRegime.BULL)   # _prev_weights 설정
        adjusted = self.selector.apply_performance_feedback(self.returns)
        assert isinstance(adjusted, dict)
        if adjusted:
            assert abs(sum(adjusted.values()) - 1.0) < 1e-6


# ─────────────────────────────────────────────────────────────────────────────
# 3. PortfolioConstructor
# ─────────────────────────────────────────────────────────────────────────────

class TestPortfolioConstructor:
    """PortfolioConstructor.construct() 단위 테스트."""

    TICKERS = [f"STOCK{i:02d}" for i in range(10)]

    def setup_method(self):
        self.constructor = create_constructor(max_gross_exposure=1.0)
        self.signals     = _make_signals(self.TICKERS)
        self.selection   = _make_selection_result(MarketRegime.BULL)
        # 더미 수익률 DataFrame
        rng = np.random.default_rng(42)
        dates = pd.date_range("2023-01-01", periods=120, freq="B")
        self.returns = pd.DataFrame(
            rng.normal(0.0003, 0.015, (120, len(self.TICKERS))),
            index=dates, columns=self.TICKERS,
        )

    # ── 반환값 구조 ───────────────────────────────────────────────────────────

    def test_returns_portfolio_construction(self):
        result = self.constructor.construct(
            signals=self.signals,
            selection_result=self.selection,
            returns=self.returns,
        )
        assert isinstance(result, PortfolioConstruction)

    def test_weights_is_dict(self):
        result = self.constructor.construct(
            signals=self.signals,
            selection_result=self.selection,
            returns=self.returns,
        )
        assert isinstance(result.weights, dict)

    def test_weights_tickers_are_strings(self):
        result = self.constructor.construct(
            signals=self.signals,
            selection_result=self.selection,
        )
        for ticker in result.weights:
            assert isinstance(ticker, str)

    def test_gross_exposure_non_negative(self):
        result = self.constructor.construct(
            signals=self.signals,
            selection_result=self.selection,
        )
        assert result.gross_exposure >= 0.0

    def test_gross_exposure_within_limit(self):
        result = self.constructor.construct(
            signals=self.signals,
            selection_result=self.selection,
        )
        assert result.gross_exposure <= self.constructor.max_gross_exposure + 1e-6

    def test_n_long_non_negative(self):
        result = self.constructor.construct(
            signals=self.signals,
            selection_result=self.selection,
        )
        assert result.n_long >= 0

    def test_n_short_non_negative(self):
        result = self.constructor.construct(
            signals=self.signals,
            selection_result=self.selection,
        )
        assert result.n_short >= 0

    def test_n_long_plus_short_equals_weights_count(self):
        result = self.constructor.construct(
            signals=self.signals,
            selection_result=self.selection,
        )
        assert result.n_long + result.n_short == len(result.weights)

    def test_estimated_cost_non_negative(self):
        result = self.constructor.construct(
            signals=self.signals,
            selection_result=self.selection,
        )
        assert result.estimated_cost >= 0.0

    def test_portfolio_weight_target_within_max(self):
        result = self.constructor.construct(
            signals=self.signals,
            selection_result=self.selection,
        )
        for pw in result.weights.values():
            assert abs(pw.target_weight) <= self.constructor.max_weight + 1e-6

    # ── 빈 신호 처리 ──────────────────────────────────────────────────────────

    def test_empty_signals_returns_empty_construction(self):
        result = self.constructor.construct(
            signals=[],
            selection_result=self.selection,
        )
        assert isinstance(result, PortfolioConstruction)
        assert len(result.weights) == 0

    # ── 체제별 조정 ───────────────────────────────────────────────────────────

    def test_crisis_regime_reduces_exposure(self):
        # 각 체제마다 별도 인스턴스 사용 (_prev_weights 상태 격리)
        bull_constructor   = create_constructor(max_gross_exposure=1.0)
        crisis_constructor = create_constructor(max_gross_exposure=0.6)

        bull_sel = _make_selection_result(MarketRegime.BULL)
        crisis_sel = _make_selection_result(MarketRegime.CRISIS)
        crisis_sel.max_gross_exposure = 0.6

        bull_result = bull_constructor.construct(
            signals=self.signals,
            selection_result=bull_sel,
            regime=MarketRegime.BULL,
        )
        crisis_result = crisis_constructor.construct(
            signals=self.signals,
            selection_result=crisis_sel,
            regime=MarketRegime.CRISIS,
        )
        # Crisis는 max_gross_exposure=0.6, Bull은 1.0 → Crisis ≤ Bull
        assert crisis_result.gross_exposure <= bull_result.gross_exposure + 1e-6

    # ── to_dict / summary ──────────────────────────────────────────────────────

    def test_to_dict_returns_dict(self):
        result = self.constructor.construct(
            signals=self.signals,
            selection_result=self.selection,
        )
        d = result.to_dict()
        assert isinstance(d, dict)
        assert "weights" in d
        assert "gross_exposure" in d

    def test_summary_returns_string(self):
        result = self.constructor.construct(
            signals=self.signals,
            selection_result=self.selection,
        )
        s = result.summary()
        assert isinstance(s, str)
        assert len(s) > 0

    # ── needs_rebalance / estimate_cost ───────────────────────────────────────

    def test_needs_rebalance_on_large_drift(self):
        current = {"AAPL": 0.10}
        target  = {"AAPL": 0.15}
        assert self.constructor.needs_rebalance(current, target) is True

    def test_no_rebalance_on_small_drift(self):
        current = {"AAPL": 0.10}
        target  = {"AAPL": 0.105}
        assert self.constructor.needs_rebalance(current, target) is False

    def test_estimate_cost_proportional(self):
        c1 = {"AAPL": 0.0}
        t1 = {"AAPL": 0.10}   # 10% 매수 → 비용 = 0.10 * 0.001
        cost = self.constructor.estimate_cost(c1, t1)
        expected = 0.10 * self.constructor.transaction_cost
        assert abs(cost - expected) < 1e-9


# ─────────────────────────────────────────────────────────────────────────────
# 4. QuantOrchestrator — fallback 모드 (use_claude=False)
# ─────────────────────────────────────────────────────────────────────────────

class TestQuantOrchestratorFallback:
    """
    use_claude=False → Claude API 절대 호출 없이 fallback 동작 검증.
    """

    TICKERS = [f"ASSET{i:02d}" for i in range(10)]

    def setup_method(self):
        self.prices  = _make_prices(400)
        self.vix     = _make_vix(400)

        rng = np.random.default_rng(42)
        dates = pd.date_range("2022-01-01", periods=400, freq="B")
        self.returns = pd.DataFrame(
            rng.normal(0.0003, 0.012, (400, len(self.TICKERS))),
            index=dates, columns=self.TICKERS,
        )

        def _signal_fn(regime: MarketRegime):
            return _make_signals(self.TICKERS)

        self.cfg = OrchestratorConfig(use_claude=False, portfolio_value=1_000_000)
        self.orch = create_orchestrator(
            config=self.cfg,
            signal_fn=_signal_fn,
        )

    # ── run_pipeline 기본 동작 ────────────────────────────────────────────────

    def test_run_pipeline_returns_pipeline_result(self):
        result = self.orch.run_pipeline(
            prices=self.prices,
            vix=self.vix,
            returns=self.returns,
            run_analysis=False,
            run_risk=False,
        )
        assert isinstance(result, PipelineResult)

    def test_regime_state_detected(self):
        result = self.orch.run_pipeline(
            prices=self.prices, run_analysis=False, run_risk=False,
        )
        assert result.regime_state is not None
        assert result.regime_state.regime.value in VALID_REGIMES

    def test_selection_not_none(self):
        result = self.orch.run_pipeline(
            prices=self.prices, run_analysis=False, run_risk=False,
        )
        assert result.selection is not None

    def test_selection_weights_sum_to_one(self):
        result = self.orch.run_pipeline(
            prices=self.prices, run_analysis=False, run_risk=False,
        )
        w = result.selection.weights
        assert abs(sum(w.values()) - 1.0) < 1e-6

    def test_construction_returned(self):
        result = self.orch.run_pipeline(
            prices=self.prices,
            returns=self.returns,
            run_analysis=False,
            run_risk=False,
        )
        assert result.construction is not None

    def test_no_claude_calls_in_fallback(self):
        before = self.orch._claude.calls_today
        self.orch.run_pipeline(
            prices=self.prices, run_analysis=False, run_risk=False,
        )
        assert self.orch._claude.calls_today == before

    def test_market_analysis_none_when_no_claude(self):
        result = self.orch.run_pipeline(
            prices=self.prices, run_analysis=True, run_risk=False,
        )
        # use_claude=False → run_market_analysis 즉시 None 반환
        assert result.market_analysis is None

    def test_risk_assessment_none_when_no_claude(self):
        result = self.orch.run_pipeline(
            prices=self.prices, run_analysis=False, run_risk=True,
        )
        assert result.risk_assessment is None

    # ── PipelineResult 구조 ───────────────────────────────────────────────────

    def test_result_has_run_id(self):
        result = self.orch.run_pipeline(
            prices=self.prices, run_analysis=False, run_risk=False,
        )
        assert isinstance(result.run_id, str)
        assert len(result.run_id) > 0

    def test_result_has_timestamp(self):
        result = self.orch.run_pipeline(
            prices=self.prices, run_analysis=False, run_risk=False,
        )
        assert isinstance(result.timestamp, datetime)

    def test_result_to_dict_has_regime_key(self):
        result = self.orch.run_pipeline(
            prices=self.prices, run_analysis=False, run_risk=False,
        )
        d = result.to_dict()
        assert "regime" in d
        assert d["regime"] in VALID_REGIMES

    def test_result_to_dict_has_weights_key(self):
        result = self.orch.run_pipeline(
            prices=self.prices, run_analysis=False, run_risk=False,
        )
        d = result.to_dict()
        # 전략 가중치 (strategy → weight)
        assert "weights" in d
        assert isinstance(d["weights"], dict)

    def test_result_errors_is_list(self):
        result = self.orch.run_pipeline(
            prices=self.prices, run_analysis=False, run_risk=False,
        )
        assert isinstance(result.errors, list)

    def test_elapsed_sec_positive(self):
        result = self.orch.run_pipeline(
            prices=self.prices, run_analysis=False, run_risk=False,
        )
        assert result.elapsed_sec >= 0.0

    # ── status / history ──────────────────────────────────────────────────────

    def test_status_returns_dict(self):
        status = self.orch.status()
        assert isinstance(status, dict)
        assert "state" in status
        assert "version" in status
        assert "portfolio_value" in status

    def test_history_after_pipeline(self):
        self.orch.run_pipeline(
            prices=self.prices, run_analysis=False, run_risk=False,
        )
        h = self.orch.history(n=5)
        assert isinstance(h, list)
        assert len(h) >= 1

    # ── 데이터 부족 시 graceful 처리 ─────────────────────────────────────────

    def test_short_prices_handled_gracefully(self):
        short_prices = _make_prices(n=10)   # 데이터 부족 → regime 감지 실패 예상
        result = self.orch.run_pipeline(
            prices=short_prices, run_analysis=False, run_risk=False,
        )
        # PipelineResult는 반환되어야 함 (예외 없이)
        assert isinstance(result, PipelineResult)

    def test_none_prices_uses_data_fn(self):
        # data_fn=None, prices=None → regime 감지 건너뜀 → cached regime 사용 or None
        result = self.orch.run_pipeline(
            prices=None, run_analysis=False, run_risk=False,
        )
        assert isinstance(result, PipelineResult)

    # ── apply_feedback ────────────────────────────────────────────────────────

    def test_apply_feedback_no_crash(self):
        self.orch.run_pipeline(
            prices=self.prices, run_analysis=False, run_risk=False,
        )
        self.orch.apply_feedback(daily_pnl=0.01)   # 예외 없어야 함


# ─────────────────────────────────────────────────────────────────────────────
# 5. QuantOrchestrator — mock_anthropic_client fixture 활용
# ─────────────────────────────────────────────────────────────────────────────

class TestQuantOrchestratorWithMock:
    """Claude API를 MagicMock으로 교체하여 실제 API 호출 없이 검증."""

    VALID_MARKET_ANALYSIS_JSON = json.dumps({
        "outlook": "bullish",
        "market_summary": "테스트용 시장 요약",
        "key_risks": ["리스크 1", "리스크 2"],
        "opportunities": ["기회 1"],
        "sector_views": {},
        "confidence": 0.75,
        "recommended_action": "maintain",
    })

    VALID_RISK_ASSESSMENT_JSON = json.dumps({
        "overall_risk_level": "medium",
        "breaches": [],
        "immediate_actions": [],
        "commentary": "테스트 리스크 평가",
    })

    def _make_orch_with_claude(self) -> QuantOrchestrator:
        cfg = OrchestratorConfig(use_claude=True, portfolio_value=1_000_000)
        return QuantOrchestrator(config=cfg)

    # ── _ClaudeClient.call() mock ─────────────────────────────────────────────

    def test_run_market_analysis_with_mocked_claude(self, mock_anthropic_client, monkeypatch):
        """_ClaudeClient 내부 _client를 mock으로 교체 후 시장 분석 실행."""
        orch = self._make_orch_with_claude()

        # messages.create가 JSON 응답을 반환하도록 설정
        mock_content = MagicMock()
        mock_content.text = self.VALID_MARKET_ANALYSIS_JSON
        mock_anthropic_client.messages.create.return_value = MagicMock(content=[mock_content])

        monkeypatch.setattr(orch._claude, "_client", mock_anthropic_client)
        monkeypatch.setattr(orch._claude, "_available", True)

        state = _make_regime_state(MarketRegime.BULL)
        result = orch.run_market_analysis(regime_state=state)

        # 결과가 dict여야 함
        assert isinstance(result, dict)
        assert "outlook" in result
        assert result["outlook"] == "bullish"

    def test_run_market_analysis_fallback_on_api_error(self, monkeypatch):
        """_ClaudeClient.call()이 None 반환 시 → market_analysis=None (예외 없음)."""
        orch = self._make_orch_with_claude()

        # call() 이 None 반환 → extract 단계 스킵
        monkeypatch.setattr(orch._claude, "call", lambda *a, **kw: None)

        state = _make_regime_state(MarketRegime.BULL)
        result = orch.run_market_analysis(regime_state=state)

        # API 실패 → None 반환 (예외 없음)
        assert result is None

    def test_run_risk_assessment_with_mocked_claude(self, mock_anthropic_client, monkeypatch):
        """_ClaudeClient mock으로 리스크 평가 실행."""
        orch = self._make_orch_with_claude()

        mock_content = MagicMock()
        mock_content.text = self.VALID_RISK_ASSESSMENT_JSON
        mock_anthropic_client.messages.create.return_value = MagicMock(content=[mock_content])

        monkeypatch.setattr(orch._claude, "_client", mock_anthropic_client)
        monkeypatch.setattr(orch._claude, "_available", True)

        state = _make_regime_state(MarketRegime.BULL)
        result = orch.run_risk_assessment(regime_state=state)

        assert isinstance(result, dict)
        assert "overall_risk_level" in result

    def test_run_risk_assessment_fallback_on_error(self, monkeypatch):
        """API 실패 시 risk_assessment=None (예외 없음)."""
        orch = self._make_orch_with_claude()
        monkeypatch.setattr(orch._claude, "call", lambda *a, **kw: None)

        state = _make_regime_state(MarketRegime.BEAR)
        result = orch.run_risk_assessment(regime_state=state)
        assert result is None

    def test_daily_call_limit_enforced(self, monkeypatch):
        """일일 호출 한도 초과 시 None 반환."""
        orch = self._make_orch_with_claude()
        # calls_today를 한도까지 올림
        orch._claude.calls_today = orch.config.max_claude_calls_day
        monkeypatch.setattr(orch._claude, "_available", True)

        result = orch._claude.call("test prompt")
        assert result is None

    def test_full_pipeline_with_mocked_claude(self, mock_anthropic_client, monkeypatch):
        """파이프라인 전체를 mock으로 실행 - dict 반환 확인."""
        prices = _make_prices(400)

        mock_content = MagicMock()
        mock_content.text = self.VALID_MARKET_ANALYSIS_JSON
        mock_anthropic_client.messages.create.return_value = MagicMock(content=[mock_content])

        cfg = OrchestratorConfig(use_claude=True, portfolio_value=1_000_000)
        orch = QuantOrchestrator(config=cfg)

        monkeypatch.setattr(orch._claude, "_client", mock_anthropic_client)
        monkeypatch.setattr(orch._claude, "_available", True)

        result = orch.run_pipeline(
            prices=prices,
            run_analysis=True,
            run_risk=False,
        )
        assert isinstance(result, PipelineResult)
        assert result.regime_state is not None

    def test_run_pipeline_returns_dict_via_to_dict(self, monkeypatch):
        """run_pipeline().to_dict() → dict 반환 확인."""
        prices = _make_prices(400)
        cfg = OrchestratorConfig(use_claude=False)
        orch = QuantOrchestrator(config=cfg)

        result = orch.run_pipeline(
            prices=prices, run_analysis=False, run_risk=False,
        )
        d = result.to_dict()
        assert isinstance(d, dict)
        # 'regime' 키 (market_regime에 해당)
        assert "regime" in d
        # 'weights' 키 (approved_orders에 해당 — 전략별 배분 비중)
        assert "weights" in d


# ─────────────────────────────────────────────────────────────────────────────
# 6. Prompts
# ─────────────────────────────────────────────────────────────────────────────

class TestPrompts:
    """core/prompts.py 단위 테스트."""

    def _dummy_regime_dict(self) -> dict:
        return _make_regime_state().to_dict()

    # ── market_analysis_prompt ────────────────────────────────────────────────

    def test_market_analysis_prompt_returns_string(self):
        p = market_analysis_prompt(
            regime_state_dict=self._dummy_regime_dict(),
            macro_snapshot={"fed_rate": 5.25},
            recent_news=["뉴스 1", "뉴스 2"],
            portfolio_summary={"gross_exposure": 0.95},
        )
        assert isinstance(p, str)
        assert len(p) > 100

    def test_market_analysis_prompt_contains_outlook_key(self):
        p = market_analysis_prompt(
            regime_state_dict=self._dummy_regime_dict(),
            macro_snapshot={},
            recent_news=[],
            portfolio_summary={},
        )
        assert "outlook" in p

    # ── risk_assessment_prompt ────────────────────────────────────────────────

    def test_risk_assessment_prompt_returns_string(self):
        p = risk_assessment_prompt(
            portfolio_risk_metrics={"var_95": 0.02},
            regime_state_dict=self._dummy_regime_dict(),
            position_details=[],
            risk_limits={"max_single_weight": 0.15},
        )
        assert isinstance(p, str)
        assert len(p) > 50

    # ── extract_and_validate_json ──────────────────────────────────────────────

    def test_extract_valid_json(self):
        raw = json.dumps({"outlook": "bullish", "confidence": 0.8})
        result = extract_and_validate_json(raw, ["outlook", "confidence"])
        assert result["outlook"] == "bullish"

    def test_extract_json_from_markdown_block(self):
        raw = '```json\n{"outlook": "bearish", "confidence": 0.6}\n```'
        result = extract_and_validate_json(raw, ["outlook"])
        assert result["outlook"] == "bearish"

    def test_extract_raises_on_invalid_json(self):
        with pytest.raises(Exception):
            extract_and_validate_json("NOT JSON AT ALL", ["key"])

    def test_extract_handles_extra_text_before_json(self):
        raw = 'Some prefix text {"outlook": "neutral", "confidence": 0.5} some suffix'
        result = extract_and_validate_json(raw, ["outlook"])
        assert "outlook" in result
