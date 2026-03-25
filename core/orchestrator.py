from __future__ import annotations
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))

import argparse
import json
import logging
import os
import signal
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Callable, Optional

import numpy as np
import pandas as pd

from core.market_regime import (
    MarketRegime, MarketRegimeDetector, RegimeState,
    NumpyEncoder, create_detector,
)
from core.strategy_selector import (
    SelectionResult, StrategySelector, StrategyPerformance,
    AVAILABLE_STRATEGIES, create_selector,
)
from core.portfolio_constructor import (
    Signal, PortfolioConstruction, PortfolioConstructor,
    create_constructor,
)
from core.prompts import (
    market_analysis_prompt, risk_assessment_prompt,
    performance_review_prompt, anomaly_detection_prompt,
    extract_and_validate_json,
)

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────

VERSION               = "1.0.0"
DEFAULT_PORTFOLIO_VAL = 10_000_000.0     # $10M
MARKET_OPEN_HOUR      = 9                # 09:30 ET (단순화: 9시)
MARKET_CLOSE_HOUR     = 16               # 16:00 ET
PRE_MARKET_HOUR       = 8               # 장 시작 전 분석
POST_MARKET_HOUR      = 17              # 장 마감 후 리뷰
INTRADAY_INTERVAL     = 30              # 장 중 모니터링 간격 (분)
MAX_CLAUDE_CALLS_DAY  = 50              # 일일 Claude API 호출 한도
FEEDBACK_DECAY        = 0.05            # 성과 피드백 감쇠율
ANOMALY_VOL_THRESHOLD = 3.0             # 이상 변동성 기준 (Z-score)


# ─────────────────────────────────────────────
# Enums & DataClasses
# ─────────────────────────────────────────────

class OrchestratorState(str, Enum):
    IDLE       = "idle"
    PRE_MARKET = "pre_market"
    INTRADAY   = "intraday"
    POST_MARKET = "post_market"
    EMERGENCY  = "emergency"
    STOPPED    = "stopped"


@dataclass
class OrchestratorConfig:
    portfolio_value:      float = DEFAULT_PORTFOLIO_VAL
    max_gross_exposure:   float = 1.0
    max_turnover:         float = 0.30
    transaction_cost:     float = 0.001
    max_weight:           float = 0.15
    min_weight:           float = 0.005
    lookback_vol:         int   = 60
    performance_window:   int   = 30
    weight_smoothing:     float = 0.3
    retrain_days:         int   = 21
    min_confidence:       float = 0.40
    intraday_interval:    int   = INTRADAY_INTERVAL
    max_claude_calls_day: int   = MAX_CLAUDE_CALLS_DAY
    feedback_decay:       float = FEEDBACK_DECAY
    use_claude:           bool  = True     # False → 항상 fallback
    log_level:            str   = "INFO"


@dataclass
class PipelineResult:
    """단일 파이프라인 실행 결과"""
    run_id:          str
    timestamp:       datetime
    regime_state:    Optional[RegimeState]
    selection:       Optional[SelectionResult]
    construction:    Optional[PortfolioConstruction]
    market_analysis: Optional[dict]
    risk_assessment: Optional[dict]
    elapsed_sec:     float
    errors:          list[str] = field(default_factory=list)
    claude_calls:    int = 0

    def to_dict(self) -> dict:
        return {
            "run_id":       self.run_id,
            "timestamp":    self.timestamp.isoformat(),
            "regime":       self.regime_state.regime.value if self.regime_state else None,
            "confidence":   self.regime_state.confidence if self.regime_state else None,
            "risk_level":   self.selection.risk_level if self.selection else None,
            "weights":      self.selection.weights if self.selection else None,
            "gross_exp":    self.construction.gross_exposure if self.construction else None,
            "n_positions":  len(self.construction.weights) if self.construction else 0,
            "outlook":      self.market_analysis.get("outlook") if self.market_analysis else None,
            "risk_flag":    self.risk_assessment.get("overall_risk_level") if self.risk_assessment else None,
            "elapsed_sec":  round(self.elapsed_sec, 2),
            "errors":       self.errors,
            "claude_calls": self.claude_calls,
        }


# ─────────────────────────────────────────────
# Claude API wrapper (Orchestrator 전용)
# ─────────────────────────────────────────────

class _ClaudeClient:
    """Orchestrator 전용 Claude 호출 + 호출 카운터"""

    MODEL      = "claude-sonnet-4-6"
    MAX_TOKENS = 2048
    RETRIES    = 3

    def __init__(self, api_key: Optional[str] = None):
        try:
            import anthropic
            self._client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
            self._available = True
        except ImportError:
            self._client = None
            self._available = False
            logger.warning("anthropic 패키지 없음 — Claude 호출 비활성화")

        self.calls_today: int = 0
        self._reset_date: datetime = datetime.utcnow().date()

    def _reset_if_new_day(self) -> None:
        today = datetime.utcnow().date()
        if today != self._reset_date:
            self.calls_today = 0
            self._reset_date = today

    def call(
        self,
        prompt: str,
        system: str = "당신은 퀀트 헤지펀드의 수석 포트폴리오 매니저입니다. 반드시 JSON으로만 응답하십시오.",
        max_daily: int = MAX_CLAUDE_CALLS_DAY,
    ) -> Optional[str]:
        self._reset_if_new_day()
        if self.calls_today >= max_daily:
            logger.warning("일일 Claude 호출 한도 도달 (%d)", max_daily)
            return None
        if not self._available or self._client is None:
            return None

        try:
            import anthropic
            for attempt in range(1, self.RETRIES + 1):
                try:
                    resp = self._client.messages.create(
                        model=self.MODEL,
                        max_tokens=self.MAX_TOKENS,
                        system=system,
                        messages=[{"role": "user", "content": prompt}],
                    )
                    self.calls_today += 1
                    return resp.content[0].text
                except anthropic.RateLimitError:
                    time.sleep(2.0 * attempt)
                except anthropic.APIError as e:
                    logger.error("Claude API 오류: %s (%d/%d)", e, attempt, self.RETRIES)
                    if attempt < self.RETRIES:
                        time.sleep(2.0)
        except Exception as e:
            logger.error("Claude 호출 예외: %s", e)
        return None


# ─────────────────────────────────────────────
# Scheduler
# ─────────────────────────────────────────────

class _Scheduler:
    """간단한 주기 스케줄러 (threading 기반)"""

    def __init__(self) -> None:
        self._jobs: list[dict] = []
        self._threads: list[threading.Thread] = []
        self._stop_event = threading.Event()

    def every(
        self,
        interval_sec: int,
        fn: Callable,
        name: str = "",
        initial_delay: int = 0,
    ) -> None:
        self._jobs.append({
            "interval":      interval_sec,
            "fn":            fn,
            "name":          name or fn.__name__,
            "initial_delay": initial_delay,
        })

    def start(self) -> None:
        self._stop_event.clear()
        for job in self._jobs:
            t = threading.Thread(
                target=self._run_loop,
                args=(job,),
                daemon=True,
                name=f"sched-{job['name']}",
            )
            t.start()
            self._threads.append(t)

    def _run_loop(self, job: dict) -> None:
        delay = job.get("initial_delay", 0)
        if delay > 0:
            self._stop_event.wait(delay)
        while not self._stop_event.is_set():
            try:
                job["fn"]()
            except Exception as e:
                logger.error("스케줄 작업 오류 [%s]: %s", job["name"], e)
            self._stop_event.wait(job["interval"])

    def stop(self) -> None:
        self._stop_event.set()


# ─────────────────────────────────────────────
# Anomaly Detector (내부 모듈)
# ─────────────────────────────────────────────

class _AnomalyDetector:
    """간단한 통계적 이상 감지"""

    def __init__(self, window: int = 20) -> None:
        self.window = window
        self._return_buffer: list[float] = []

    def update(self, daily_return: float) -> Optional[dict]:
        self._return_buffer.append(daily_return)
        if len(self._return_buffer) > self.window * 3:
            self._return_buffer.pop(0)
        if len(self._return_buffer) < self.window:
            return None

        arr  = np.array(self._return_buffer)
        mu   = arr[-self.window:].mean()
        std  = max(arr[-self.window:].std(), 0.005)   # 최소 0.5% std 보장
        z    = (daily_return - mu) / std

        if abs(z) >= ANOMALY_VOL_THRESHOLD:
            return {
                "type":         "fat_tail_return",
                "z_score":      round(float(z), 3),
                "daily_return": round(daily_return, 6),
                "threshold":    ANOMALY_VOL_THRESHOLD,
            }
        return None

    def check_correlation_breakdown(
        self, returns: pd.DataFrame, threshold: float = 0.9
    ) -> Optional[dict]:
        if len(returns) < 10:
            return None
        corr = returns.corr().values.copy()
        np.fill_diagonal(corr, 0)
        max_corr = float(np.abs(corr).max())
        if max_corr >= threshold:
            return {"type": "correlation_breakdown", "max_correlation": round(max_corr, 3)}
        return None


# ─────────────────────────────────────────────
# Main Orchestrator
# ─────────────────────────────────────────────

class QuantOrchestrator:
    """
    퀀트 AI 에이전트 메인 오케스트레이터.

    전체 파이프라인을 지휘하고 Claude API로 주기적 분석을 수행합니다.

    Parameters
    ----------
    config      : OrchestratorConfig
    api_key     : Anthropic API 키 (없으면 환경변수 ANTHROPIC_API_KEY)
    data_fn     : () → (prices: pd.Series, vix: pd.Series | None)  데이터 공급 콜백
    signal_fn   : (regime: MarketRegime) → list[Signal]             신호 공급 콜백
    returns_fn  : () → pd.DataFrame                                  수익률 공급 콜백
    """

    def __init__(
        self,
        config:     OrchestratorConfig = OrchestratorConfig(),
        api_key:    Optional[str]      = None,
        data_fn:    Optional[Callable] = None,
        signal_fn:  Optional[Callable] = None,
        returns_fn: Optional[Callable] = None,
    ) -> None:
        self.config    = config
        self.state     = OrchestratorState.IDLE
        self._run_id   = 0

        # 서브모듈 초기화
        self.regime_detector = create_detector(
            retrain_days=config.retrain_days,
            min_confidence=config.min_confidence,
        )
        self.strategy_selector = create_selector(
            api_key=api_key,
            performance_window=config.performance_window,
            weight_smoothing=config.weight_smoothing,
        )
        self.portfolio_constructor = create_constructor(
            max_weight=config.max_weight,
            min_weight=config.min_weight,
            max_gross_exposure=config.max_gross_exposure,
            max_turnover=config.max_turnover,
            transaction_cost=config.transaction_cost,
        )
        self._claude = _ClaudeClient(api_key=api_key)
        self._anomaly = _AnomalyDetector()
        self._scheduler = _Scheduler()

        # 데이터 공급 콜백
        self._data_fn    = data_fn
        self._signal_fn  = signal_fn
        self._returns_fn = returns_fn

        # 상태 캐시
        self._latest_regime:    Optional[RegimeState]         = None
        self._latest_selection: Optional[SelectionResult]     = None
        self._latest_construction: Optional[PortfolioConstruction] = None
        self._strategy_returns: dict[str, pd.Series]          = {}
        self._pipeline_history: list[PipelineResult]          = []
        self._daily_pnl:        list[float]                   = []

        logger.info("QuantOrchestrator v%s 초기화 완료", VERSION)

    # ─────────────────────────────────────────
    # 데이터 수집 헬퍼
    # ─────────────────────────────────────────

    def _get_market_data(self) -> tuple[Optional[pd.Series], Optional[pd.Series]]:
        if self._data_fn:
            try:
                return self._data_fn()
            except Exception as e:
                logger.error("data_fn 오류: %s", e)
        return None, None

    def _get_signals(self, regime: MarketRegime) -> list[Signal]:
        if self._signal_fn:
            try:
                return self._signal_fn(regime)
            except Exception as e:
                logger.error("signal_fn 오류: %s", e)
        return []

    def _get_returns(self) -> pd.DataFrame:
        if self._returns_fn:
            try:
                return self._returns_fn()
            except Exception as e:
                logger.error("returns_fn 오류: %s", e)
        return pd.DataFrame()

    # ─────────────────────────────────────────
    # STEP 1: 체제 감지
    # ─────────────────────────────────────────

    def detect_regime(
        self,
        prices: Optional[pd.Series] = None,
        vix:    Optional[pd.Series] = None,
    ) -> Optional[RegimeState]:
        if prices is None:
            prices, vix = self._get_market_data()
        if prices is None or len(prices) < 30:
            logger.warning("가격 데이터 부족 — 체제 감지 스킵")
            return self._latest_regime

        try:
            state = self.regime_detector.detect(prices=prices, vix=vix)
            self._latest_regime = state
            return state
        except Exception as e:
            logger.error("체제 감지 오류: %s", e)
            return self._latest_regime

    # ─────────────────────────────────────────
    # STEP 2: 전략 선택
    # ─────────────────────────────────────────

    def select_strategy(
        self,
        regime_state: RegimeState,
        additional_context: str = "",
    ) -> SelectionResult:
        force_fallback = not self.config.use_claude
        try:
            result = self.strategy_selector.select(
                regime_state=regime_state,
                strategy_returns=self._strategy_returns,
                portfolio_value=self.config.portfolio_value,
                additional_context=additional_context,
                force_fallback=force_fallback,
            )
            self._latest_selection = result
            return result
        except Exception as e:
            logger.error("전략 선택 오류: %s", e)
            from core.strategy_selector import _fallback_result
            return _fallback_result(regime_state.regime)

    # ─────────────────────────────────────────
    # STEP 3: 포트폴리오 구성
    # ─────────────────────────────────────────

    def construct_portfolio(
        self,
        selection: SelectionResult,
        regime:    MarketRegime,
        returns:   Optional[pd.DataFrame] = None,
    ) -> PortfolioConstruction:
        signals = self._get_signals(regime)
        if not signals:
            logger.warning("신호 없음 — 빈 포지션")
            signals = []

        if returns is None:
            returns = self._get_returns()

        current = {}
        if self._latest_construction:
            current = {t: w.target_weight
                       for t, w in self._latest_construction.weights.items()}

        try:
            construction = self.portfolio_constructor.construct(
                signals=signals,
                selection_result=selection,
                returns=returns,
                current_weights=current,
                regime=regime,
            )
            self._latest_construction = construction
            return construction
        except Exception as e:
            logger.error("포트폴리오 구성 오류: %s", e)
            return self.portfolio_constructor._empty_construction()

    # ─────────────────────────────────────────
    # STEP 4: Claude 시장 분석
    # ─────────────────────────────────────────

    def run_market_analysis(
        self,
        regime_state: RegimeState,
        macro_snapshot: Optional[dict] = None,
        recent_news: Optional[list[str]] = None,
    ) -> Optional[dict]:
        if not self.config.use_claude:
            return None

        macro   = macro_snapshot or {}
        news    = recent_news or []
        port_summary = {}
        if self._latest_construction:
            c = self._latest_construction
            port_summary = {
                "gross_exposure": round(c.gross_exposure, 3),
                "n_positions":    len(c.weights),
                "n_long":         c.n_long,
                "n_short":        c.n_short,
            }

        prompt = market_analysis_prompt(
            regime_state_dict=regime_state.to_dict(),
            macro_snapshot=macro,
            recent_news=news,
            portfolio_summary=port_summary,
        )
        raw = self._claude.call(prompt, max_daily=self.config.max_claude_calls_day)
        if not raw:
            return None
        try:
            return extract_and_validate_json(
                raw, ["outlook", "market_summary", "key_risks",
                      "confidence", "recommended_action"]
            )
        except Exception as e:
            logger.error("시장 분석 파싱 오류: %s", e)
            return None

    # ─────────────────────────────────────────
    # STEP 5: 리스크 평가
    # ─────────────────────────────────────────

    def run_risk_assessment(
        self,
        regime_state: RegimeState,
        risk_metrics: Optional[dict] = None,
    ) -> Optional[dict]:
        if not self.config.use_claude:
            return None

        metrics = risk_metrics or self._compute_portfolio_risk()
        positions = []
        if self._latest_construction:
            for t, w in list(self._latest_construction.weights.items())[:20]:
                positions.append({"ticker": t, "weight": round(w.target_weight, 4)})

        limits = {
            "max_gross_exposure": self.config.max_gross_exposure,
            "max_single_weight":  self.config.max_weight,
            "max_turnover":       self.config.max_turnover,
        }
        prompt = risk_assessment_prompt(
            portfolio_risk_metrics=metrics,
            regime_state_dict=regime_state.to_dict(),
            position_details=positions,
            risk_limits=limits,
        )
        raw = self._claude.call(prompt, max_daily=self.config.max_claude_calls_day)
        if not raw:
            return None
        try:
            result = extract_and_validate_json(
                raw, ["overall_risk_level", "breaches", "immediate_actions", "commentary"]
            )
            # red 경보 시 자동 경고
            if result.get("overall_risk_level") in ("orange", "red"):
                logger.warning("⚠ 리스크 경보: %s — %s",
                               result["overall_risk_level"], result.get("commentary", ""))
            return result
        except Exception as e:
            logger.error("리스크 평가 파싱 오류: %s", e)
            return None

    # ─────────────────────────────────────────
    # STEP 6: 성과 피드백 루프
    # ─────────────────────────────────────────

    def apply_feedback(self, daily_pnl: Optional[float] = None) -> None:
        """성과가 나쁜 전략 비중 자동 감소"""
        if daily_pnl is not None:
            self._daily_pnl.append(daily_pnl)

        if not self._strategy_returns:
            return

        adjusted = self.strategy_selector.apply_performance_feedback(
            strategy_returns=self._strategy_returns,
            decay=self.config.feedback_decay,
        )
        if adjusted:
            logger.info(
                "성과 피드백 반영: %s",
                {k: f"{v:.1%}" for k, v in adjusted.items()},
            )

    # ─────────────────────────────────────────
    # STEP 7: 이상 감지 + Claude 대응
    # ─────────────────────────────────────────

    def check_anomalies(
        self,
        daily_return: Optional[float] = None,
        returns_df:   Optional[pd.DataFrame] = None,
    ) -> Optional[dict]:
        anomalies: list[dict] = []

        if daily_return is not None:
            a = self._anomaly.update(daily_return)
            if a:
                anomalies.append(a)

        if returns_df is not None and len(returns_df) >= 10:
            a = self._anomaly.check_correlation_breakdown(returns_df.iloc[-20:])
            if a:
                anomalies.append(a)

        if not anomalies:
            return None

        logger.warning("이상 감지: %s", anomalies)

        if not self.config.use_claude:
            return {"anomalies": anomalies, "source": "rule_based"}

        market_ctx = {}
        if self._latest_regime:
            market_ctx = {"regime": self._latest_regime.regime.value,
                          "vix": self._latest_regime.indicators.get("vix_normalized")}
        port_ctx = {}
        if self._latest_construction:
            port_ctx = {"gross_exposure": self._latest_construction.gross_exposure,
                        "n_positions": len(self._latest_construction.weights)}

        prompt = anomaly_detection_prompt(
            anomalies=anomalies,
            market_context=market_ctx,
            portfolio_context=port_ctx,
        )
        raw = self._claude.call(prompt, max_daily=self.config.max_claude_calls_day)
        if not raw:
            return {"anomalies": anomalies, "source": "rule_based"}
        try:
            return extract_and_validate_json(
                raw, ["severity", "recommended_response", "specific_actions", "urgency_minutes"]
            )
        except Exception as e:
            logger.error("이상 감지 파싱 오류: %s", e)
            return {"anomalies": anomalies, "source": "rule_based"}

    # ─────────────────────────────────────────
    # 전체 파이프라인 실행
    # ─────────────────────────────────────────

    def run_pipeline(
        self,
        prices:         Optional[pd.Series]    = None,
        vix:            Optional[pd.Series]    = None,
        returns:        Optional[pd.DataFrame] = None,
        macro_snapshot: Optional[dict]         = None,
        recent_news:    Optional[list[str]]    = None,
        run_analysis:   bool                   = True,
        run_risk:       bool                   = True,
    ) -> PipelineResult:
        """
        데이터 → 피처 → 체제 → 전략 → 포트폴리오 → 리스크 전체 파이프라인.

        Parameters
        ----------
        prices         : 시장 가격 시계열
        vix            : VIX 시계열
        returns        : 종목별 수익률 DataFrame
        macro_snapshot : 거시 경제 지표 dict
        recent_news    : 최근 뉴스 리스트
        run_analysis   : True이면 Claude 시장 분석 실행
        run_risk       : True이면 Claude 리스크 평가 실행
        """
        t0 = time.time()
        self._run_id += 1
        run_id = f"run-{self._run_id:05d}-{datetime.utcnow().strftime('%H%M%S')}"
        errors: list[str] = []
        claude_calls_before = self._claude.calls_today

        logger.info("═" * 60)
        logger.info("파이프라인 시작: %s", run_id)

        # ── 1. 체제 감지 ──────────────────────────
        regime_state = None
        try:
            regime_state = self.detect_regime(prices=prices, vix=vix)
            if regime_state:
                logger.info("체제: %s (%.1f%%)", regime_state.regime.value,
                            regime_state.confidence * 100)
        except Exception as e:
            errors.append(f"regime: {e}")
            logger.error("체제 감지 실패: %s", e)

        if regime_state is None:
            regime_state = self._latest_regime
        if regime_state is None:
            errors.append("regime_state 없음 — 파이프라인 중단")
            return PipelineResult(
                run_id=run_id, timestamp=datetime.utcnow(),
                regime_state=None, selection=None, construction=None,
                market_analysis=None, risk_assessment=None,
                elapsed_sec=time.time() - t0, errors=errors,
            )

        # ── 2. 전략 선택 ──────────────────────────
        selection = None
        try:
            ctx = ""
            if macro_snapshot:
                ctx = f"Fed Rate={macro_snapshot.get('fed_rate','?')}, CPI={macro_snapshot.get('cpi_yoy','?')}"
            selection = self.select_strategy(regime_state, additional_context=ctx)
            logger.info("전략 가중치: %s",
                        {k: f"{v:.0%}" for k, v in selection.weights.items() if v > 0.01})
        except Exception as e:
            errors.append(f"strategy: {e}")
            logger.error("전략 선택 실패: %s", e)

        # ── 3. 포트폴리오 구성 ────────────────────
        construction = None
        if selection:
            try:
                construction = self.construct_portfolio(
                    selection=selection,
                    regime=regime_state.regime,
                    returns=returns,
                )
                logger.info(
                    "포트폴리오: 롱=%d 숏=%d gross=%.2fx 턴오버=%.1f%%",
                    construction.n_long, construction.n_short,
                    construction.gross_exposure,
                    construction.expected_turnover * 100,
                )
            except Exception as e:
                errors.append(f"construction: {e}")
                logger.error("포트폴리오 구성 실패: %s", e)

        # ── 4. Claude 시장 분석 ───────────────────
        market_analysis = None
        if run_analysis and regime_state:
            try:
                market_analysis = self.run_market_analysis(
                    regime_state=regime_state,
                    macro_snapshot=macro_snapshot,
                    recent_news=recent_news,
                )
                if market_analysis:
                    logger.info("시장 분석: outlook=%s, action=%s",
                                market_analysis.get("outlook"),
                                market_analysis.get("recommended_action"))
            except Exception as e:
                errors.append(f"market_analysis: {e}")
                logger.error("시장 분석 실패: %s", e)

        # ── 5. 리스크 평가 ────────────────────────
        risk_assessment = None
        if run_risk and regime_state:
            try:
                risk_assessment = self.run_risk_assessment(regime_state=regime_state)
                if risk_assessment:
                    logger.info("리스크 레벨: %s", risk_assessment.get("overall_risk_level"))
            except Exception as e:
                errors.append(f"risk_assessment: {e}")
                logger.error("리스크 평가 실패: %s", e)

        elapsed = time.time() - t0
        result = PipelineResult(
            run_id=run_id,
            timestamp=datetime.utcnow(),
            regime_state=regime_state,
            selection=selection,
            construction=construction,
            market_analysis=market_analysis,
            risk_assessment=risk_assessment,
            elapsed_sec=elapsed,
            errors=errors,
            claude_calls=self._claude.calls_today - claude_calls_before,
        )
        self._pipeline_history.append(result)
        logger.info("파이프라인 완료: %.2fs | Claude호출=%d | 오류=%d",
                    elapsed, result.claude_calls, len(errors))
        logger.info("═" * 60)
        return result

    # ─────────────────────────────────────────
    # 장 마감 후 성과 리뷰
    # ─────────────────────────────────────────

    def run_performance_review(
        self,
        period: str = "daily",
        benchmark_return: float = 0.0,
    ) -> Optional[dict]:
        if not self.config.use_claude:
            return None

        port_perf = self._compute_portfolio_performance()
        strat_contributions = {
            s: round(float(r.mean()) if len(r) > 0 else 0.0, 6)
            for s, r in self._strategy_returns.items()
        }
        benchmark_perf = {"return": benchmark_return, "ticker": "SPY"}
        regime_hist = self.regime_detector.history(n=5)
        attribution = {"factor": 0.0, "timing": 0.0, "selection": 0.0}

        prompt = performance_review_prompt(
            period=period,
            portfolio_performance=port_perf,
            strategy_contributions=strat_contributions,
            benchmark_performance=benchmark_perf,
            regime_history=regime_hist,
            attribution=attribution,
        )
        raw = self._claude.call(prompt, max_daily=self.config.max_claude_calls_day)
        if not raw:
            return None
        try:
            result = extract_and_validate_json(
                raw, ["period_summary", "vs_benchmark",
                      "strategy_adjustments", "next_period_outlook"]
            )
            # 전략 조정 반영
            adjustments = result.get("strategy_adjustments", [])
            if adjustments and self._latest_selection:
                for adj in adjustments:
                    name = adj.get("strategy")
                    new_w = adj.get("suggested_weight", None)
                    if name and new_w is not None:
                        logger.info("전략 가중치 조정 제안: %s → %.1f%%", name, new_w * 100)
            return result
        except Exception as e:
            logger.error("성과 리뷰 파싱 오류: %s", e)
            return None

    # ─────────────────────────────────────────
    # 보조 계산 메서드
    # ─────────────────────────────────────────

    def _compute_portfolio_risk(self) -> dict:
        pnl = self._daily_pnl[-60:] if self._daily_pnl else []
        if not pnl:
            return {"var_95": 0.0, "cvar_95": 0.0, "volatility": 0.0}
        arr = np.array(pnl)
        vol = float(arr.std() * np.sqrt(252))
        var = float(np.percentile(arr, 5))
        cvar = float(arr[arr <= var].mean()) if (arr <= var).any() else var
        return {
            "annualized_volatility": round(vol, 4),
            "var_95_daily":          round(var, 6),
            "cvar_95_daily":         round(cvar, 6),
            "gross_exposure":        round(
                self._latest_construction.gross_exposure
                if self._latest_construction else 0.0, 3
            ),
        }

    def _compute_portfolio_performance(self) -> dict:
        pnl = self._daily_pnl[-self.config.performance_window:] if self._daily_pnl else []
        if not pnl:
            return {"total_return": 0.0, "sharpe": 0.0, "max_drawdown": 0.0}
        arr   = np.array(pnl)
        total = float((1 + arr).prod() - 1)
        vol   = float(arr.std() * np.sqrt(252)) + 1e-8
        sharpe = float(arr.mean() * 252 / vol)
        cum   = np.cumprod(1 + arr)
        mdd   = float(((cum - np.maximum.accumulate(cum)) / np.maximum.accumulate(cum)).min())
        return {
            "total_return": round(total, 6),
            "sharpe_ratio": round(sharpe, 3),
            "max_drawdown": round(mdd, 6),
            "period_days":  len(pnl),
        }

    # ─────────────────────────────────────────
    # 스케줄러 기반 자동 실행
    # ─────────────────────────────────────────

    def _pre_market_job(self) -> None:
        """장 시작 전: 체제 분석 + 전략 선택"""
        logger.info("[ PRE-MARKET ] 장 시작 전 분석 실행")
        self.state = OrchestratorState.PRE_MARKET
        self.run_pipeline(run_analysis=True, run_risk=False)
        self.state = OrchestratorState.IDLE

    def _intraday_job(self) -> None:
        """장 중: 경량 파이프라인 (분석·리뷰 생략)"""
        logger.info("[ INTRADAY ] 장 중 모니터링")
        self.state = OrchestratorState.INTRADAY
        self.run_pipeline(run_analysis=False, run_risk=True)
        self.state = OrchestratorState.IDLE

    def _post_market_job(self) -> None:
        """장 마감 후: 성과 리뷰 + 피드백"""
        logger.info("[ POST-MARKET ] 장 마감 후 리뷰")
        self.state = OrchestratorState.POST_MARKET
        self.apply_feedback()
        self.run_performance_review(period="daily")
        self.state = OrchestratorState.IDLE

    @staticmethod
    def _seconds_until_hour(target_hour: int) -> int:
        """현재 시각부터 다음 target_hour:00 까지의 초 수 반환."""
        now    = datetime.now()
        target = now.replace(hour=target_hour, minute=0, second=0, microsecond=0)
        if target <= now:
            target += timedelta(days=1)
        return max(0, int((target - now).total_seconds()))

    def start_scheduler(self) -> None:
        """스케줄러 시작 (데몬 스레드)"""
        interval_sec = self.config.intraday_interval * 60

        self._scheduler.every(
            interval_sec=interval_sec,
            fn=self._intraday_job,
            name="intraday",
        )
        # pre-market: 매일 PRE_MARKET_HOUR 시각에 1회 실행
        self._scheduler.every(
            interval_sec=86400,
            fn=self._pre_market_job,
            name="pre_market",
            initial_delay=self._seconds_until_hour(PRE_MARKET_HOUR),
        )
        # post-market: 매일 POST_MARKET_HOUR 시각에 1회 실행
        self._scheduler.every(
            interval_sec=86400,
            fn=self._post_market_job,
            name="post_market",
            initial_delay=self._seconds_until_hour(POST_MARKET_HOUR),
        )
        self._scheduler.start()
        logger.info("스케줄러 시작: 장 중 모니터링 %d분 간격", self.config.intraday_interval)

    def stop_scheduler(self) -> None:
        self._scheduler.stop()
        self.state = OrchestratorState.STOPPED
        logger.info("스케줄러 중지")

    # ─────────────────────────────────────────
    # 상태 조회
    # ─────────────────────────────────────────

    def status(self) -> dict:
        return {
            "version":           VERSION,
            "state":             self.state.value,
            "pipeline_runs":     self._run_id,
            "claude_calls_today": self._claude.calls_today,
            "latest_regime":     self._latest_regime.regime.value
                                 if self._latest_regime else None,
            "latest_risk_level": self._latest_selection.risk_level
                                 if self._latest_selection else None,
            "n_positions":       len(self._latest_construction.weights)
                                 if self._latest_construction else 0,
            "portfolio_value":   self.config.portfolio_value,
        }

    def history(self, n: int = 10) -> list[dict]:
        return [r.to_dict() for r in self._pipeline_history[-n:]]

    def to_json(self, result: PipelineResult) -> str:
        return json.dumps(result.to_dict(), cls=NumpyEncoder, ensure_ascii=False, indent=2)


# ─────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────

def create_orchestrator(
    api_key:    Optional[str]        = None,
    config:     Optional[OrchestratorConfig] = None,
    data_fn:    Optional[Callable]   = None,
    signal_fn:  Optional[Callable]   = None,
    returns_fn: Optional[Callable]   = None,
) -> QuantOrchestrator:
    cfg = config or OrchestratorConfig()
    key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    return QuantOrchestrator(
        config=cfg,
        api_key=key,
        data_fn=data_fn,
        signal_fn=signal_fn,
        returns_fn=returns_fn,
    )


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=f"QuantOrchestrator v{VERSION} — 퀀트 AI 에이전트 CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
예시:
  # 1회 파이프라인 실행 (fallback, 더미 데이터)
  python core/orchestrator.py run --no-claude

  # 스케줄러 데몬 시작
  python core/orchestrator.py start --interval 30

  # 현재 상태 확인
  python core/orchestrator.py status

  # 성과 리뷰 (fallback)
  python core/orchestrator.py review --no-claude
        """,
    )
    sub = p.add_subparsers(dest="command", required=True)

    # run
    r = sub.add_parser("run", help="파이프라인 1회 실행")
    r.add_argument("--no-claude",   action="store_true", help="Claude API 없이 fallback 모드")
    r.add_argument("--n-assets",    type=int, default=20, help="더미 자산 수")
    r.add_argument("--regime",      default=None, help="체제 강제 지정 (테스트용)")
    r.add_argument("--json",        action="store_true", help="JSON 출력")
    r.add_argument("--api-key",     default=None, help="Anthropic API 키")

    # start
    s = sub.add_parser("start", help="스케줄러 데몬 시작")
    s.add_argument("--interval",    type=int, default=30, help="장 중 모니터링 간격 (분)")
    s.add_argument("--no-claude",   action="store_true")
    s.add_argument("--api-key",     default=None)

    # status
    sub.add_parser("status", help="현재 상태 확인")

    # review
    rv = sub.add_parser("review", help="성과 리뷰 실행")
    rv.add_argument("--no-claude",  action="store_true")
    rv.add_argument("--api-key",    default=None)

    return p


def _make_dummy_data(n_assets: int = 20, n_days: int = 500):
    """CLI 테스트용 더미 데이터 생성"""
    np.random.seed(42)
    dates   = pd.date_range("2022-01-01", periods=n_days, freq="B")
    returns_arr = np.random.normal(0.0003, 0.012, n_days)
    prices  = pd.Series(100 * np.cumprod(1 + returns_arr), index=dates)
    vix     = pd.Series(20 + 10 * np.abs(returns_arr) / 0.012, index=dates)

    tickers = [f"ASSET{i:02d}" for i in range(n_assets)]
    ret_df  = pd.DataFrame(
        np.random.normal(0.0003, 0.015, (n_days, n_assets)),
        index=dates, columns=tickers,
    )
    return prices, vix, ret_df, tickers


def main() -> None:
    args = _build_cli().parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    # ── run ──────────────────────────────────
    if args.command == "run":
        prices, vix, ret_df, tickers = _make_dummy_data(args.n_assets)

        cfg = OrchestratorConfig(
            use_claude=not args.no_claude,
            portfolio_value=5_000_000,
        )

        # 더미 신호 생성 함수
        def dummy_signals(regime: MarketRegime) -> list[Signal]:
            sigs = []
            for s in AVAILABLE_STRATEGIES:
                for t in tickers:
                    sigs.append(Signal(
                        ticker=t,
                        value=float(np.random.uniform(-0.6, 0.8)),
                        strategy=s,
                        confidence=float(np.random.uniform(0.5, 1.0)),
                    ))
            return sigs

        orch = create_orchestrator(
            api_key=args.api_key,
            config=cfg,
            data_fn=lambda: (prices, vix),
            signal_fn=dummy_signals,
            returns_fn=lambda: ret_df,
        )

        result = orch.run_pipeline(
            prices=prices, vix=vix, returns=ret_df,
            run_analysis=not args.no_claude,
            run_risk=not args.no_claude,
        )

        if args.json:
            print(orch.to_json(result))
        else:
            print()
            print("═" * 60)
            print(f"  파이프라인 결과: {result.run_id}")
            print("═" * 60)
            if result.regime_state:
                print(orch.regime_detector.summary(result.regime_state))
            if result.selection:
                print()
                print(orch.strategy_selector.summary(result.selection))
            if result.construction:
                print()
                print(result.construction.summary())
            if result.market_analysis:
                print()
                print("## Claude 시장 분석")
                for k, v in result.market_analysis.items():
                    print(f"  {k}: {v}")
            if result.risk_assessment:
                print()
                print("## Claude 리스크 평가")
                for k, v in result.risk_assessment.items():
                    print(f"  {k}: {v}")
            if result.errors:
                print()
                print(f"⚠ 오류: {result.errors}")
            print()
            print(f"  소요: {result.elapsed_sec:.2f}s | Claude호출: {result.claude_calls}")
            print(f"  상태: {json.dumps(orch.status(), ensure_ascii=False)}")

    # ── start ─────────────────────────────────
    elif args.command == "start":
        cfg = OrchestratorConfig(
            use_claude=not args.no_claude,
            intraday_interval=args.interval,
        )
        orch = create_orchestrator(api_key=args.api_key, config=cfg)
        orch.start_scheduler()

        # Ctrl+C 핸들러
        def _handler(sig, frame):
            print("\n\n종료 신호 수신 — 스케줄러 중지...")
            orch.stop_scheduler()
            sys.exit(0)

        signal.signal(signal.SIGINT, _handler)
        signal.signal(signal.SIGTERM, _handler)

        print(f"스케줄러 시작 (장 중 모니터링 {args.interval}분 간격). Ctrl+C로 중지.")
        while True:
            time.sleep(1)

    # ── status ────────────────────────────────
    elif args.command == "status":
        orch = create_orchestrator()
        print(json.dumps(orch.status(), cls=NumpyEncoder, ensure_ascii=False, indent=2))

    # ── review ────────────────────────────────
    elif args.command == "review":
        cfg = OrchestratorConfig(use_claude=not args.no_claude)
        orch = create_orchestrator(api_key=args.api_key, config=cfg)
        result = orch.run_performance_review()
        if result:
            print(json.dumps(result, cls=NumpyEncoder, ensure_ascii=False, indent=2))
        else:
            print("성과 리뷰 결과 없음 (Claude 미사용 또는 데이터 부족)")


if __name__ == "__main__":
    main()
