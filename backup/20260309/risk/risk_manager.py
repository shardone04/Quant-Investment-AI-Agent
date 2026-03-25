from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

"""
risk/risk_manager.py
────────────────────
기관급 리스크 관리 오케스트레이터

통합 기능
  • 모든 리스크 메트릭 통합 관리  (position_sizer / stop_loss / portfolio_risk)
  • 리스크 한도 초과 시 자동 포지션 감소
  • 시장 급변동 감지  (VIX spike, 변동성 regime 전환)
  • DuckDB 기반 리스크 이벤트 영속화
  • CLI (rich 테이블 출력)
"""

import json
import logging
import math
import time
from dataclasses import dataclass, field, asdict
from datetime import date, datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ── 알람 파일 로거 ────────────────────────────────────────────────────────────
def _setup_alert_logger() -> logging.Logger:
    """logs/alerts.log 전용 파일 로거 초기화 (중복 핸들러 방지)."""
    log_dir = Path(__file__).resolve().parents[1] / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    lgr = logging.getLogger("quant.risk_alerts")
    if lgr.handlers:          # 이미 초기화된 경우 재사용
        return lgr

    lgr.setLevel(logging.DEBUG)
    lgr.propagate = False     # 루트 로거로 전파 차단

    fh = logging.FileHandler(str(log_dir / "alerts.log"), encoding="utf-8")
    fh.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)-8s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    ))
    lgr.addHandler(fh)
    return lgr

_alert_logger = _setup_alert_logger()

# ── 내부 모듈 ──
from risk.position_sizer import (
    PositionSizer, KellyConfig, KellyMode,
    VolTargetConfig, PositionLimits, SizingResult, NumpyEncoder,
)
from risk.stop_loss import (
    StopLossManager, ATRStopConfig, TimeStopConfig,
    MaxLossConfig, TrailingStopConfig, PositionState, StopLossDecision,
)
from risk.portfolio_risk import (
    PortfolioRiskManager, VaRConfig, MDDConfig,
    StressTestConfig, CorrelationConfig, LeverageConfig,
    PortfolioRiskReport,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Enums & Alert levels
# ─────────────────────────────────────────────
class RiskLevel(str, Enum):
    NORMAL   = "normal"
    ELEVATED = "elevated"
    HIGH     = "high"
    CRITICAL = "critical"


class ActionType(str, Enum):
    NONE           = "none"
    REDUCE_POSITION = "reduce_position"
    CLOSE_POSITION  = "close_position"
    HALT_TRADING    = "halt_trading"
    REDUCE_LEVERAGE = "reduce_leverage"
    ALERT_ONLY      = "alert_only"


# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────
@dataclass
class RiskManagerConfig:
    # ── 리스크 한도 ──
    max_portfolio_var95: float    = 0.02    # 1일 VaR95 한도  (2 %)
    max_portfolio_mdd: float      = 0.15    # MDD 한도       (15 %)
    max_leverage: float           = 2.0
    min_leverage: float           = 0.0

    # ── VIX spike 감지 ──
    vix_spike_threshold: float    = 30.0    # VIX 절대값 기준
    vix_spike_pct_change: float   = 0.20    # VIX 전일 대비 급등 기준 (20 %)
    vol_regime_window: int        = 20      # 변동성 레짐 판단 기간
    vol_regime_multiplier: float  = 1.5     # 단기/장기 변동성 배율 기준

    # ── 자동 포지션 감소 ──
    position_reduction_step: float = 0.25  # 한 번에 줄이는 비율 (25 %)
    max_reduction_per_day: float   = 0.50  # 하루 최대 감소 비율 (50 %)

    # ── DuckDB 설정 ──
    db_path: str = "risk_events.duckdb"

    # ── 리포트 주기 ──
    report_interval_seconds: int = 60


# ─────────────────────────────────────────────
# 이벤트 dataclass
# ─────────────────────────────────────────────
@dataclass
class RiskEvent:
    event_id: str
    timestamp: str
    event_type: str          # "stop_loss" | "var_breach" | "mdd_breach" | "vix_spike" | "leverage_adj"
    risk_level: RiskLevel
    action: ActionType
    ticker: Optional[str]
    description: str
    metrics: Dict[str, Any]
    resolved: bool = False

    def to_dict(self) -> dict:
        d = asdict(self)
        d["risk_level"] = self.risk_level.value
        d["action"]     = self.action.value
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), cls=NumpyEncoder, ensure_ascii=False, indent=2)


@dataclass
class RiskDecision:
    ticker: Optional[str]
    action: ActionType
    risk_level: RiskLevel
    reasons: List[str]
    position_reduction_pct: float   # 0.0 = 변경 없음, 1.0 = 전량 청산
    new_leverage: Optional[float]
    events: List[RiskEvent] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["action"]     = self.action.value
        d["risk_level"] = self.risk_level.value
        d["events"]     = [e.to_dict() for e in self.events]
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), cls=NumpyEncoder, ensure_ascii=False, indent=2)


# ─────────────────────────────────────────────
# VIX / 변동성 레짐 감지기
# ─────────────────────────────────────────────
class MarketRegimeDetector:
    """
    VIX spike & 변동성 레짐 전환 감지.
    VIX 데이터가 없을 때는 내재 포트폴리오 변동성으로 대체.
    """

    def __init__(self, cfg: RiskManagerConfig):
        self.cfg = cfg

    def detect_vix_spike(
        self,
        vix_series: Optional[pd.Series],
        current_vix: Optional[float] = None,
    ) -> Tuple[bool, dict]:
        """
        Returns (spike_detected, details)
        """
        cfg = self.cfg
        details: Dict[str, Any] = {}

        if current_vix is None and vix_series is not None and len(vix_series) > 0:
            current_vix = float(vix_series.iloc[-1])

        if current_vix is None:
            return False, {"note": "VIX 데이터 없음"}

        details["current_vix"] = float(current_vix)
        spike = False

        # 절대값 기준
        if current_vix >= cfg.vix_spike_threshold:
            spike = True
            details["trigger"] = f"VIX({current_vix:.1f}) >= 임계값({cfg.vix_spike_threshold})"

        # 전일 대비 급등
        if vix_series is not None and len(vix_series) >= 2:
            prev_vix = float(vix_series.iloc[-2])
            pct_chg  = (current_vix - prev_vix) / prev_vix if prev_vix > 0 else 0.0
            details["vix_pct_change"] = float(pct_chg)
            if pct_chg >= cfg.vix_spike_pct_change:
                spike = True
                details["trigger"] = details.get("trigger", "") + \
                    f" | VIX 급등({pct_chg:.1%} >= {cfg.vix_spike_pct_change:.0%})"

        details["spike_detected"] = spike
        return spike, details

    def detect_vol_regime(
        self,
        portfolio_returns: pd.Series,
    ) -> Tuple[str, dict]:
        """
        단기 / 장기 변동성 비율로 레짐 판단.
        Returns: ("low_vol" | "normal" | "high_vol", details)
        """
        cfg  = self.cfg
        rets = portfolio_returns.dropna()

        if len(rets) < cfg.vol_regime_window * 2:
            return "normal", {"note": "데이터 부족"}

        short_vol = float(rets.tail(cfg.vol_regime_window).std() * math.sqrt(252))
        long_vol  = float(rets.tail(cfg.vol_regime_window * 3).std() * math.sqrt(252))

        ratio = short_vol / long_vol if long_vol > 0 else 1.0

        if ratio >= cfg.vol_regime_multiplier:
            regime = "high_vol"
        elif ratio <= 1.0 / cfg.vol_regime_multiplier:
            regime = "low_vol"
        else:
            regime = "normal"

        details = {
            "short_vol": short_vol,
            "long_vol":  long_vol,
            "vol_ratio": float(ratio),
            "regime":    regime,
            "threshold": cfg.vol_regime_multiplier,
        }
        return regime, details


# ─────────────────────────────────────────────
# DuckDB 이벤트 저장소
# ─────────────────────────────────────────────
class RiskEventStore:
    """DuckDB 기반 리스크 이벤트 영속화."""

    def __init__(self, db_path: str = ":memory:"):
        try:
            import duckdb
            self._db = duckdb.connect(db_path)
            self._init_schema()
            self._available = True
        except ImportError:
            logger.warning("duckdb 미설치 — 이벤트 저장소 비활성화 (메모리 fallback)")
            self._available = False
            self._memory_store: List[dict] = []

    def _init_schema(self):
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS risk_events (
                event_id    VARCHAR PRIMARY KEY,
                timestamp   VARCHAR NOT NULL,
                event_type  VARCHAR NOT NULL,
                risk_level  VARCHAR NOT NULL,
                action      VARCHAR NOT NULL,
                ticker      VARCHAR,
                description VARCHAR,
                metrics     VARCHAR,
                resolved    BOOLEAN DEFAULT FALSE
            )
        """)

    def save(self, event: RiskEvent):
        if not self._available:
            self._memory_store.append(event.to_dict())
            return
        try:
            self._db.execute(
                """
                INSERT INTO risk_events
                (event_id, timestamp, event_type, risk_level, action,
                 ticker, description, metrics, resolved)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (event_id) DO UPDATE SET
                    timestamp   = EXCLUDED.timestamp,
                    event_type  = EXCLUDED.event_type,
                    risk_level  = EXCLUDED.risk_level,
                    action      = EXCLUDED.action,
                    ticker      = EXCLUDED.ticker,
                    description = EXCLUDED.description,
                    metrics     = EXCLUDED.metrics,
                    resolved    = EXCLUDED.resolved
                """,
                (
                    str(event.event_id),
                    str(event.timestamp),
                    str(event.event_type),
                    str(event.risk_level.value),
                    str(event.action.value),
                    event.ticker,
                    str(event.description),
                    json.dumps(event.metrics, cls=NumpyEncoder),
                    bool(event.resolved),
                ),
            )
        except Exception as e:
            logger.error(f"이벤트 저장 실패: {e}")

    def recent(self, n: int = 20) -> List[dict]:
        if not self._available:
            return self._memory_store[-n:]
        try:
            rows = self._db.execute(
                "SELECT * FROM risk_events ORDER BY timestamp DESC LIMIT ?", (n,)
            ).fetchall()
            cols = ["event_id","timestamp","event_type","risk_level","action",
                    "ticker","description","metrics","resolved"]
            return [dict(zip(cols, r)) for r in rows]
        except Exception as e:
            logger.error(f"이벤트 조회 실패: {e}")
            return []

    def unresolved(self) -> List[dict]:
        if not self._available:
            return [e for e in self._memory_store if not e.get("resolved")]
        try:
            rows = self._db.execute(
                "SELECT * FROM risk_events WHERE resolved = FALSE ORDER BY timestamp DESC"
            ).fetchall()
            cols = ["event_id","timestamp","event_type","risk_level","action",
                    "ticker","description","metrics","resolved"]
            return [dict(zip(cols, r)) for r in rows]
        except Exception:
            return []


# ─────────────────────────────────────────────
# 메인: RiskManager (오케스트레이터)
# ─────────────────────────────────────────────
class RiskManager:
    """
    Phase 4 리스크 관리 시스템 최상위 오케스트레이터.

    구성 모듈
    ─────────
    • PositionSizer        : Kelly / VolTarget / 한도
    • StopLossManager      : ATR / Time / MaxLoss / Trailing
    • PortfolioRiskManager : VaR / MDD / Stress / Corr / Leverage
    • MarketRegimeDetector : VIX spike / vol regime
    • RiskEventStore       : DuckDB 이벤트 저장
    """

    def __init__(
        self,
        config: Optional[RiskManagerConfig] = None,
        position_sizer:      Optional[PositionSizer]        = None,
        stop_loss_manager:   Optional[StopLossManager]      = None,
        portfolio_risk_mgr:  Optional[PortfolioRiskManager] = None,
        db_path: str = ":memory:",
    ):
        self.cfg  = config or RiskManagerConfig()

        self.position_sizer    = position_sizer    or PositionSizer()
        self.stop_loss_manager = stop_loss_manager or StopLossManager()
        self.portfolio_risk    = portfolio_risk_mgr or PortfolioRiskManager(
            leverage_config=LeverageConfig(
                max_leverage=self.cfg.max_leverage,
                min_leverage=self.cfg.min_leverage,
                var_limit=self.cfg.max_portfolio_var95,
                mdd_limit=self.cfg.max_portfolio_mdd,
            )
        )
        self.regime_detector = MarketRegimeDetector(self.cfg)
        self.event_store     = RiskEventStore(db_path)

        self._event_counter  = 0
        self._daily_reductions: Dict[str, float] = {}   # ticker → 오늘 감소한 비율 합계

    # ── 이벤트 ID 생성 ──
    def _new_event_id(self) -> str:
        self._event_counter += 1
        return f"EVT-{datetime.utcnow().strftime('%Y%m%d%H%M%S')}-{self._event_counter:04d}"

    # ────────────────────────────────────────
    # 1. 포지션 사이징
    # ────────────────────────────────────────
    def compute_position_size(
        self,
        ticker: str,
        prices: pd.Series,
        returns: pd.Series,
        signal_confidence: float,
        signal_direction: float,
        portfolio_value: float,
        current_price: float,
        current_portfolio: Optional[Dict[str, float]] = None,
    ) -> SizingResult:
        return self.position_sizer.size(
            ticker=ticker,
            prices=prices,
            returns=returns,
            signal_confidence=signal_confidence,
            signal_direction=signal_direction,
            portfolio_value=portfolio_value,
            current_price=current_price,
            current_portfolio=current_portfolio,
        )

    # ────────────────────────────────────────
    # 2. 스탑로스 체크 + 자동 포지션 감소
    # ────────────────────────────────────────
    def check_stop_loss(
        self,
        ticker: str,
        current_price: float,
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        equity_curve: Optional[pd.Series] = None,
    ) -> RiskDecision:
        decision = self.stop_loss_manager.check(
            ticker=ticker,
            current_price=current_price,
            high=high, low=low, close=close,
            equity_curve=equity_curve,
        )

        if not decision.should_close:
            return RiskDecision(
                ticker=ticker,
                action=ActionType.NONE,
                risk_level=RiskLevel.NORMAL,
                reasons=[],
                position_reduction_pct=0.0,
                new_leverage=None,
            )

        event = RiskEvent(
            event_id=self._new_event_id(),
            timestamp=datetime.utcnow().isoformat(),
            event_type="stop_loss",
            risk_level=RiskLevel.HIGH,
            action=ActionType.CLOSE_POSITION,
            ticker=ticker,
            description=f"스탑로스 발동: {decision.primary_reason.value}",
            metrics={
                "primary_reason": decision.primary_reason.value,
                "all_triggers":   decision.all_triggers,
                "pnl_pct":        decision.pnl_pct,
                "stop_price":     decision.stop_price,
                "current_price":  decision.current_price,
            },
        )
        self.event_store.save(event)

        return RiskDecision(
            ticker=ticker,
            action=ActionType.CLOSE_POSITION,
            risk_level=RiskLevel.HIGH,
            reasons=[f"스탑로스: {decision.primary_reason.value}"],
            position_reduction_pct=1.0,
            new_leverage=None,
            events=[event],
        )

    # ────────────────────────────────────────
    # 3. 포트폴리오 리스크 평가 + 한도 초과 처리
    # ────────────────────────────────────────
    def evaluate_portfolio_risk(
        self,
        portfolio_returns: pd.Series,
        equity_curve: pd.Series,
        portfolio_value: float,
        current_leverage: float = 1.0,
        positions: Optional[Dict[str, float]] = None,
        weights: Optional[Dict[str, float]] = None,
        returns_matrix: Optional[pd.DataFrame] = None,
        asset_type_map: Optional[Dict[str, str]] = None,
    ) -> Tuple[PortfolioRiskReport, RiskDecision]:

        report = self.portfolio_risk.run_full_report(
            portfolio_returns=portfolio_returns,
            equity_curve=equity_curve,
            portfolio_value=portfolio_value,
            positions=positions,
            weights=weights,
            returns_matrix=returns_matrix,
            asset_type_map=asset_type_map,
            current_leverage=current_leverage,
        )

        cfg     = self.cfg
        reasons: List[str] = []
        events:  List[RiskEvent] = []
        risk_level = RiskLevel.NORMAL
        action     = ActionType.NONE
        reduction  = 0.0
        new_lev    = None

        var95  = report.summary.get("var_95_hist", 0.0)
        mdd    = report.summary.get("current_drawdown", 0.0)
        rec_lev = report.summary.get("recommended_leverage", current_leverage)

        # VaR 한도 초과
        if var95 > cfg.max_portfolio_var95:
            reasons.append(f"VaR95({var95:.2%}) > 한도({cfg.max_portfolio_var95:.2%})")
            risk_level = RiskLevel.HIGH
            action     = ActionType.REDUCE_POSITION
            reduction  = min(
                cfg.position_reduction_step,
                cfg.max_reduction_per_day,
            )
            ev = RiskEvent(
                event_id=self._new_event_id(),
                timestamp=datetime.utcnow().isoformat(),
                event_type="var_breach",
                risk_level=RiskLevel.HIGH,
                action=ActionType.REDUCE_POSITION,
                ticker=None,
                description=f"VaR 한도 초과: {var95:.3%}",
                metrics={"var95": var95, "limit": cfg.max_portfolio_var95},
            )
            self.event_store.save(ev)
            events.append(ev)
            _alert_logger.error(
                f"VAR_BREACH | event_id={ev.event_id} | "
                f"var95={var95:.4%} > limit={cfg.max_portfolio_var95:.4%} | "
                f"action={ActionType.REDUCE_POSITION.value}"
            )

        # MDD 한도 초과
        if mdd <= -cfg.max_portfolio_mdd:
            reasons.append(f"MDD({mdd:.2%}) <= 한도(-{cfg.max_portfolio_mdd:.2%})")
            risk_level = RiskLevel.CRITICAL
            action     = ActionType.HALT_TRADING
            reduction  = cfg.max_reduction_per_day
            ev = RiskEvent(
                event_id=self._new_event_id(),
                timestamp=datetime.utcnow().isoformat(),
                event_type="mdd_breach",
                risk_level=RiskLevel.CRITICAL,
                action=ActionType.HALT_TRADING,
                ticker=None,
                description=f"MDD 한도 초과: {mdd:.3%}",
                metrics={"mdd": mdd, "limit": cfg.max_portfolio_mdd},
            )
            self.event_store.save(ev)
            events.append(ev)
            _alert_logger.critical(
                f"MDD_BREACH | event_id={ev.event_id} | "
                f"mdd={mdd:.4%} <= limit=-{cfg.max_portfolio_mdd:.4%} | "
                f"action={ActionType.HALT_TRADING.value}"
            )

        # 레버리지 조정
        if report.summary.get("leverage_should_reduce"):
            new_lev = rec_lev
            if action == ActionType.NONE:
                action = ActionType.REDUCE_LEVERAGE
                risk_level = RiskLevel.ELEVATED
            ev = RiskEvent(
                event_id=self._new_event_id(),
                timestamp=datetime.utcnow().isoformat(),
                event_type="leverage_adj",
                risk_level=RiskLevel.ELEVATED,
                action=ActionType.REDUCE_LEVERAGE,
                ticker=None,
                description=f"레버리지 조정: {current_leverage:.2f}x → {rec_lev:.2f}x",
                metrics={"current": current_leverage, "recommended": rec_lev},
            )
            self.event_store.save(ev)
            events.append(ev)

        decision = RiskDecision(
            ticker=None,
            action=action,
            risk_level=risk_level,
            reasons=reasons,
            position_reduction_pct=float(reduction),
            new_leverage=float(new_lev) if new_lev is not None else None,
            events=events,
        )
        return report, decision

    # ────────────────────────────────────────
    # 4. VIX / 변동성 레짐 감지
    # ────────────────────────────────────────
    def check_market_regime(
        self,
        portfolio_returns: pd.Series,
        vix_series: Optional[pd.Series] = None,
        current_vix: Optional[float] = None,
    ) -> RiskDecision:
        spike, vix_details  = self.regime_detector.detect_vix_spike(vix_series, current_vix)
        regime, vol_details = self.regime_detector.detect_vol_regime(portfolio_returns)

        reasons: List[str] = []
        events:  List[RiskEvent] = []
        risk_level = RiskLevel.NORMAL
        action     = ActionType.NONE
        reduction  = 0.0

        if spike:
            reasons.append(vix_details.get("trigger", "VIX spike"))
            risk_level = RiskLevel.HIGH
            action     = ActionType.REDUCE_POSITION
            reduction  = self.cfg.position_reduction_step
            ev = RiskEvent(
                event_id=self._new_event_id(),
                timestamp=datetime.utcnow().isoformat(),
                event_type="vix_spike",
                risk_level=RiskLevel.HIGH,
                action=ActionType.REDUCE_POSITION,
                ticker=None,
                description=vix_details.get("trigger", "VIX spike"),
                metrics={**vix_details, **vol_details},
            )
            self.event_store.save(ev)
            events.append(ev)

        if regime == "high_vol":
            msg = (f"변동성 레짐 전환: high_vol "
                   f"(ratio={vol_details.get('vol_ratio', 0):.2f}x)")
            reasons.append(msg)
            if risk_level == RiskLevel.NORMAL:
                risk_level = RiskLevel.ELEVATED
                action     = ActionType.ALERT_ONLY
            ev = RiskEvent(
                event_id=self._new_event_id(),
                timestamp=datetime.utcnow().isoformat(),
                event_type="vol_regime",
                risk_level=RiskLevel.ELEVATED,
                action=ActionType.ALERT_ONLY,
                ticker=None,
                description=msg,
                metrics=vol_details,
            )
            self.event_store.save(ev)
            events.append(ev)

        return RiskDecision(
            ticker=None,
            action=action,
            risk_level=risk_level,
            reasons=reasons,
            position_reduction_pct=float(reduction),
            new_leverage=None,
            events=events,
        )

    # ────────────────────────────────────────
    # 5. 종합 리스크 점검 (한 번에 실행)
    # ────────────────────────────────────────
    def run_full_risk_check(
        self,
        portfolio_returns: pd.Series,
        equity_curve: pd.Series,
        portfolio_value: float,
        current_leverage: float = 1.0,
        # 포지션별 스탑 체크
        positions_ohlc: Optional[Dict[str, Tuple[pd.Series, pd.Series, pd.Series, float]]] = None,
        # 포트폴리오 리스크
        weights:         Optional[Dict[str, float]] = None,
        positions_dollar: Optional[Dict[str, float]] = None,
        returns_matrix:  Optional[pd.DataFrame] = None,
        asset_type_map:  Optional[Dict[str, str]] = None,
        # VIX
        vix_series:      Optional[pd.Series] = None,
        current_vix:     Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        전체 리스크 점검 파이프라인.

        Returns
        -------
        {
          "portfolio_report": PortfolioRiskReport,
          "portfolio_decision": RiskDecision,
          "stop_decisions": {ticker: RiskDecision},
          "market_decision": RiskDecision,
          "overall_risk_level": RiskLevel,
          "overall_action": ActionType,
          "summary": dict,
        }
        """
        results: Dict[str, Any] = {}

        # ── A) 포트폴리오 리스크 ──
        port_report, port_decision = self.evaluate_portfolio_risk(
            portfolio_returns=portfolio_returns,
            equity_curve=equity_curve,
            portfolio_value=portfolio_value,
            current_leverage=current_leverage,
            positions=positions_dollar,
            weights=weights,
            returns_matrix=returns_matrix,
            asset_type_map=asset_type_map,
        )
        results["portfolio_report"]  = port_report
        results["portfolio_decision"] = port_decision

        # ── B) 종목별 스탑로스 ──
        stop_decisions: Dict[str, RiskDecision] = {}
        if positions_ohlc:
            for ticker, (H, L, C, price) in positions_ohlc.items():
                stop_decisions[ticker] = self.check_stop_loss(
                    ticker=ticker,
                    current_price=price,
                    high=H, low=L, close=C,
                    equity_curve=equity_curve,
                )
        results["stop_decisions"] = stop_decisions

        # ── C) 시장 레짐 감지 ──
        market_decision = self.check_market_regime(
            portfolio_returns=portfolio_returns,
            vix_series=vix_series,
            current_vix=current_vix,
        )
        results["market_decision"] = market_decision

        # ── D) 최종 종합 리스크 수준 ──
        all_levels = [
            port_decision.risk_level,
            market_decision.risk_level,
        ] + [d.risk_level for d in stop_decisions.values()]

        level_order = {
            RiskLevel.NORMAL: 0, RiskLevel.ELEVATED: 1,
            RiskLevel.HIGH: 2,   RiskLevel.CRITICAL: 3,
        }
        overall_level = max(all_levels, key=lambda l: level_order[l])

        all_actions = [
            port_decision.action, market_decision.action
        ] + [d.action for d in stop_decisions.values()]

        action_order = {
            ActionType.NONE: 0,       ActionType.ALERT_ONLY: 1,
            ActionType.REDUCE_LEVERAGE: 2, ActionType.REDUCE_POSITION: 3,
            ActionType.CLOSE_POSITION: 4, ActionType.HALT_TRADING: 5,
        }
        overall_action = max(all_actions, key=lambda a: action_order[a])

        results["overall_risk_level"] = overall_level
        results["overall_action"]     = overall_action
        results["summary"] = {
            "overall_risk_level":  overall_level.value,
            "overall_action":      overall_action.value,
            "portfolio_var95":     port_report.summary.get("var_95_hist", 0.0),
            "portfolio_mdd":       port_report.summary.get("current_drawdown", 0.0),
            "mdd_alert":           port_report.summary.get("mdd_alert", "normal"),
            "recommended_leverage": port_report.summary.get("recommended_leverage", current_leverage),
            "stop_triggers":       [t for t, d in stop_decisions.items() if d.action != ActionType.NONE],
            "market_regime_alerts": market_decision.reasons,
            "total_events":        (
                len(port_decision.events) +
                len(market_decision.events) +
                sum(len(d.events) for d in stop_decisions.values())
            ),
        }

        logger.info(
            f"[RiskManager] 종합 리스크: {overall_level.value.upper()} | "
            f"조치: {overall_action.value} | "
            f"이벤트: {results['summary']['total_events']}건"
        )
        return results


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────
def _print_table(title: str, rows: List[Tuple[str, str]], width: int = 60):
    """간단한 CLI 테이블 출력 (rich 없이도 동작)."""
    sep = "─" * width
    print(f"\n{sep}")
    print(f"  {title}")
    print(sep)
    for k, v in rows:
        print(f"  {k:<32} {v}")
    print(sep)


def _try_rich_table(title: str, rows: List[Tuple[str, str, str]]):
    """rich 설치 시 컬러 테이블, 없으면 plain text."""
    try:
        from rich.console import Console
        from rich.table import Table
        from rich import box
        console = Console()
        table   = Table(title=title, box=box.ROUNDED, show_header=True)
        table.add_column("항목",  style="cyan",  min_width=28)
        table.add_column("값",    style="white", min_width=18)
        table.add_column("상태",  style="bold",  min_width=10)
        for r in rows:
            # 상태별 색상
            status = r[2]
            style  = "green" if status == "✅" else ("red" if status in ("🚨","❌") else "yellow")
            table.add_row(r[0], r[1], f"[{style}]{status}[/{style}]")
        console.print(table)
    except ImportError:
        _print_table(title, [(r[0], f"{r[1]}  {r[2]}") for r in rows])


def _demo_cli():
    import argparse

    parser = argparse.ArgumentParser(description="RiskManager 종합 데모 CLI")
    parser.add_argument("--n-assets",   type=int,   default=6)
    parser.add_argument("--n-days",     type=int,   default=504)
    parser.add_argument("--pv",         type=float, default=10_000_000)
    parser.add_argument("--leverage",   type=float, default=1.3)
    parser.add_argument("--vix",        type=float, default=32.0,  help="현재 VIX")
    parser.add_argument("--scenario",   default="stress",
                        choices=["normal", "stress"],
                        help="normal=정상장세 / stress=급락장세")
    parser.add_argument("--seed",       type=int,   default=42)
    args = parser.parse_args()

    rng     = np.random.default_rng(args.seed)
    n, d    = args.n_assets, args.n_days
    tickers = ["AAPL", "MSFT", "AMZN", "GOOGL", "TSLA", "JPM"][:n]

    # ── 가상 시장 데이터 ──
    drift = -6e-4 if args.scenario == "stress" else 4e-4
    vol   = 0.025 if args.scenario == "stress" else 0.012

    corr_base = np.full((n, n), 0.50); np.fill_diagonal(corr_base, 1.0)
    L         = np.linalg.cholesky(corr_base)
    raw       = rng.normal(drift, vol, (d, n))
    corr_rets = raw @ L.T
    ret_df    = pd.DataFrame(corr_rets, columns=tickers,
                             index=pd.bdate_range("2022-01-01", periods=d))
    port_ret  = ret_df.mean(axis=1)
    equity    = (args.pv * (1 + port_ret).cumprod())

    prices_map: Dict[str, pd.Series] = {}
    ohlc_map:   Dict[str, Tuple] = {}
    for t in tickers:
        c = pd.Series(200.0 * np.cumprod(1 + ret_df[t].values))
        h = c * (1 + rng.uniform(0.001, 0.008, len(c)))
        l = c * (1 - rng.uniform(0.001, 0.008, len(c)))
        prices_map[t] = c
        ohlc_map[t]   = (h, l, c, float(c.iloc[-1]))

    weights     = {t: 1.0 / n for t in tickers}
    positions_d = {t: args.pv / n for t in tickers}
    asset_types = dict(zip(tickers, ["equity_us"] * n))

    # ── VIX 시리즈 ──
    vix_vals   = rng.uniform(18, 25, d - 1).tolist() + [args.vix]
    vix_series = pd.Series(vix_vals)

    # ── 포지션 등록 ──
    stop_mgr = StopLossManager(
        atr_config      = ATRStopConfig(multiplier=2.0),
        time_config     = TimeStopConfig(max_holding_days=30),
        max_loss_config = MaxLossConfig(daily_limit=-0.02, weekly_limit=-0.05, monthly_limit=-0.10),
        trail_config    = TrailingStopConfig(trail_pct=0.05, activation_pct=0.02),
    )
    for t in tickers:
        pos = PositionState(
            ticker=t,
            entry_price=float(prices_map[t].iloc[0]),
            entry_date=date.today() - timedelta(days=d),
            direction=1,
            shares=int(args.pv / n / float(prices_map[t].iloc[0])),
            peak_price=float(prices_map[t].max()),
        )
        pos.holding_days = d
        pos.trailing_activated = True
        pos.trailing_stop_price = float(prices_map[t].max()) * 0.95
        stop_mgr.register_position(pos)

    # ── RiskManager 생성 ──
    rm_cfg = RiskManagerConfig(
        max_portfolio_var95=0.018,
        max_portfolio_mdd=0.12,
        max_leverage=2.0,
        vix_spike_threshold=30.0,
        vix_spike_pct_change=0.20,
    )
    rm = RiskManager(
        config=rm_cfg,
        stop_loss_manager=stop_mgr,
        db_path=":memory:",
    )

    # ── 종합 리스크 점검 실행 ──
    print("\n" + "=" * 60)
    print(f"  RiskManager 종합 점검  [시나리오: {args.scenario.upper()}]")
    print("=" * 60)

    results = rm.run_full_risk_check(
        portfolio_returns=port_ret,
        equity_curve=equity,
        portfolio_value=args.pv,
        current_leverage=args.leverage,
        positions_ohlc=ohlc_map,
        weights=weights,
        positions_dollar=positions_d,
        returns_matrix=ret_df,
        asset_type_map=asset_types,
        vix_series=vix_series,
        current_vix=args.vix,
    )

    s = results["summary"]
    port = results["portfolio_report"].summary

    def _fmt_risk(level: str) -> str:
        m = {"normal": "✅", "elevated": "⚠️", "high": "🔴", "critical": "🚨"}
        return m.get(level, "❓")

    def _fmt_action(act: str) -> str:
        m = {"none": "✅", "alert_only": "⚠️", "reduce_leverage": "⚠️",
             "reduce_position": "🔴", "close_position": "🔴", "halt_trading": "🚨"}
        return m.get(act, "❓")

    rows = [
        ("종합 리스크 수준",         s["overall_risk_level"],          _fmt_risk(s["overall_risk_level"])),
        ("권고 조치",                s["overall_action"],              _fmt_action(s["overall_action"])),
        ("포트폴리오 VaR95",         f"{port['var_95_hist']:.3%}",     "✅" if port["var_95_hist"] <= rm_cfg.max_portfolio_var95 else "🔴"),
        ("포트폴리오 CVaR95",        f"{port['cvar_95_hist']:.3%}",    "ℹ️"),
        ("현재 낙폭 (Drawdown)",     f"{port['current_drawdown']:.3%}", _fmt_risk(port["mdd_alert"])),
        ("최대 낙폭 (MDD)",          f"{port['max_drawdown']:.3%}",    "ℹ️"),
        ("레버리지 권고",            f"{port['recommended_leverage']:.2f}x",
                                     "✅" if not port["leverage_should_reduce"] else "⚠️"),
        ("평균 상관관계",            f"{port.get('avg_correlation', 0):.3f}", "ℹ️"),
        ("VIX 현재",                 f"{args.vix:.1f}",                "🔴" if args.vix >= 30 else "✅"),
        ("시장 레짐 경보",           str(s["market_regime_alerts"])[:40], "✅" if not s["market_regime_alerts"] else "⚠️"),
        ("스탑로스 발동 종목",       str(s["stop_triggers"]) if s["stop_triggers"] else "없음", "✅" if not s["stop_triggers"] else "🔴"),
        ("총 리스크 이벤트",         str(s["total_events"]) + "건",    "✅" if s["total_events"] == 0 else "⚠️"),
    ]
    _try_rich_table("RiskManager 종합 리스크 리포트", rows)

    # 스트레스 테스트 요약
    stress = results["portfolio_report"].stress_tests
    if stress:
        print("\n  [스트레스 테스트 손실 추정]")
        for name, st in stress.items():
            print(f"    • {name:<28} 손실: {st['portfolio_loss_pct']:.2%}")

    # 최근 리스크 이벤트
    recent = rm.event_store.recent(5)
    if recent:
        print(f"\n  [최근 리스크 이벤트 (최대 5건)]")
        for ev in recent:
            print(f"    [{ev.get('risk_level','?').upper():8s}] {ev.get('event_type','?'):15s} | {ev.get('description','')[:50]}")

    print()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    _demo_cli()
