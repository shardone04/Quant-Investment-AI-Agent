from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

"""
risk/stop_loss.py
─────────────────
기관급 스탑로스 모듈

지원 기능
  • ATR 기반 동적 스탑   : 1x ~ 3x ATR 멀티플라이어
  • 시간 기반 스탑       : N일 경과 시 청산
  • 최대 손실 한도       : 일별 -2% / 주별 -5% / 월별 -10%
  • Trailing Stop        : 고점 대비 X% 하락 시 청산
"""

import json
import logging
from dataclasses import dataclass, field, asdict
from datetime import date, datetime, timedelta
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# NumpyEncoder
# ─────────────────────────────────────────────
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):   return int(obj)
        if isinstance(obj, np.floating):  return float(obj)
        if isinstance(obj, np.ndarray):   return obj.tolist()
        if isinstance(obj, np.bool_):     return bool(obj)
        if isinstance(obj, (date, datetime)): return obj.isoformat()
        return super().default(obj)


# ─────────────────────────────────────────────
# Enums
# ─────────────────────────────────────────────
class StopReason(str, Enum):
    ATR_STOP       = "atr_stop"
    TIME_STOP      = "time_stop"
    DAILY_LOSS     = "daily_loss_limit"
    WEEKLY_LOSS    = "weekly_loss_limit"
    MONTHLY_LOSS   = "monthly_loss_limit"
    TRAILING_STOP  = "trailing_stop"
    NONE           = "none"


# ─────────────────────────────────────────────
# Config dataclasses
# ─────────────────────────────────────────────
@dataclass
class ATRStopConfig:
    multiplier: float = 2.0        # ATR 배수 (1.0 ~ 3.0)
    atr_period: int   = 14         # ATR 계산 기간
    min_stop_pct: float = 0.005    # 최소 스탑 거리 (0.5 %)
    max_stop_pct: float = 0.15     # 최대 스탑 거리 (15 %)


@dataclass
class TimeStopConfig:
    max_holding_days: int = 20     # 최대 보유 일수
    min_profit_to_extend: float = 0.02  # 연장 허용 최소 수익률
    allow_extension: bool = False  # 수익 중이면 기간 연장 허용


@dataclass
class MaxLossConfig:
    daily_limit:   float = -0.02   # 일별 -2 %
    weekly_limit:  float = -0.05   # 주별 -5 %
    monthly_limit: float = -0.10   # 월별 -10 %
    portfolio_level: bool = True   # True=포트폴리오 전체, False=종목별


@dataclass
class TrailingStopConfig:
    trail_pct: float   = 0.05      # 고점 대비 하락 허용 비율 (5 %)
    activation_pct: float = 0.02   # 트레일링 활성화 최소 수익률 (2 %)
    use_atr_trail: bool  = False   # True면 trail 거리를 ATR로 계산
    atr_trail_mult: float = 1.5


# ─────────────────────────────────────────────
# Position 상태 추적
# ─────────────────────────────────────────────
@dataclass
class PositionState:
    ticker: str
    entry_price: float
    entry_date: date
    direction: int                    # +1 long / -1 short
    shares: int = 0
    peak_price: float = 0.0           # trailing stop 기준 고점
    atr_stop_price: float = 0.0       # ATR 스탑 가격
    trailing_stop_price: float = 0.0
    trailing_activated: bool = False
    holding_days: int = 0

    def __post_init__(self):
        if self.peak_price == 0.0:
            self.peak_price = self.entry_price

    def current_pnl_pct(self, current_price: float) -> float:
        if self.entry_price == 0:
            return 0.0
        return self.direction * (current_price - self.entry_price) / self.entry_price

    def to_dict(self) -> dict:
        d = asdict(self)
        d["entry_date"] = self.entry_date.isoformat()
        return d


@dataclass
class StopCheckResult:
    ticker: str
    triggered: bool
    reason: StopReason
    stop_price: float
    current_price: float
    pnl_pct: float
    holding_days: int
    details: Dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["reason"] = self.reason.value
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), cls=NumpyEncoder, ensure_ascii=False, indent=2)


# ─────────────────────────────────────────────
# ATR 계산 유틸
# ─────────────────────────────────────────────
def compute_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Average True Range 계산"""
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low  - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.ewm(span=period, adjust=False).mean()
    return atr


# ─────────────────────────────────────────────
# 1) ATR 기반 동적 스탑
# ─────────────────────────────────────────────
class ATRStop:
    """
    ATR 배수 기반 동적 스탑.
    Long  → stop = entry - multiplier * ATR
    Short → stop = entry + multiplier * ATR
    """

    def __init__(self, config: ATRStopConfig):
        self.cfg = config

    def compute_stop_price(
        self,
        position: PositionState,
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
    ) -> Tuple[float, dict]:
        cfg = self.cfg
        atr_series = compute_atr(high, low, close, cfg.atr_period)
        current_atr = float(atr_series.dropna().iloc[-1]) if len(atr_series.dropna()) > 0 else 0.0

        stop_distance = cfg.multiplier * current_atr
        entry = position.entry_price

        # 비율 클리핑
        if entry > 0:
            stop_pct = stop_distance / entry
            stop_pct = float(np.clip(stop_pct, cfg.min_stop_pct, cfg.max_stop_pct))
            stop_distance = stop_pct * entry

        if position.direction == 1:    # Long
            stop_price = entry - stop_distance
        else:                          # Short
            stop_price = entry + stop_distance

        meta = {
            "atr": float(current_atr),
            "multiplier": cfg.multiplier,
            "stop_distance": float(stop_distance),
            "stop_price": float(stop_price),
            "entry_price": float(entry),
        }
        return float(stop_price), meta

    def check(
        self,
        position: PositionState,
        current_price: float,
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
    ) -> StopCheckResult:
        stop_price, meta = self.compute_stop_price(position, high, low, close)
        position.atr_stop_price = stop_price

        if position.direction == 1:
            triggered = current_price <= stop_price
        else:
            triggered = current_price >= stop_price

        return StopCheckResult(
            ticker=position.ticker,
            triggered=triggered,
            reason=StopReason.ATR_STOP if triggered else StopReason.NONE,
            stop_price=stop_price,
            current_price=current_price,
            pnl_pct=position.current_pnl_pct(current_price),
            holding_days=position.holding_days,
            details=meta,
        )


# ─────────────────────────────────────────────
# 2) 시간 기반 스탑
# ─────────────────────────────────────────────
class TimeStop:
    """N일 경과 시 자동 청산."""

    def __init__(self, config: TimeStopConfig):
        self.cfg = config

    def check(self, position: PositionState, current_price: float) -> StopCheckResult:
        cfg = self.cfg
        days = position.holding_days
        pnl  = position.current_pnl_pct(current_price)

        triggered = False
        if days >= cfg.max_holding_days:
            if cfg.allow_extension and pnl >= cfg.min_profit_to_extend:
                triggered = False   # 수익 중이면 기간 연장
                logger.debug(f"[TimeStop] {position.ticker}: 기간 연장 허용 (pnl={pnl:.2%})")
            else:
                triggered = True

        return StopCheckResult(
            ticker=position.ticker,
            triggered=triggered,
            reason=StopReason.TIME_STOP if triggered else StopReason.NONE,
            stop_price=current_price,   # 시간 스탑은 현재가에 청산
            current_price=current_price,
            pnl_pct=pnl,
            holding_days=days,
            details={
                "max_holding_days": cfg.max_holding_days,
                "current_holding_days": days,
                "allow_extension": cfg.allow_extension,
                "extension_threshold": cfg.min_profit_to_extend,
            },
        )


# ─────────────────────────────────────────────
# 3) 최대 손실 한도 (일별 / 주별 / 월별)
# ─────────────────────────────────────────────
class MaxLossStop:
    """
    포트폴리오(또는 종목) 누적 손실이 한도를 초과하면 청산 신호.

    pnl_history 형식:
      { 'daily': [daily_pnl_pct], 'weekly': [week_pnl], 'monthly': [month_pnl] }
    """

    def __init__(self, config: MaxLossConfig):
        self.cfg = config

    def check_portfolio(
        self,
        daily_pnl_pct: float,
        weekly_pnl_pct: float,
        monthly_pnl_pct: float,
    ) -> Tuple[bool, StopReason, dict]:
        """
        Returns (triggered, reason, details)
        """
        cfg = self.cfg
        triggered = False
        reason    = StopReason.NONE
        details   = {
            "daily_pnl":   float(daily_pnl_pct),
            "weekly_pnl":  float(weekly_pnl_pct),
            "monthly_pnl": float(monthly_pnl_pct),
            "daily_limit":   cfg.daily_limit,
            "weekly_limit":  cfg.weekly_limit,
            "monthly_limit": cfg.monthly_limit,
        }

        if daily_pnl_pct <= cfg.daily_limit:
            triggered, reason = True, StopReason.DAILY_LOSS
        elif weekly_pnl_pct <= cfg.weekly_limit:
            triggered, reason = True, StopReason.WEEKLY_LOSS
        elif monthly_pnl_pct <= cfg.monthly_limit:
            triggered, reason = True, StopReason.MONTHLY_LOSS

        details["triggered"] = triggered
        details["triggered_by"] = reason.value
        return triggered, reason, details

    def compute_periodic_pnl(self, equity_curve: pd.Series) -> dict:
        """
        일별 / 주별 / 월별 수익률 계산.
        equity_curve: DatetimeIndex 인덱스의 포트폴리오 가치 시리즈
        """
        if len(equity_curve) < 2:
            return {"daily": 0.0, "weekly": 0.0, "monthly": 0.0}

        daily_ret   = float(equity_curve.pct_change().iloc[-1])

        # 주별: 최근 5 거래일
        weekly_window = equity_curve.iloc[-min(6, len(equity_curve)):]
        weekly_ret  = float((weekly_window.iloc[-1] / weekly_window.iloc[0]) - 1) \
                      if len(weekly_window) >= 2 else 0.0

        # 월별: 최근 21 거래일
        monthly_window = equity_curve.iloc[-min(22, len(equity_curve)):]
        monthly_ret = float((monthly_window.iloc[-1] / monthly_window.iloc[0]) - 1) \
                      if len(monthly_window) >= 2 else 0.0

        return {
            "daily":   daily_ret,
            "weekly":  weekly_ret,
            "monthly": monthly_ret,
        }


# ─────────────────────────────────────────────
# 4) Trailing Stop
# ─────────────────────────────────────────────
class TrailingStop:
    """
    고점(Long) 또는 저점(Short) 추적 스탑.
    activation_pct 수익 달성 후 trail_pct 기준으로 추적 시작.
    """

    def __init__(self, config: TrailingStopConfig):
        self.cfg = config

    def update_and_check(
        self,
        position: PositionState,
        current_price: float,
        high: Optional[pd.Series] = None,
        low:  Optional[pd.Series] = None,
        close: Optional[pd.Series] = None,
    ) -> StopCheckResult:
        cfg = self.cfg
        entry = position.entry_price
        pnl   = position.current_pnl_pct(current_price)

        # ATR 기반 trail 거리 계산
        trail_distance = 0.0
        if cfg.use_atr_trail and high is not None and low is not None and close is not None:
            atr = compute_atr(high, low, close, 14)
            last_atr = float(atr.dropna().iloc[-1]) if len(atr.dropna()) > 0 else 0.0
            trail_distance = cfg.atr_trail_mult * last_atr
        else:
            trail_distance = entry * cfg.trail_pct

        triggered = False

        if position.direction == 1:  # Long
            # 활성화 체크
            if pnl >= cfg.activation_pct:
                position.trailing_activated = True

            if position.trailing_activated:
                # 고점 업데이트
                if current_price > position.peak_price:
                    position.peak_price = current_price
                    position.trailing_stop_price = current_price - trail_distance
                    logger.debug(
                        f"[TrailingStop] {position.ticker} 고점 갱신: "
                        f"{position.peak_price:.2f} → trail_stop={position.trailing_stop_price:.2f}"
                    )

                triggered = current_price <= position.trailing_stop_price

        else:  # Short
            if pnl >= cfg.activation_pct:
                position.trailing_activated = True

            if position.trailing_activated:
                if current_price < position.peak_price:
                    position.peak_price = current_price
                    position.trailing_stop_price = current_price + trail_distance

                triggered = current_price >= position.trailing_stop_price

        return StopCheckResult(
            ticker=position.ticker,
            triggered=triggered,
            reason=StopReason.TRAILING_STOP if triggered else StopReason.NONE,
            stop_price=position.trailing_stop_price,
            current_price=current_price,
            pnl_pct=pnl,
            holding_days=position.holding_days,
            details={
                "trail_pct": cfg.trail_pct,
                "trail_distance": float(trail_distance),
                "peak_price": float(position.peak_price),
                "trailing_activated": position.trailing_activated,
                "activation_pct": cfg.activation_pct,
            },
        )


# ─────────────────────────────────────────────
# 통합 StopLossManager
# ─────────────────────────────────────────────
@dataclass
class StopLossDecision:
    ticker: str
    should_close: bool
    primary_reason: StopReason
    all_triggers: List[str]
    stop_price: float
    current_price: float
    pnl_pct: float
    holding_days: int
    details: Dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["primary_reason"] = self.primary_reason.value
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), cls=NumpyEncoder, ensure_ascii=False, indent=2)


class StopLossManager:
    """
    4가지 스탑 전략 통합 오케스트레이터.

    우선순위: MaxLoss > ATR > Trailing > Time
    """

    def __init__(
        self,
        atr_config:      Optional[ATRStopConfig]      = None,
        time_config:     Optional[TimeStopConfig]     = None,
        max_loss_config: Optional[MaxLossConfig]      = None,
        trail_config:    Optional[TrailingStopConfig] = None,
    ):
        self.atr_stop    = ATRStop(atr_config or ATRStopConfig())
        self.time_stop   = TimeStop(time_config or TimeStopConfig())
        self.max_loss    = MaxLossStop(max_loss_config or MaxLossConfig())
        self.trail_stop  = TrailingStop(trail_config or TrailingStopConfig())

        # 포지션 레지스트리
        self._positions: Dict[str, PositionState] = {}

    # ── 포지션 등록 / 제거 ──
    def register_position(self, position: PositionState):
        self._positions[position.ticker] = position
        logger.info(f"[StopLossManager] 포지션 등록: {position.ticker} @ {position.entry_price}")

    def remove_position(self, ticker: str):
        self._positions.pop(ticker, None)
        logger.info(f"[StopLossManager] 포지션 제거: {ticker}")

    def update_holding_days(self, ticker: str, days: int):
        if ticker in self._positions:
            self._positions[ticker].holding_days = days

    # ── 단일 종목 스탑 체크 ──
    def check(
        self,
        ticker: str,
        current_price: float,
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        equity_curve: Optional[pd.Series] = None,  # MaxLoss용
    ) -> StopLossDecision:

        position = self._positions.get(ticker)
        if position is None:
            return StopLossDecision(
                ticker=ticker, should_close=False,
                primary_reason=StopReason.NONE, all_triggers=[],
                stop_price=current_price, current_price=current_price,
                pnl_pct=0.0, holding_days=0,
                details={"error": "position_not_registered"},
            )

        triggers: List[Tuple[StopReason, float, dict]] = []

        # 1) MaxLoss (포트폴리오 전체 손실 한도)
        if equity_curve is not None and len(equity_curve) >= 2:
            pnl_map = self.max_loss.compute_periodic_pnl(equity_curve)
            ml_trig, ml_reason, ml_details = self.max_loss.check_portfolio(
                pnl_map["daily"], pnl_map["weekly"], pnl_map["monthly"]
            )
            if ml_trig:
                triggers.append((ml_reason, current_price, ml_details))

        # 2) ATR 스탑
        atr_result = self.atr_stop.check(position, current_price, high, low, close)
        if atr_result.triggered:
            triggers.append((StopReason.ATR_STOP, atr_result.stop_price, atr_result.details))

        # 3) Trailing 스탑
        trail_result = self.trail_stop.update_and_check(position, current_price, high, low, close)
        if trail_result.triggered:
            triggers.append((StopReason.TRAILING_STOP, trail_result.stop_price, trail_result.details))

        # 4) Time 스탑
        time_result = self.time_stop.check(position, current_price)
        if time_result.triggered:
            triggers.append((StopReason.TIME_STOP, current_price, time_result.details))

        should_close   = len(triggers) > 0
        primary_reason = triggers[0][0] if triggers else StopReason.NONE
        stop_price     = triggers[0][1] if triggers else position.atr_stop_price

        all_trigger_names = [t[0].value for t in triggers]
        combined_details  = {t[0].value: t[2] for t in triggers}

        decision = StopLossDecision(
            ticker=ticker,
            should_close=should_close,
            primary_reason=primary_reason,
            all_triggers=all_trigger_names,
            stop_price=float(stop_price),
            current_price=float(current_price),
            pnl_pct=float(position.current_pnl_pct(current_price)),
            holding_days=position.holding_days,
            details=combined_details,
        )

        if should_close:
            logger.warning(
                f"[StopLossManager] 🚨 {ticker} 청산 신호 | "
                f"이유: {primary_reason.value} | pnl={decision.pnl_pct:.2%}"
            )

        return decision

    # ── 포트폴리오 전체 체크 ──
    def check_all(
        self,
        price_map: Dict[str, float],
        ohlc_map: Dict[str, Tuple[pd.Series, pd.Series, pd.Series]],  # ticker → (H, L, C)
        equity_curve: Optional[pd.Series] = None,
    ) -> Dict[str, StopLossDecision]:
        results = {}
        for ticker in list(self._positions.keys()):
            if ticker not in price_map:
                continue
            H, L, C = ohlc_map.get(ticker, (pd.Series(), pd.Series(), pd.Series()))
            results[ticker] = self.check(
                ticker=ticker,
                current_price=price_map[ticker],
                high=H, low=L, close=C,
                equity_curve=equity_curve,
            )
        return results

    def get_position(self, ticker: str) -> Optional[PositionState]:
        return self._positions.get(ticker)

    def list_positions(self) -> List[dict]:
        return [p.to_dict() for p in self._positions.values()]


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────
def _demo_cli():
    import argparse

    parser = argparse.ArgumentParser(description="StopLossManager 데모 CLI")
    parser.add_argument("--ticker",      default="AAPL")
    parser.add_argument("--atr-mult",    type=float, default=2.0)
    parser.add_argument("--max-days",    type=int,   default=20)
    parser.add_argument("--trail-pct",   type=float, default=0.05)
    parser.add_argument("--daily-limit", type=float, default=-0.02)
    parser.add_argument("--seed",        type=int,   default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    n   = 60

    # OHLC 가상 데이터
    close  = pd.Series(150.0 * np.cumprod(1 + rng.normal(3e-4, 0.015, n)))
    high   = close * (1 + rng.uniform(0.001, 0.01, n))
    low    = close * (1 - rng.uniform(0.001, 0.01, n))
    equity = pd.Series(1_000_000 * np.cumprod(1 + rng.normal(1e-4, 0.012, n)))

    entry_price   = float(close.iloc[0])
    current_price = float(close.iloc[-1])

    pos = PositionState(
        ticker=args.ticker,
        entry_price=entry_price,
        entry_date=date.today() - timedelta(days=n),
        direction=1,
        shares=100,
        peak_price=float(close.max()),  # 트레일링 테스트용: 고점을 최대값으로
    )
    pos.holding_days = n

    mgr = StopLossManager(
        atr_config      = ATRStopConfig(multiplier=args.atr_mult),
        time_config     = TimeStopConfig(max_holding_days=args.max_days),
        max_loss_config = MaxLossConfig(daily_limit=args.daily_limit),
        trail_config    = TrailingStopConfig(trail_pct=args.trail_pct, activation_pct=0.01),
    )
    mgr.register_position(pos)

    decision = mgr.check(
        ticker=args.ticker,
        current_price=current_price,
        high=high, low=low, close=close,
        equity_curve=equity,
    )

    print("\n" + "=" * 55)
    print(f"  StopLossManager 결과  [{args.ticker}]")
    print("=" * 55)
    print(decision.to_json())
    print("=" * 55)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    _demo_cli()
