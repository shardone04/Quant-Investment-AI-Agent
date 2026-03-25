#!/usr/bin/env bash
# create_phase4_files.sh
# Phase 4 리스크 관리 모듈 4개 파일을 현재 디렉터리 기준으로 생성합니다.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

mkdir -p "risk"


# ── 1) risk/position_sizer.py ──────────────────────────────────
cat > "risk/position_sizer.py" << 'PYEOF_POSITION_SIZER'
from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

"""
risk/position_sizer.py
─────────────────────
기관급 포지션 사이징 모듈

지원 기능
  • Kelly Criterion  : Full / Half / Fractional
  • 변동성 타겟팅    : 연율화 변동성 기준 포지션 스케일링
  • 한도 관리        : 종목별 / 섹터별 / 전체 포트폴리오 최대 포지션
"""

import json
import logging
import math
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# NumpyEncoder  (numpy 타입 → JSON 직렬화)
# ─────────────────────────────────────────────
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.bool_):
            return bool(obj)
        return super().default(obj)


# ─────────────────────────────────────────────
# Enums & Config dataclasses
# ─────────────────────────────────────────────
class KellyMode(str, Enum):
    FULL       = "full"        # Full Kelly
    HALF       = "half"        # Half Kelly  (더 보수적)
    FRACTIONAL = "fractional"  # 사용자 지정 분수 Kelly


@dataclass
class KellyConfig:
    mode: KellyMode = KellyMode.HALF
    fraction: float = 0.25          # FRACTIONAL 모드일 때 사용 (0 < fraction ≤ 1)
    max_kelly_fraction: float = 0.20 # Kelly 계산 결과 상한 (전체 자본 대비)
    min_win_rate: float = 0.50       # 최소 승률 (이하면 포지션 0)
    lookback_periods: int = 252      # 승률 / 손익비 계산 기간


@dataclass
class VolTargetConfig:
    annual_vol_target: float = 0.15  # 목표 연율화 변동성 (15 %)
    lookback_days: int = 20          # 변동성 추정 기간
    annual_trading_days: int = 252
    min_position: float = 0.01       # 최소 포지션 비중
    max_position: float = 1.00       # 최대 포지션 비중 (한도와 별개)
    vol_floor: float = 0.005         # 변동성 하한 (0 나누기 방지)


@dataclass
class PositionLimits:
    # 종목(ticker)별 최대 비중
    max_single_position: float = 0.10      # 10 %
    # 섹터별 최대 비중
    max_sector_position: float = 0.30      # 30 %
    # 전체 포트폴리오 총 노출 한도
    max_total_exposure: float = 1.00       # 100 % (레버리지 없음이 기본)
    # 현금 최소 보유 비중
    min_cash_ratio: float = 0.05           # 5 %
    # 개별 섹터 매핑 (ticker → sector)
    sector_map: Dict[str, str] = field(default_factory=dict)


@dataclass
class SizingResult:
    ticker: str
    raw_fraction: float        # 한도 적용 전 포지션 비중
    final_fraction: float      # 한도 적용 후 최종 포지션 비중
    dollar_amount: float       # 투자 금액 ($)
    shares: int                # 주식 수
    sizing_method: str         # 사용된 사이징 방법
    kelly_fraction: Optional[float] = None
    vol_target_fraction: Optional[float] = None
    clipped_by: Optional[str] = None   # 어떤 한도에 의해 클리핑됐는지
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), cls=NumpyEncoder, ensure_ascii=False, indent=2)


# ─────────────────────────────────────────────
# Core: Kelly Criterion
# ─────────────────────────────────────────────
class KellyCriterion:
    """
    Kelly Criterion 포지션 사이징

    f* = (bp - q) / b
      b  = 평균 수익 / 평균 손실  (손익비)
      p  = 승률
      q  = 1 - p  (패률)
    """

    def __init__(self, config: KellyConfig):
        self.cfg = config

    def _kelly_fraction(self, win_rate: float, win_loss_ratio: float) -> float:
        """순수 Kelly 공식"""
        if win_loss_ratio <= 0:
            return 0.0
        b = win_loss_ratio
        p = win_rate
        q = 1.0 - p
        f = (b * p - q) / b
        return max(0.0, f)

    def compute(
        self,
        returns: pd.Series,
        signal_confidence: float = 1.0,
    ) -> Tuple[float, dict]:
        """
        Parameters
        ----------
        returns           : 전략 수익률 시리즈 (일별)
        signal_confidence : 전략 신호 신뢰도 [0, 1]

        Returns
        -------
        fraction : 자본 대비 포지션 비중 [0, 1]
        meta     : 계산 내역 딕셔너리
        """
        cfg = self.cfg
        rets = returns.dropna().tail(cfg.lookback_periods)

        if len(rets) < 10:
            logger.warning("데이터 부족 — Kelly 계산 불가 (반환값=0)")
            return 0.0, {"error": "insufficient_data"}

        wins  = rets[rets > 0]
        loss  = rets[rets < 0]

        win_rate     = len(wins) / len(rets)
        avg_win      = wins.mean()  if len(wins)  > 0 else 0.0
        avg_loss     = abs(loss.mean()) if len(loss) > 0 else 1e-9
        win_loss_ratio = avg_win / avg_loss if avg_loss > 0 else 0.0

        if win_rate < cfg.min_win_rate:
            logger.debug(f"승률 {win_rate:.2%} < 최소 {cfg.min_win_rate:.2%} → 포지션 0")
            return 0.0, {
                "win_rate": win_rate,
                "win_loss_ratio": win_loss_ratio,
                "kelly_raw": 0.0,
                "reason": "win_rate_below_minimum",
            }

        kelly_raw = self._kelly_fraction(win_rate, win_loss_ratio)

        # 모드별 분수 적용
        if cfg.mode == KellyMode.FULL:
            scaled = kelly_raw
        elif cfg.mode == KellyMode.HALF:
            scaled = kelly_raw * 0.5
        else:  # FRACTIONAL
            scaled = kelly_raw * cfg.fraction

        # 신호 신뢰도 반영
        scaled *= float(signal_confidence)

        # 상한 클리핑
        fraction = min(scaled, cfg.max_kelly_fraction)

        meta = {
            "win_rate": float(win_rate),
            "avg_win": float(avg_win),
            "avg_loss": float(avg_loss),
            "win_loss_ratio": float(win_loss_ratio),
            "kelly_raw": float(kelly_raw),
            "kelly_mode": cfg.mode.value,
            "kelly_fraction_applied": float(
                cfg.fraction if cfg.mode == KellyMode.FRACTIONAL else
                0.5 if cfg.mode == KellyMode.HALF else 1.0
            ),
            "signal_confidence": float(signal_confidence),
            "kelly_scaled": float(scaled),
            "kelly_final": float(fraction),
            "clipped": fraction < scaled,
        }
        return fraction, meta


# ─────────────────────────────────────────────
# Core: Volatility Targeting
# ─────────────────────────────────────────────
class VolatilityTargeter:
    """
    변동성 타겟팅 포지션 사이징

    position_size = (target_vol / asset_vol)
    """

    def __init__(self, config: VolTargetConfig):
        self.cfg = config

    def _realized_vol(self, prices: pd.Series) -> float:
        """연율화 실현 변동성 추정"""
        cfg = self.cfg
        log_rets = np.log(prices / prices.shift(1)).dropna().tail(cfg.lookback_days)
        if len(log_rets) < 5:
            return cfg.vol_floor
        daily_std = log_rets.std()
        annual_vol = daily_std * math.sqrt(cfg.annual_trading_days)
        return max(annual_vol, cfg.vol_floor)

    def compute(
        self,
        prices: pd.Series,
        signal_confidence: float = 1.0,
    ) -> Tuple[float, dict]:
        """
        Parameters
        ----------
        prices            : 종가 시리즈
        signal_confidence : 전략 신호 신뢰도 [0, 1]

        Returns
        -------
        fraction : 자본 대비 포지션 비중 [0, 1]
        meta     : 계산 내역
        """
        cfg = self.cfg
        asset_vol = self._realized_vol(prices)

        raw_fraction = (cfg.annual_vol_target / asset_vol) * float(signal_confidence)
        fraction = float(np.clip(raw_fraction, cfg.min_position, cfg.max_position))

        meta = {
            "target_vol": cfg.annual_vol_target,
            "asset_vol": float(asset_vol),
            "signal_confidence": float(signal_confidence),
            "vol_target_raw": float(raw_fraction),
            "vol_target_final": fraction,
            "clipped": fraction != raw_fraction,
        }
        return fraction, meta


# ─────────────────────────────────────────────
# Core: Position Limits Enforcer
# ─────────────────────────────────────────────
class PositionLimitsEnforcer:
    """
    종목별 / 섹터별 / 전체 포지션 한도 적용
    """

    def __init__(self, limits: PositionLimits):
        self.limits = limits

    def enforce(
        self,
        ticker: str,
        proposed_fraction: float,
        current_portfolio: Dict[str, float],  # ticker → current fraction
    ) -> Tuple[float, Optional[str]]:
        """
        제안된 포지션 비중에 한도를 적용.

        Returns
        -------
        final_fraction : 조정된 포지션 비중
        clipped_by     : 어떤 한도에 의해 줄어들었는지 (없으면 None)
        """
        lim = self.limits
        fraction = proposed_fraction
        clipped_by: Optional[str] = None

        # 1) 종목별 단일 최대 한도
        if fraction > lim.max_single_position:
            fraction = lim.max_single_position
            clipped_by = "max_single_position"

        # 2) 섹터별 한도
        sector = lim.sector_map.get(ticker, "unknown")
        sector_current = sum(
            v for t, v in current_portfolio.items()
            if lim.sector_map.get(t, "unknown") == sector and t != ticker
        )
        sector_headroom = lim.max_sector_position - sector_current
        if fraction > sector_headroom:
            fraction = max(0.0, sector_headroom)
            clipped_by = f"max_sector_position ({sector})"

        # 3) 전체 포트폴리오 총 노출
        total_current = sum(v for t, v in current_portfolio.items() if t != ticker)
        total_headroom = (lim.max_total_exposure * (1.0 - lim.min_cash_ratio)) - total_current
        if fraction > total_headroom:
            fraction = max(0.0, total_headroom)
            clipped_by = "max_total_exposure"

        return float(fraction), clipped_by


# ─────────────────────────────────────────────
# Main: PositionSizer  (퍼사드)
# ─────────────────────────────────────────────
class PositionSizer:
    """
    통합 포지션 사이징 퍼사드.

    사용 방법
    ---------
    sizer = PositionSizer(kelly_cfg, vol_cfg, limits_cfg)
    result = sizer.size(
        ticker      = "AAPL",
        prices      = pd.Series(...),
        returns     = pd.Series(...),
        signal      = signal_obj,          # .confidence, .signal 속성
        portfolio_value = 1_000_000,
        current_price   = 175.0,
        current_portfolio = {"MSFT": 0.05},
    )
    """

    def __init__(
        self,
        kelly_config: Optional[KellyConfig]       = None,
        vol_config: Optional[VolTargetConfig]     = None,
        limits: Optional[PositionLimits]          = None,
        method: str = "combined",  # "kelly" | "vol_target" | "combined"
    ):
        self.kelly    = KellyCriterion(kelly_config or KellyConfig())
        self.vol_tgt  = VolatilityTargeter(vol_config or VolTargetConfig())
        self.enforcer = PositionLimitsEnforcer(limits or PositionLimits())
        self.method   = method

    def size(
        self,
        ticker: str,
        prices: pd.Series,
        returns: pd.Series,
        signal_confidence: float,
        signal_direction: float,      # +1 long / -1 short / 0 flat
        portfolio_value: float,
        current_price: float,
        current_portfolio: Optional[Dict[str, float]] = None,
    ) -> SizingResult:
        """
        포지션 사이즈 계산.

        Parameters
        ----------
        signal_direction : +1 (매수), -1 (매도/숏), 0 (플랫)
        """
        if current_portfolio is None:
            current_portfolio = {}

        if signal_direction == 0 or signal_confidence <= 0:
            return SizingResult(
                ticker=ticker,
                raw_fraction=0.0,
                final_fraction=0.0,
                dollar_amount=0.0,
                shares=0,
                sizing_method=self.method,
                notes="signal_direction=0 또는 confidence=0",
            )

        kelly_fraction, kelly_meta = None, {}
        vol_fraction,   vol_meta   = None, {}

        if self.method in ("kelly", "combined"):
            kelly_fraction, kelly_meta = self.kelly.compute(returns, signal_confidence)

        if self.method in ("vol_target", "combined"):
            vol_fraction, vol_meta = self.vol_tgt.compute(prices, signal_confidence)

        # 조합 방법: 두 값의 최솟값 (보수적)
        if self.method == "combined":
            if kelly_fraction is not None and vol_fraction is not None:
                raw_fraction = min(kelly_fraction, vol_fraction)
            elif kelly_fraction is not None:
                raw_fraction = kelly_fraction
            else:
                raw_fraction = vol_fraction or 0.0
        elif self.method == "kelly":
            raw_fraction = kelly_fraction or 0.0
        else:
            raw_fraction = vol_fraction or 0.0

        # 한도 적용
        final_fraction, clipped_by = self.enforcer.enforce(
            ticker, raw_fraction, current_portfolio
        )

        dollar_amount = portfolio_value * final_fraction
        shares = int(dollar_amount / current_price) if current_price > 0 else 0

        result = SizingResult(
            ticker=ticker,
            raw_fraction=float(raw_fraction),
            final_fraction=float(final_fraction),
            dollar_amount=float(dollar_amount),
            shares=shares,
            sizing_method=self.method,
            kelly_fraction=float(kelly_fraction) if kelly_fraction is not None else None,
            vol_target_fraction=float(vol_fraction) if vol_fraction is not None else None,
            clipped_by=clipped_by,
        )
        logger.debug(
            f"[PositionSizer] {ticker}: raw={raw_fraction:.4f} → final={final_fraction:.4f} "
            f"(${dollar_amount:,.0f}, {shares} shares)"
        )
        return result

    def size_portfolio(
        self,
        tickers: List[str],
        prices_map: Dict[str, pd.Series],
        returns_map: Dict[str, pd.Series],
        signals: Dict[str, Tuple[float, float]],  # ticker → (confidence, direction)
        portfolio_value: float,
        current_prices: Dict[str, float],
    ) -> Dict[str, SizingResult]:
        """
        여러 종목 일괄 포지션 사이징.
        포지션은 건수 순서대로 현재 포트폴리오에 누적하여 한도 계산.
        """
        results: Dict[str, SizingResult] = {}
        current_portfolio: Dict[str, float] = {}

        for ticker in tickers:
            conf, direction = signals.get(ticker, (0.0, 0))
            result = self.size(
                ticker=ticker,
                prices=prices_map.get(ticker, pd.Series(dtype=float)),
                returns=returns_map.get(ticker, pd.Series(dtype=float)),
                signal_confidence=conf,
                signal_direction=direction,
                portfolio_value=portfolio_value,
                current_price=current_prices.get(ticker, 1.0),
                current_portfolio=current_portfolio,
            )
            results[ticker] = result
            if result.final_fraction > 0:
                current_portfolio[ticker] = result.final_fraction

        return results


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────
def _demo_cli():
    import argparse

    parser = argparse.ArgumentParser(description="PositionSizer 데모 CLI")
    parser.add_argument("--ticker",   default="AAPL",   help="티커 심볼")
    parser.add_argument("--method",   default="combined",
                        choices=["kelly", "vol_target", "combined"])
    parser.add_argument("--kelly-mode", default="half",
                        choices=["full", "half", "fractional"])
    parser.add_argument("--vol-target", type=float, default=0.15,
                        help="목표 연율화 변동성 (예: 0.15 = 15%%)")
    parser.add_argument("--portfolio-value", type=float, default=1_000_000,
                        help="포트폴리오 총 자산 ($)")
    parser.add_argument("--confidence",  type=float, default=0.8)
    parser.add_argument("--direction",   type=float, default=1.0,
                        help="+1 long / -1 short / 0 flat")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)

    # 가상 가격/수익률 데이터 생성
    n = 500
    price_base = 150.0
    daily_ret  = rng.normal(0.0005, 0.018, n)
    prices     = pd.Series(price_base * np.cumprod(1 + daily_ret))
    returns    = pd.Series(daily_ret)
    current_price = float(prices.iloc[-1])

    kelly_cfg = KellyConfig(mode=KellyMode(args.kelly_mode))
    vol_cfg   = VolTargetConfig(annual_vol_target=args.vol_target)
    limits    = PositionLimits()

    sizer  = PositionSizer(kelly_cfg, vol_cfg, limits, method=args.method)
    result = sizer.size(
        ticker=args.ticker,
        prices=prices,
        returns=returns,
        signal_confidence=args.confidence,
        signal_direction=args.direction,
        portfolio_value=args.portfolio_value,
        current_price=current_price,
    )

    print("\n" + "=" * 55)
    print(f"  PositionSizer 결과  ({args.method.upper()})")
    print("=" * 55)
    print(result.to_json())
    print("=" * 55)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    _demo_cli()
PYEOF_POSITION_SIZER

# ── 2) risk/stop_loss.py ───────────────────────────────────────
cat > "risk/stop_loss.py" << 'PYEOF_STOP_LOSS'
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
PYEOF_STOP_LOSS

# ── 3) risk/portfolio_risk.py ──────────────────────────────────
cat > "risk/portfolio_risk.py" << 'PYEOF_PORTFOLIO_RISK'
from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

"""
risk/portfolio_risk.py
──────────────────────
기관급 포트폴리오 리스크 모듈

지원 기능
  • VaR / CVaR          : Historical / Parametric / Monte Carlo
  • MDD                 : 실시간 최대낙폭 추적
  • 스트레스 테스트      : 2008 금융위기 / 2020 코로나 시나리오
  • 상관관계 리스크      : 군집화(클러스터) 분석 + 분산화 점수
  • 레버리지 자동 조절   : 리스크 지표 기반 레버리지 스케일링
"""

import json
import logging
import math
import warnings
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

warnings.filterwarnings("ignore", category=RuntimeWarning)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# NumpyEncoder
# ─────────────────────────────────────────────
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):  return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.ndarray):  return obj.tolist()
        if isinstance(obj, np.bool_):    return bool(obj)
        if isinstance(obj, pd.Timestamp): return obj.isoformat()
        return super().default(obj)


# ─────────────────────────────────────────────
# Enums & Configs
# ─────────────────────────────────────────────
class VaRMethod(str, Enum):
    HISTORICAL  = "historical"
    PARAMETRIC  = "parametric"
    MONTE_CARLO = "monte_carlo"


@dataclass
class VaRConfig:
    confidence_levels: List[float] = field(default_factory=lambda: [0.95, 0.99])
    lookback_days: int   = 252
    mc_simulations: int  = 10_000
    mc_horizon_days: int = 1


@dataclass
class MDDConfig:
    alert_threshold: float = -0.10    # -10 % 이하시 경고
    critical_threshold: float = -0.20  # -20 % 이하시 위험


@dataclass
class StressTestConfig:
    # 충격 배율 (1.0 = 시나리오 수익률 그대로 적용)
    scenario_scale: float = 1.0
    include_recovery: bool = True


@dataclass
class CorrelationConfig:
    lookback_days: int    = 60
    n_clusters: int       = 3
    high_corr_threshold: float = 0.70   # 고상관 경고 기준
    linkage_method: str   = "ward"


@dataclass
class LeverageConfig:
    max_leverage: float  = 2.0
    base_leverage: float = 1.0
    min_leverage: float  = 0.0
    var_limit: float     = 0.02    # 1일 VaR 95% 한도 (2 %)
    mdd_limit: float     = 0.15   # MDD 한도 (15 %)
    vol_target: float    = 0.15   # 목표 연율화 변동성


# ─────────────────────────────────────────────
# 결과 dataclasses
# ─────────────────────────────────────────────
@dataclass
class VaRResult:
    method: str
    confidence_level: float
    var_1d: float          # 1일 VaR (포지션 대비 비율)
    cvar_1d: float         # 1일 CVaR (Expected Shortfall)
    var_dollar: float      # 달러 금액
    cvar_dollar: float
    portfolio_value: float
    details: Dict = field(default_factory=dict)

    def to_dict(self) -> dict: return asdict(self)
    def to_json(self) -> str:
        return json.dumps(self.to_dict(), cls=NumpyEncoder, ensure_ascii=False, indent=2)


@dataclass
class MDDResult:
    current_drawdown: float     # 현재 낙폭
    max_drawdown: float         # 전체 기간 최대낙폭
    peak_value: float
    trough_value: float
    peak_date: Optional[str]
    trough_date: Optional[str]
    recovery_date: Optional[str]
    drawdown_duration_days: int
    alert_level: str            # "normal" / "warning" / "critical"

    def to_dict(self) -> dict: return asdict(self)
    def to_json(self) -> str:
        return json.dumps(self.to_dict(), cls=NumpyEncoder, ensure_ascii=False, indent=2)


@dataclass
class StressTestResult:
    scenario_name: str
    portfolio_loss_pct: float
    portfolio_loss_dollar: float
    worst_asset: str
    worst_asset_loss: float
    asset_losses: Dict[str, float]
    details: Dict = field(default_factory=dict)

    def to_dict(self) -> dict: return asdict(self)
    def to_json(self) -> str:
        return json.dumps(self.to_dict(), cls=NumpyEncoder, ensure_ascii=False, indent=2)


@dataclass
class CorrelationRiskResult:
    avg_correlation: float
    max_correlation: float
    high_corr_pairs: List[Tuple[str, str, float]]
    clusters: Dict[int, List[str]]
    diversification_score: float      # 0(완전집중) ~ 1(완전분산)
    concentration_risk: bool
    details: Dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["high_corr_pairs"] = [list(p) for p in self.high_corr_pairs]
        return d
    def to_json(self) -> str:
        return json.dumps(self.to_dict(), cls=NumpyEncoder, ensure_ascii=False, indent=2)


@dataclass
class LeverageDecision:
    recommended_leverage: float
    current_leverage: float
    adjustment_reason: str
    risk_scores: Dict[str, float]
    should_reduce: bool

    def to_dict(self) -> dict: return asdict(self)
    def to_json(self) -> str:
        return json.dumps(self.to_dict(), cls=NumpyEncoder, ensure_ascii=False, indent=2)


# ─────────────────────────────────────────────
# 1) VaR / CVaR
# ─────────────────────────────────────────────
class VaRCalculator:
    """
    3가지 방법으로 VaR / CVaR 계산.

    portfolio_returns : 포트폴리오 일별 수익률 시리즈
    weights           : {ticker: weight} (dict) — 가중 수익률 계산용
    returns_matrix    : DataFrame (날짜 × 종목) — MC/Hist 다종목용
    """

    def __init__(self, config: VaRConfig):
        self.cfg = config

    # ── Historical VaR ──
    def historical(
        self,
        portfolio_returns: pd.Series,
        portfolio_value: float,
        confidence: float = 0.95,
    ) -> VaRResult:
        rets = portfolio_returns.dropna().tail(self.cfg.lookback_days)
        if len(rets) < 20:
            raise ValueError("Historical VaR: 데이터 부족 (최소 20일)")

        var_pct  = float(-np.percentile(rets, (1 - confidence) * 100))
        tail     = rets[rets <= -var_pct]
        cvar_pct = float(-tail.mean()) if len(tail) > 0 else var_pct

        return VaRResult(
            method="historical",
            confidence_level=confidence,
            var_1d=var_pct,
            cvar_1d=cvar_pct,
            var_dollar=var_pct * portfolio_value,
            cvar_dollar=cvar_pct * portfolio_value,
            portfolio_value=portfolio_value,
            details={
                "n_observations": int(len(rets)),
                "mean_return": float(rets.mean()),
                "std_return": float(rets.std()),
                "skewness": float(stats.skew(rets)),
                "kurtosis": float(stats.kurtosis(rets)),
            },
        )

    # ── Parametric VaR (정규분포 가정) ──
    def parametric(
        self,
        portfolio_returns: pd.Series,
        portfolio_value: float,
        confidence: float = 0.95,
    ) -> VaRResult:
        rets = portfolio_returns.dropna().tail(self.cfg.lookback_days)
        mu   = float(rets.mean())
        sigma = float(rets.std())

        z_score  = stats.norm.ppf(1 - confidence)
        var_pct  = float(-(mu + z_score * sigma))
        cvar_pct = float(-(mu - sigma * stats.norm.pdf(z_score) / (1 - confidence)))

        return VaRResult(
            method="parametric",
            confidence_level=confidence,
            var_1d=max(var_pct, 0.0),
            cvar_1d=max(cvar_pct, 0.0),
            var_dollar=max(var_pct, 0.0) * portfolio_value,
            cvar_dollar=max(cvar_pct, 0.0) * portfolio_value,
            portfolio_value=portfolio_value,
            details={
                "mean": mu,
                "std": sigma,
                "z_score": float(z_score),
                "distribution": "normal",
            },
        )

    # ── Monte Carlo VaR ──
    def monte_carlo(
        self,
        portfolio_returns: pd.Series,
        portfolio_value: float,
        confidence: float = 0.95,
        weights: Optional[Dict[str, float]] = None,
        returns_matrix: Optional[pd.DataFrame] = None,
    ) -> VaRResult:
        cfg = self.cfg
        rng = np.random.default_rng(seed=42)

        if returns_matrix is not None and weights is not None and len(returns_matrix.columns) > 1:
            # 다변량 MC: 상관관계 보존 Cholesky 분해
            rets_mat = returns_matrix.dropna().tail(cfg.lookback_days)
            tickers  = [t for t in weights if t in rets_mat.columns]
            w_arr    = np.array([weights[t] for t in tickers])
            w_arr    = w_arr / w_arr.sum()

            mu_vec   = rets_mat[tickers].mean().values
            cov_mat  = rets_mat[tickers].cov().values

            # Cholesky 분해 (정치성 보장)
            try:
                L = np.linalg.cholesky(cov_mat)
            except np.linalg.LinAlgError:
                cov_mat += np.eye(len(tickers)) * 1e-8
                L = np.linalg.cholesky(cov_mat)

            Z        = rng.standard_normal((cfg.mc_simulations, len(tickers)))
            sim_rets = mu_vec + Z @ L.T          # (n_sim × n_assets)
            port_sim = sim_rets @ w_arr           # (n_sim,)
        else:
            # 단변량 MC
            mu    = float(portfolio_returns.dropna().tail(cfg.lookback_days).mean())
            sigma = float(portfolio_returns.dropna().tail(cfg.lookback_days).std())
            port_sim = rng.normal(mu, sigma, cfg.mc_simulations)

        var_pct  = float(-np.percentile(port_sim, (1 - confidence) * 100))
        tail     = port_sim[port_sim <= -var_pct]
        cvar_pct = float(-tail.mean()) if len(tail) > 0 else var_pct

        return VaRResult(
            method="monte_carlo",
            confidence_level=confidence,
            var_1d=max(var_pct, 0.0),
            cvar_1d=max(cvar_pct, 0.0),
            var_dollar=max(var_pct, 0.0) * portfolio_value,
            cvar_dollar=max(cvar_pct, 0.0) * portfolio_value,
            portfolio_value=portfolio_value,
            details={
                "n_simulations": cfg.mc_simulations,
                "sim_mean": float(port_sim.mean()),
                "sim_std":  float(port_sim.std()),
                "multivariate": returns_matrix is not None and weights is not None,
            },
        )

    def compute_all(
        self,
        portfolio_returns: pd.Series,
        portfolio_value: float,
        weights: Optional[Dict[str, float]] = None,
        returns_matrix: Optional[pd.DataFrame] = None,
    ) -> Dict[str, List[VaRResult]]:
        """3가지 방법 × 복수 신뢰수준 일괄 계산"""
        results: Dict[str, List[VaRResult]] = {
            "historical": [], "parametric": [], "monte_carlo": []
        }
        for conf in self.cfg.confidence_levels:
            results["historical"].append(
                self.historical(portfolio_returns, portfolio_value, conf))
            results["parametric"].append(
                self.parametric(portfolio_returns, portfolio_value, conf))
            results["monte_carlo"].append(
                self.monte_carlo(portfolio_returns, portfolio_value, conf,
                                 weights, returns_matrix))
        return results


# ─────────────────────────────────────────────
# 2) MDD 실시간 추적
# ─────────────────────────────────────────────
class MDDTracker:
    """누적 최대낙폭(MDD) 실시간 추적기."""

    def __init__(self, config: MDDConfig):
        self.cfg = config
        self._equity: pd.Series = pd.Series(dtype=float)

    def update(self, equity_curve: pd.Series) -> MDDResult:
        """equity_curve: DatetimeIndex 인덱스의 포트폴리오 가치 시리즈"""
        self._equity = equity_curve.dropna()
        eq = self._equity

        if len(eq) < 2:
            return MDDResult(0.0, 0.0, float(eq.iloc[-1]) if len(eq) else 0.0,
                             0.0, None, None, None, 0, "normal")

        # 누적 최고점
        rolling_max = eq.cummax()
        drawdown    = (eq - rolling_max) / rolling_max

        max_dd      = float(drawdown.min())
        current_dd  = float(drawdown.iloc[-1])

        peak_idx    = drawdown.idxmin()
        trough_idx  = eq[:peak_idx].idxmax() if isinstance(peak_idx, pd.Timestamp) else None

        # 피크 → 트로프 정확히 재계산
        peak_idx2   = rolling_max.idxmax()
        trough_idx2 = drawdown.idxmin()

        peak_val    = float(rolling_max.max())
        trough_val  = float(eq[trough_idx2]) if trough_idx2 is not None else float(eq.min())

        # 낙폭 지속 일수
        in_dd = drawdown < 0
        dd_duration = int(in_dd.iloc[::-1].cumprod().sum()) if in_dd.any() else 0

        # 회복일 (현재까지 회복 못 하면 None)
        recovery_date = None
        if trough_idx2 is not None:
            post_trough = eq[trough_idx2:]
            recovered   = post_trough[post_trough >= peak_val]
            if len(recovered) > 0:
                recovery_date = str(recovered.index[0])

        # 경고 수준
        if current_dd <= self.cfg.critical_threshold:
            alert = "critical"
        elif current_dd <= self.cfg.alert_threshold:
            alert = "warning"
        else:
            alert = "normal"

        return MDDResult(
            current_drawdown=current_dd,
            max_drawdown=max_dd,
            peak_value=peak_val,
            trough_value=trough_val,
            peak_date=str(peak_idx2) if peak_idx2 is not None else None,
            trough_date=str(trough_idx2) if trough_idx2 is not None else None,
            recovery_date=recovery_date,
            drawdown_duration_days=dd_duration,
            alert_level=alert,
        )


# ─────────────────────────────────────────────
# 3) 스트레스 테스트
# ─────────────────────────────────────────────
# 역사적 시나리오 충격 (자산 클래스별 근사 수익률)
STRESS_SCENARIOS: Dict[str, Dict[str, float]] = {
    "2008_financial_crisis": {
        # 위기 절정기 (2008-09 ~ 2009-03) 근사 누적 충격
        "equity_us":     -0.52,
        "equity_intl":   -0.54,
        "equity_em":     -0.61,
        "bonds_govt":    +0.10,
        "bonds_corp":    -0.18,
        "bonds_hy":      -0.33,
        "commodities":   -0.50,
        "gold":          +0.04,
        "real_estate":   -0.60,
        "default":       -0.40,   # 분류 불명 자산
    },
    "2020_covid_crash": {
        # 2020-02-20 ~ 2020-03-23 급락 구간 근사
        "equity_us":     -0.34,
        "equity_intl":   -0.34,
        "equity_em":     -0.32,
        "bonds_govt":    +0.05,
        "bonds_corp":    -0.08,
        "bonds_hy":      -0.21,
        "commodities":   -0.40,
        "gold":          -0.03,
        "real_estate":   -0.38,
        "default":       -0.25,
    },
    "2022_rate_hike": {
        # 2022년 연준 급격한 금리 인상
        "equity_us":     -0.19,
        "equity_intl":   -0.16,
        "equity_em":     -0.22,
        "bonds_govt":    -0.14,
        "bonds_corp":    -0.16,
        "bonds_hy":      -0.12,
        "commodities":   +0.16,
        "gold":          -0.02,
        "real_estate":   -0.25,
        "default":       -0.18,
    },
}


class StressTester:
    """
    역사적 시나리오 기반 스트레스 테스트.
    포지션별 자산 유형을 매핑해 충격을 적용.
    """

    def __init__(self, config: StressTestConfig):
        self.cfg = config

    def run(
        self,
        positions: Dict[str, float],       # ticker → dollar_value
        asset_type_map: Dict[str, str],     # ticker → 자산 유형 키
        portfolio_value: float,
        scenario_name: str = "2008_financial_crisis",
    ) -> StressTestResult:
        scenario = STRESS_SCENARIOS.get(scenario_name)
        if scenario is None:
            raise ValueError(f"알 수 없는 시나리오: {scenario_name}. "
                             f"가능: {list(STRESS_SCENARIOS.keys())}")

        scale = self.cfg.scenario_scale
        asset_losses: Dict[str, float] = {}
        total_loss = 0.0

        for ticker, dollar_val in positions.items():
            asset_type = asset_type_map.get(ticker, "default")
            shock      = scenario.get(asset_type, scenario["default"])
            loss_pct   = shock * scale
            loss_dollar = dollar_val * loss_pct
            asset_losses[ticker] = float(loss_pct)
            total_loss += loss_dollar

        loss_pct_total = total_loss / portfolio_value if portfolio_value > 0 else 0.0
        worst           = min(asset_losses, key=asset_losses.get) if asset_losses else ""
        worst_loss      = asset_losses.get(worst, 0.0)

        return StressTestResult(
            scenario_name=scenario_name,
            portfolio_loss_pct=float(loss_pct_total),
            portfolio_loss_dollar=float(total_loss),
            worst_asset=worst,
            worst_asset_loss=float(worst_loss),
            asset_losses=asset_losses,
            details={
                "scenario_scale": scale,
                "n_positions": len(positions),
                "scenario_shocks": {k: v for k, v in scenario.items()},
            },
        )

    def run_all(
        self,
        positions: Dict[str, float],
        asset_type_map: Dict[str, str],
        portfolio_value: float,
    ) -> Dict[str, StressTestResult]:
        return {
            name: self.run(positions, asset_type_map, portfolio_value, name)
            for name in STRESS_SCENARIOS
        }


# ─────────────────────────────────────────────
# 4) 상관관계 리스크 & 군집화
# ─────────────────────────────────────────────
class CorrelationRiskAnalyzer:
    """
    포트폴리오 내 종목 간 상관관계를 분석하고
    계층적 군집화로 분산화 수준을 측정.
    """

    def __init__(self, config: CorrelationConfig):
        self.cfg = config

    def analyze(
        self,
        returns_matrix: pd.DataFrame,       # 날짜 × 종목 수익률
        weights: Optional[Dict[str, float]] = None,
    ) -> CorrelationRiskResult:
        cfg  = self.cfg
        rets = returns_matrix.dropna(how="all").tail(cfg.lookback_days)
        rets = rets.dropna(axis=1, how="any")

        if rets.shape[1] < 2:
            return CorrelationRiskResult(
                avg_correlation=0.0, max_correlation=0.0,
                high_corr_pairs=[], clusters={1: list(rets.columns)},
                diversification_score=1.0, concentration_risk=False,
                details={"note": "종목 수 부족"},
            )

        corr_matrix = rets.corr()
        tickers     = list(corr_matrix.columns)
        n           = len(tickers)

        # 평균·최대 상관계수 (대각선 제외)
        mask     = np.triu(np.ones((n, n), dtype=bool), k=1)
        corr_arr = corr_matrix.values
        upper    = corr_arr[mask]

        avg_corr = float(upper.mean()) if len(upper) > 0 else 0.0
        max_corr = float(upper.max())  if len(upper) > 0 else 0.0

        # 고상관 쌍 탐지
        high_pairs: List[Tuple[str, str, float]] = []
        for i in range(n):
            for j in range(i + 1, n):
                c = float(corr_arr[i, j])
                if abs(c) >= cfg.high_corr_threshold:
                    high_pairs.append((tickers[i], tickers[j], c))
        high_pairs.sort(key=lambda x: -abs(x[2]))

        # 계층적 군집화 (Ward linkage)
        dist_matrix = np.sqrt(np.clip((1 - corr_arr) / 2, 0, 1))
        np.fill_diagonal(dist_matrix, 0)
        try:
            condensed = squareform(dist_matrix, checks=False)
            Z         = linkage(condensed, method=cfg.linkage_method)
            labels    = fcluster(Z, t=cfg.n_clusters, criterion="maxclust")
        except Exception:
            labels = np.ones(n, dtype=int)

        clusters: Dict[int, List[str]] = {}
        for idx, lab in enumerate(labels):
            clusters.setdefault(int(lab), []).append(tickers[idx])

        # 분산화 점수 (Diversification Ratio 근사)
        if weights:
            w  = np.array([weights.get(t, 1.0 / n) for t in tickers])
            w  = w / w.sum()
        else:
            w  = np.ones(n) / n

        vols    = rets.std().values
        port_vol = float(np.sqrt(w @ corr_arr @ w * (vols @ w) ** 2 + 1e-10))
        wtd_vol  = float(np.dot(w, vols))
        div_score = min(wtd_vol / (port_vol + 1e-10), 1.0) if port_vol > 0 else 1.0

        concentration_risk = (
            len(high_pairs) > n * 0.3 or
            avg_corr > cfg.high_corr_threshold or
            max(len(v) for v in clusters.values()) / n > 0.6
        )

        return CorrelationRiskResult(
            avg_correlation=avg_corr,
            max_correlation=max_corr,
            high_corr_pairs=high_pairs[:10],   # 상위 10쌍만
            clusters=clusters,
            diversification_score=float(div_score),
            concentration_risk=concentration_risk,
            details={
                "n_assets": n,
                "lookback_days": cfg.lookback_days,
                "n_clusters": cfg.n_clusters,
                "linkage_method": cfg.linkage_method,
            },
        )


# ─────────────────────────────────────────────
# 5) 레버리지 자동 조절
# ─────────────────────────────────────────────
class LeverageController:
    """
    VaR / MDD / 변동성 지표를 종합하여
    적정 레버리지 배율을 계산·권고.
    """

    def __init__(self, config: LeverageConfig):
        self.cfg = config

    def compute(
        self,
        current_leverage: float,
        var_result: Optional[VaRResult]  = None,
        mdd_result: Optional[MDDResult]  = None,
        portfolio_returns: Optional[pd.Series] = None,
    ) -> LeverageDecision:
        cfg = self.cfg
        risk_scores: Dict[str, float] = {}
        reasons: List[str] = []

        # ── VaR 스코어 (var_1d / var_limit 비율) ──
        var_score = 0.0
        if var_result:
            var_score = var_result.var_1d / cfg.var_limit if cfg.var_limit > 0 else 0.0
            risk_scores["var_score"] = float(var_score)
            if var_score > 1.0:
                reasons.append(f"VaR({var_result.var_1d:.2%}) > 한도({cfg.var_limit:.2%})")

        # ── MDD 스코어 ──
        mdd_score = 0.0
        if mdd_result:
            mdd_score = abs(mdd_result.current_drawdown) / cfg.mdd_limit if cfg.mdd_limit > 0 else 0.0
            risk_scores["mdd_score"] = float(mdd_score)
            if mdd_score > 1.0:
                reasons.append(f"MDD({mdd_result.current_drawdown:.2%}) > 한도(-{cfg.mdd_limit:.2%})")

        # ── 변동성 스코어 ──
        vol_score = 0.0
        if portfolio_returns is not None and len(portfolio_returns.dropna()) >= 5:
            realized_vol = float(portfolio_returns.dropna().std() * math.sqrt(252))
            vol_score    = realized_vol / cfg.vol_target if cfg.vol_target > 0 else 0.0
            risk_scores["vol_score"] = float(vol_score)
            risk_scores["realized_vol"] = float(realized_vol)
            if vol_score > 1.0:
                reasons.append(f"실현변동성({realized_vol:.2%}) > 목표({cfg.vol_target:.2%})")

        # ── 종합 리스크 점수 → 권고 레버리지 ──
        combined_score = max(var_score, mdd_score, vol_score)
        if combined_score <= 0:
            combined_score = 1.0  # 데이터 없을 때 현 레버리지 유지

        raw_leverage = cfg.base_leverage / combined_score
        recommended  = float(np.clip(raw_leverage, cfg.min_leverage, cfg.max_leverage))
        should_reduce = recommended < current_leverage

        reason_str = "; ".join(reasons) if reasons else "정상 범위"

        return LeverageDecision(
            recommended_leverage=recommended,
            current_leverage=float(current_leverage),
            adjustment_reason=reason_str,
            risk_scores=risk_scores,
            should_reduce=should_reduce,
        )


# ─────────────────────────────────────────────
# 통합 PortfolioRiskManager
# ─────────────────────────────────────────────
@dataclass
class PortfolioRiskReport:
    var_results: Dict[str, List[dict]]
    mdd: dict
    stress_tests: Dict[str, dict]
    correlation: dict
    leverage: dict
    summary: Dict[str, float]

    def to_json(self) -> str:
        return json.dumps(asdict(self), cls=NumpyEncoder, ensure_ascii=False, indent=2)


class PortfolioRiskManager:
    """
    5개 리스크 모듈 통합 퍼사드.

    run_full_report() 한 번으로 전체 리스크 리포트 생성.
    """

    def __init__(
        self,
        var_config:      Optional[VaRConfig]           = None,
        mdd_config:      Optional[MDDConfig]           = None,
        stress_config:   Optional[StressTestConfig]    = None,
        corr_config:     Optional[CorrelationConfig]   = None,
        leverage_config: Optional[LeverageConfig]      = None,
    ):
        self.var_calc  = VaRCalculator(var_config or VaRConfig())
        self.mdd_track = MDDTracker(mdd_config or MDDConfig())
        self.stress    = StressTester(stress_config or StressTestConfig())
        self.corr      = CorrelationRiskAnalyzer(corr_config or CorrelationConfig())
        self.leverage  = LeverageController(leverage_config or LeverageConfig())

    def run_full_report(
        self,
        portfolio_returns: pd.Series,
        equity_curve: pd.Series,
        portfolio_value: float,
        positions: Optional[Dict[str, float]] = None,
        weights: Optional[Dict[str, float]] = None,
        returns_matrix: Optional[pd.DataFrame] = None,
        asset_type_map: Optional[Dict[str, str]] = None,
        current_leverage: float = 1.0,
    ) -> PortfolioRiskReport:
        """
        전체 리스크 리포트 생성.

        Parameters
        ----------
        portfolio_returns : 포트폴리오 일별 수익률
        equity_curve      : 포트폴리오 가치 시계열
        portfolio_value   : 현재 포트폴리오 총 가치
        positions         : {ticker: dollar_amount}
        weights           : {ticker: weight}
        returns_matrix    : DataFrame(날짜 × 종목 수익률)
        asset_type_map    : {ticker: asset_type_key}
        current_leverage  : 현재 레버리지
        """

        # ── VaR ──
        var_all = self.var_calc.compute_all(
            portfolio_returns, portfolio_value, weights, returns_matrix
        )
        var_dicts = {
            method: [r.to_dict() for r in results]
            for method, results in var_all.items()
        }
        # 95% VaR 대표값
        var_95 = var_all["historical"][0] if var_all["historical"] else None

        # ── MDD ──
        mdd_result = self.mdd_track.update(equity_curve)

        # ── 스트레스 테스트 ──
        stress_results: Dict[str, dict] = {}
        if positions and asset_type_map:
            for name, res in self.stress.run_all(
                positions, asset_type_map, portfolio_value
            ).items():
                stress_results[name] = res.to_dict()

        # ── 상관관계 ──
        corr_result: dict = {}
        if returns_matrix is not None and len(returns_matrix.columns) >= 2:
            corr_result = self.corr.analyze(returns_matrix, weights).to_dict()

        # ── 레버리지 ──
        lev_decision = self.leverage.compute(
            current_leverage=current_leverage,
            var_result=var_95,
            mdd_result=mdd_result,
            portfolio_returns=portfolio_returns,
        )

        # ── 요약 ──
        summary = {
            "portfolio_value": float(portfolio_value),
            "var_95_hist": float(var_95.var_1d) if var_95 else 0.0,
            "cvar_95_hist": float(var_95.cvar_1d) if var_95 else 0.0,
            "current_drawdown": float(mdd_result.current_drawdown),
            "max_drawdown": float(mdd_result.max_drawdown),
            "mdd_alert": mdd_result.alert_level,
            "recommended_leverage": float(lev_decision.recommended_leverage),
            "leverage_should_reduce": bool(lev_decision.should_reduce),
            "avg_correlation": float(corr_result.get("avg_correlation", 0.0)),
            "concentration_risk": bool(corr_result.get("concentration_risk", False)),
        }

        logger.info(
            f"[PortfolioRisk] VaR95={summary['var_95_hist']:.3%} | "
            f"MDD={summary['current_drawdown']:.3%} ({summary['mdd_alert']}) | "
            f"Leverage 권고={summary['recommended_leverage']:.2f}x"
        )

        return PortfolioRiskReport(
            var_results=var_dicts,
            mdd=mdd_result.to_dict(),
            stress_tests=stress_results,
            correlation=corr_result,
            leverage=lev_decision.to_dict(),
            summary=summary,
        )


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────
def _demo_cli():
    import argparse

    parser = argparse.ArgumentParser(description="PortfolioRiskManager 데모 CLI")
    parser.add_argument("--n-assets",  type=int,   default=5)
    parser.add_argument("--n-days",    type=int,   default=504)
    parser.add_argument("--pv",        type=float, default=10_000_000, help="포트폴리오 가치 ($)")
    parser.add_argument("--leverage",  type=float, default=1.2)
    parser.add_argument("--seed",      type=int,   default=42)
    args = parser.parse_args()

    rng     = np.random.default_rng(args.seed)
    n, d    = args.n_assets, args.n_days
    tickers = [f"ASSET_{i}" for i in range(n)]

    # 가상 수익률 행렬 (상관관계 포함)
    corr_base   = np.full((n, n), 0.4)
    np.fill_diagonal(corr_base, 1.0)
    L           = np.linalg.cholesky(corr_base)
    raw         = rng.normal(4e-4, 0.012, (d, n))
    corr_rets   = raw @ L.T
    ret_df      = pd.DataFrame(corr_rets, columns=tickers,
                               index=pd.bdate_range("2022-01-01", periods=d))

    port_ret    = ret_df.mean(axis=1)
    equity      = (1_000_000 * (1 + port_ret).cumprod()).rename("equity")
    weights     = {t: 1.0 / n for t in tickers}
    positions   = {t: args.pv / n for t in tickers}
    asset_types = {t: "equity_us" for t in tickers}

    mgr    = PortfolioRiskManager()
    report = mgr.run_full_report(
        portfolio_returns=port_ret,
        equity_curve=equity,
        portfolio_value=args.pv,
        positions=positions,
        weights=weights,
        returns_matrix=ret_df,
        asset_type_map=asset_types,
        current_leverage=args.leverage,
    )

    print("\n" + "=" * 60)
    print("  PortfolioRiskManager 전체 리포트  (요약)")
    print("=" * 60)
    print(json.dumps(report.summary, cls=NumpyEncoder, ensure_ascii=False, indent=2))
    print("=" * 60)
    print("\n[VaR 상세 - Historical 95%]")
    print(json.dumps(report.var_results["historical"][0], cls=NumpyEncoder,
                     ensure_ascii=False, indent=2))
    print("\n[스트레스 테스트 - 2008 금융위기]")
    if report.stress_tests:
        st = report.stress_tests.get("2008_financial_crisis", {})
        print(json.dumps({k: v for k, v in st.items() if k != "details"},
                         cls=NumpyEncoder, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    _demo_cli()
PYEOF_PORTFOLIO_RISK

# ── 4) risk/risk_manager.py ────────────────────────────────────
cat > "risk/risk_manager.py" << 'PYEOF_RISK_MANAGER'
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
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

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
                INSERT OR REPLACE INTO risk_events
                (event_id, timestamp, event_type, risk_level, action,
                 ticker, description, metrics, resolved)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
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
PYEOF_RISK_MANAGER

echo "✅ Phase 4 파일 생성 완료!"
