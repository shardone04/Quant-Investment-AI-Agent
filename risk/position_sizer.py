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
