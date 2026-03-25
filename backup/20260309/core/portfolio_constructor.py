from __future__ import annotations
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

from core.market_regime import MarketRegime, RegimeState, NumpyEncoder
from core.strategy_selector import SelectionResult

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────

MIN_WEIGHT          = 0.005      # 종목 최소 비중 (0.5%)
MAX_WEIGHT          = 0.15       # 종목 최대 비중 (15%)
MAX_TURNOVER        = 0.30       # 1회 최대 턴오버 (30%)
TRANSACTION_COST    = 0.001      # 편도 거래비용 (10 bps)
MAX_SECTOR_WEIGHT   = 0.35       # 섹터 최대 비중
RISK_FREE_RATE      = 0.05       # 무위험 수익률 (연)
MIN_ASSETS          = 5          # 최소 편입 자산 수
REBALANCE_THRESHOLD = 0.02       # 재조정 임계값 (드리프트 2% 이상 시)


# ─────────────────────────────────────────────
# DataClasses
# ─────────────────────────────────────────────

@dataclass
class Signal:
    """전략에서 올라오는 종목별 신호"""
    ticker:   str
    value:    float          # -1.0 ~ +1.0 (음수=숏, 양수=롱)
    strategy: str
    confidence: float = 1.0  # 0~1

    def __post_init__(self) -> None:
        self.value = float(np.clip(self.value, -1.0, 1.0))
        self.confidence = float(np.clip(self.confidence, 0.0, 1.0))


@dataclass
class PortfolioWeight:
    """종목별 목표 비중"""
    ticker:          str
    target_weight:   float        # 목표 비중 (음수=숏)
    current_weight:  float = 0.0  # 현재 비중
    trade_weight:    float = 0.0  # 매매 비중 (target - current)
    risk_budget:     float = 0.0  # 할당된 리스크 예산
    strategy_source: str   = ""   # 어떤 전략에서 왔는지

    @property
    def abs_trade(self) -> float:
        return abs(self.trade_weight)

    def to_dict(self) -> dict:
        return {
            "ticker":         self.ticker,
            "target_weight":  round(self.target_weight, 6),
            "current_weight": round(self.current_weight, 6),
            "trade_weight":   round(self.trade_weight, 6),
            "risk_budget":    round(self.risk_budget, 6),
            "strategy_source": self.strategy_source,
        }


@dataclass
class PortfolioConstruction:
    """포트폴리오 구성 결과"""
    weights:           dict[str, PortfolioWeight]   # ticker → PortfolioWeight
    total_long:        float
    total_short:       float
    gross_exposure:    float
    net_exposure:      float
    expected_turnover: float
    estimated_cost:    float           # 거래비용 추정 (비중 기준)
    n_long:            int
    n_short:           int
    risk_budget_used:  dict[str, float]   # 전략별 리스크 예산 소비
    constructed_at:    datetime = field(default_factory=datetime.utcnow)
    notes:             list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "weights":           {t: w.to_dict() for t, w in self.weights.items()},
            "total_long":        round(self.total_long, 6),
            "total_short":       round(self.total_short, 6),
            "gross_exposure":    round(self.gross_exposure, 6),
            "net_exposure":      round(self.net_exposure, 6),
            "expected_turnover": round(self.expected_turnover, 6),
            "estimated_cost":    round(self.estimated_cost, 6),
            "n_long":            self.n_long,
            "n_short":           self.n_short,
            "risk_budget_used":  {k: round(v, 6) for k, v in self.risk_budget_used.items()},
            "constructed_at":    self.constructed_at.isoformat(),
            "notes":             self.notes,
        }

    def summary(self) -> str:
        lines = [
            "## 포트폴리오 구성 결과",
            f"  롱  포지션: {self.n_long:3d}개  ({self.total_long:.1%})",
            f"  숏  포지션: {self.n_short:3d}개  ({self.total_short:.1%})",
            f"  그로스 익스포저: {self.gross_exposure:.2f}x",
            f"  넷   익스포저: {self.net_exposure:+.2f}x",
            f"  예상 턴오버:  {self.expected_turnover:.1%}",
            f"  예상 거래비용: {self.estimated_cost:.3%}",
            "",
            "### 상위 10 포지션",
        ]
        top10 = sorted(
            self.weights.values(),
            key=lambda w: abs(w.target_weight),
            reverse=True,
        )[:10]
        for w in top10:
            direction = "▲" if w.target_weight > 0 else "▼"
            bar = "█" * int(abs(w.target_weight) * 200)
            lines.append(
                f"  {direction} {w.ticker:8s}: {w.target_weight:+.2%}  {bar}"
            )
        if self.notes:
            lines += ["", "### 주의사항"]
            for n in self.notes:
                lines.append(f"  ⚠ {n}")
        return "\n".join(lines)


# ─────────────────────────────────────────────
# Covariance Estimator
# ─────────────────────────────────────────────

def _ledoit_wolf_cov(returns: pd.DataFrame, shrinkage: float = 0.1) -> np.ndarray:
    """
    Ledoit-Wolf 방식 공분산 추정 (간소화).
    shrinkage : 0=sample cov, 1=diagonal target
    """
    R   = returns.fillna(0).values
    T, N = R.shape
    if T < 2:
        return np.eye(N) * 0.0001

    sample_cov = np.cov(R.T) if N > 1 else np.array([[float(np.var(R))]])
    if sample_cov.ndim == 0:
        sample_cov = np.array([[float(sample_cov)]])

    # Target: scaled identity
    mu_cov = np.trace(sample_cov) / N
    target = mu_cov * np.eye(N)

    cov = (1 - shrinkage) * sample_cov + shrinkage * target

    # 양정치 보장
    eigvals = np.linalg.eigvalsh(cov)
    if eigvals.min() < 1e-8:
        cov += (abs(eigvals.min()) + 1e-6) * np.eye(N)

    return cov


# ─────────────────────────────────────────────
# Signal Aggregator
# ─────────────────────────────────────────────

def _aggregate_signals(
    signals: list[Signal],
    strategy_weights: dict[str, float],
) -> dict[str, float]:
    """
    전략별 신호 → 종목별 가중 평균 신호 통합.

    반환: {ticker: aggregated_signal (-1~+1)}
    """
    # ticker → {strategy: [signal_value * confidence, ...]}
    agg: dict[str, list[float]] = {}

    for sig in signals:
        w_strat = strategy_weights.get(sig.strategy, 0.0)
        if w_strat <= 0:
            continue
        effective = sig.value * sig.confidence * w_strat
        agg.setdefault(sig.ticker, []).append(effective)

    return {ticker: float(np.sum(vals)) for ticker, vals in agg.items()}


# ─────────────────────────────────────────────
# Risk Budget Allocator
# ─────────────────────────────────────────────

def _risk_budget_weights(
    tickers: list[str],
    cov: np.ndarray,
    budget: np.ndarray,       # (N,) 정규화된 리스크 예산
    max_iter: int = 200,
    tol: float = 1e-8,
) -> np.ndarray:
    """
    Risk Budgeting (Equal/Custom Risk Contribution).
    Newton-Raphson 방식으로 w 계산.

    반환: (N,) 양수 비중 (합=1)
    """
    N = len(tickers)
    budget = np.maximum(budget, 1e-8)
    budget = budget / budget.sum()

    w = np.ones(N) / N
    for _ in range(max_iter):
        sigma_p = np.sqrt(w @ cov @ w + 1e-12)
        mrc     = cov @ w / sigma_p          # Marginal Risk Contribution
        rc      = w * mrc                    # Risk Contribution
        rc_sum  = rc.sum()
        if rc_sum < 1e-12:
            break
        rc_norm = rc / rc_sum

        grad = rc_norm - budget
        if np.max(np.abs(grad)) < tol:
            break

        # 업데이트: 예산보다 많은 자산은 줄이고 적은 자산은 늘림
        w = w * (budget / np.maximum(rc_norm, 1e-12)) ** 0.5
        w = np.maximum(w, 1e-12)
        w = w / w.sum()

    return w


# ─────────────────────────────────────────────
# Turnover Minimizer
# ─────────────────────────────────────────────

def _minimize_turnover(
    target: dict[str, float],
    current: dict[str, float],
    max_turnover: float = MAX_TURNOVER,
    threshold: float = REBALANCE_THRESHOLD,
) -> dict[str, float]:
    """
    거래비용과 턴오버를 최소화하면서 목표 비중에 근접.
    - 드리프트가 threshold 미만인 종목은 조정하지 않음
    - 총 조정 비중이 max_turnover 초과 시 우선순위에 따라 제한
    """
    all_tickers = set(target.keys()) | set(current.keys())
    adjusted    = dict(current)

    # 드리프트 계산
    drifts = {
        t: abs(target.get(t, 0.0) - current.get(t, 0.0))
        for t in all_tickers
    }

    # 임계값 이상 종목만 우선순위 조정
    candidates = sorted(
        [(t, d) for t, d in drifts.items() if d >= threshold],
        key=lambda x: -x[1],    # 드리프트 큰 순
    )

    total_trade = 0.0
    for ticker, drift in candidates:
        remaining = max_turnover - total_trade
        if remaining <= 0:
            break

        tgt = target.get(ticker, 0.0)
        cur = adjusted.get(ticker, 0.0)
        delta = tgt - cur

        # 턴오버 제한 적용
        if abs(delta) > remaining:
            delta = np.sign(delta) * remaining

        adjusted[ticker] = cur + delta
        total_trade += abs(delta)

    # 제외 종목(목표=0 이고 현재도 0) 제거
    adjusted = {t: w for t, w in adjusted.items() if abs(w) > 1e-8}
    return adjusted


# ─────────────────────────────────────────────
# Portfolio Constructor
# ─────────────────────────────────────────────

class PortfolioConstructor:
    """
    전략 신호 통합 → 종목별 목표 비중 계산 → 리스크 예산 배분.

    Parameters
    ----------
    max_weight        : 종목 최대 비중
    min_weight        : 종목 최소 비중 (이하 제거)
    max_gross_exposure: 최대 그로스 익스포저 배율
    max_turnover      : 1회 최대 턴오버
    transaction_cost  : 편도 거래비용
    max_sector_weight : 섹터 최대 비중
    lookback_vol      : 변동성 추정 기간 (일)
    """

    def __init__(
        self,
        max_weight:         float = MAX_WEIGHT,
        min_weight:         float = MIN_WEIGHT,
        max_gross_exposure: float = 1.0,
        max_turnover:       float = MAX_TURNOVER,
        transaction_cost:   float = TRANSACTION_COST,
        max_sector_weight:  float = MAX_SECTOR_WEIGHT,
        lookback_vol:       int   = 60,
    ):
        self.max_weight         = max_weight
        self.min_weight         = min_weight
        self.max_gross_exposure = max_gross_exposure
        self.max_turnover       = max_turnover
        self.transaction_cost   = transaction_cost
        self.max_sector_weight  = max_sector_weight
        self.lookback_vol       = lookback_vol

        self._prev_weights: dict[str, float] = {}
        self._construction_history: list[PortfolioConstruction] = []

    # ── 비중 스케일링 (그로스 한도 적용) ───────────
    def _scale_to_gross(self, weights: dict[str, float]) -> dict[str, float]:
        gross = sum(abs(v) for v in weights.values())
        if gross < 1e-8:
            return weights
        limit = self.max_gross_exposure
        if gross > limit:
            factor = limit / gross
            weights = {k: v * factor for k, v in weights.items()}
        return weights

    # ── 종목 비중 클리핑 ───────────────────────────
    def _clip_weights(self, weights: dict[str, float]) -> dict[str, float]:
        clipped = {}
        for ticker, w in weights.items():
            if abs(w) < self.min_weight:
                continue
            clipped[ticker] = float(np.clip(w, -self.max_weight, self.max_weight))
        return clipped

    # ── 섹터 제약 ──────────────────────────────────
    def _apply_sector_constraint(
        self,
        weights: dict[str, float],
        sector_map: dict[str, str],
    ) -> dict[str, float]:
        if not sector_map:
            return weights

        sector_totals: dict[str, float] = {}
        for ticker, w in weights.items():
            sector = sector_map.get(ticker, "Unknown")
            sector_totals[sector] = sector_totals.get(sector, 0.0) + abs(w)

        adjusted = dict(weights)
        for sector, total in sector_totals.items():
            if total > self.max_sector_weight:
                scale = self.max_sector_weight / total
                for ticker, w in adjusted.items():
                    if sector_map.get(ticker) == sector:
                        adjusted[ticker] = w * scale

        return adjusted

    # ── 리스크 예산 기반 비중 계산 ─────────────────
    def _risk_budget_allocation(
        self,
        signal_weights: dict[str, float],
        returns: pd.DataFrame,
        strategy_weights: dict[str, float],
    ) -> dict[str, float]:
        """
        신호 기반 방향 유지 + Risk Budgeting으로 크기 결정.
        """
        tickers = [t for t in signal_weights if abs(signal_weights[t]) > 1e-6]
        if not tickers:
            return {}

        N = len(tickers)
        # 리스크 예산: 신호 강도에 비례
        sig_vals  = np.array([abs(signal_weights[t]) for t in tickers])
        budget    = sig_vals / sig_vals.sum() if sig_vals.sum() > 1e-8 else np.ones(N) / N

        # 공분산 추정
        if returns is not None and len(returns) >= 10:
            ret_sub = returns.reindex(columns=tickers).fillna(0).iloc[-self.lookback_vol:]
            cov     = _ledoit_wolf_cov(ret_sub) * 252
        else:
            cov = np.eye(N) * 0.04    # 기본 20% 변동성

        rb_w = _risk_budget_weights(tickers, cov, budget)

        # 방향 복원 (신호 부호 적용)
        result: dict[str, float] = {}
        for i, ticker in enumerate(tickers):
            direction = np.sign(signal_weights[ticker])
            result[ticker] = float(direction * rb_w[i])

        return result

    # ── 메인 구성 API ─────────────────────────────
    def construct(
        self,
        signals:           list[Signal],
        selection_result:  SelectionResult,
        returns:           Optional[pd.DataFrame] = None,
        current_weights:   Optional[dict[str, float]] = None,
        sector_map:        Optional[dict[str, str]] = None,
        regime:            Optional[MarketRegime] = None,
    ) -> PortfolioConstruction:
        """
        포트폴리오 구성 메인 함수.

        Parameters
        ----------
        signals           : 전략들이 반환한 Signal 리스트
        selection_result  : Claude 전략 선택 결과 (가중치 포함)
        returns           : 종목별 일별 수익률 DataFrame (공분산 추정용)
        current_weights   : 현재 보유 비중 dict (턴오버 제어용)
        sector_map        : {ticker: sector} 섹터 분류 (제약 조건용)
        regime            : 현재 시장 체제 (체제별 조정용)

        Returns
        -------
        PortfolioConstruction
        """
        notes: list[str] = []
        current = current_weights or self._prev_weights or {}

        # ── STEP 1: 신호 통합 ──────────────────────
        agg_signals = _aggregate_signals(signals, selection_result.weights)

        if not agg_signals:
            logger.warning("집계된 신호 없음 → 빈 포트폴리오 반환")
            return self._empty_construction()

        # ── STEP 2: 체제별 신호 강도 조정 ────────────
        max_gross = min(
            self.max_gross_exposure,
            selection_result.max_gross_exposure,
        )
        if regime == MarketRegime.CRISIS:
            # Crisis: 신호 강도 절반으로
            agg_signals = {t: v * 0.5 for t, v in agg_signals.items()}
            notes.append("Crisis 체제 — 신호 강도 50% 감소")
        elif regime == MarketRegime.BEAR:
            # Bear: 롱 신호 감소, 숏 신호 유지
            agg_signals = {
                t: v * 0.7 if v > 0 else v
                for t, v in agg_signals.items()
            }
            notes.append("Bear 체제 — 롱 신호 30% 감소")

        # ── STEP 3: 리스크 예산 배분 ─────────────────
        raw_weights = self._risk_budget_allocation(
            signal_weights=agg_signals,
            returns=returns if returns is not None else pd.DataFrame(),
            strategy_weights=selection_result.weights,
        )

        if not raw_weights:
            return self._empty_construction()

        # ── STEP 4: 제약 조건 적용 ────────────────────
        # 4a. 그로스 익스포저 스케일링
        raw_weights = {
            t: w * max_gross for t, w in raw_weights.items()
        }
        raw_weights = self._scale_to_gross(raw_weights)

        # 4b. 섹터 제약
        if sector_map:
            raw_weights = self._apply_sector_constraint(raw_weights, sector_map)

        # 4c. 종목 비중 클리핑
        raw_weights = self._clip_weights(raw_weights)

        if len(raw_weights) < MIN_ASSETS:
            notes.append(f"편입 종목 수 부족 ({len(raw_weights)} < {MIN_ASSETS})")

        # ── STEP 5: 턴오버 최소화 ─────────────────────
        adjusted = _minimize_turnover(
            target=raw_weights,
            current=current,
            max_turnover=self.max_turnover,
            threshold=REBALANCE_THRESHOLD,
        )

        # ── STEP 6: 매매 비중 & 비용 계산 ────────────
        pw_dict: dict[str, PortfolioWeight] = {}
        for ticker, tgt in adjusted.items():
            cur_w    = current.get(ticker, 0.0)
            trade_w  = tgt - cur_w

            # 리스크 예산 = 목표비중² / gross² (근사)
            gross_sq = sum(v ** 2 for v in adjusted.values()) or 1.0
            rb       = tgt ** 2 / gross_sq

            # 어떤 전략이 가장 많이 기여했는지
            contributing = max(
                selection_result.weights.items(),
                key=lambda x: x[1],
            )[0]

            pw_dict[ticker] = PortfolioWeight(
                ticker=ticker,
                target_weight=tgt,
                current_weight=cur_w,
                trade_weight=trade_w,
                risk_budget=rb,
                strategy_source=contributing,
            )

        # ── STEP 7: 포트폴리오 통계 ───────────────────
        long_w  = {t: w for t, w in adjusted.items() if w > 0}
        short_w = {t: w for t, w in adjusted.items() if w < 0}

        total_long  = sum(long_w.values())
        total_short = sum(abs(v) for v in short_w.values())
        gross_exp   = total_long + total_short
        net_exp     = total_long - total_short

        turnover = sum(
            abs(adjusted.get(t, 0.0) - current.get(t, 0.0))
            for t in set(adjusted) | set(current)
        )
        est_cost = turnover * self.transaction_cost

        # 전략별 리스크 예산 소비
        rb_used: dict[str, float] = {s: 0.0 for s in selection_result.weights}
        for pw in pw_dict.values():
            rb_used[pw.strategy_source] = (
                rb_used.get(pw.strategy_source, 0.0) + pw.risk_budget
            )

        construction = PortfolioConstruction(
            weights=pw_dict,
            total_long=total_long,
            total_short=total_short,
            gross_exposure=gross_exp,
            net_exposure=net_exp,
            expected_turnover=turnover,
            estimated_cost=est_cost,
            n_long=len(long_w),
            n_short=len(short_w),
            risk_budget_used=rb_used,
            notes=notes,
        )

        self._prev_weights = adjusted
        self._construction_history.append(construction)

        logger.info(
            "포트폴리오 구성 완료: 롱=%d 숏=%d gross=%.2fx turnover=%.1f%%",
            len(long_w), len(short_w), gross_exp, turnover * 100,
        )
        return construction

    # ── 빈 포트폴리오 ────────────────────────────
    def _empty_construction(self) -> PortfolioConstruction:
        return PortfolioConstruction(
            weights={}, total_long=0, total_short=0,
            gross_exposure=0, net_exposure=0,
            expected_turnover=0, estimated_cost=0,
            n_long=0, n_short=0,
            risk_budget_used={},
            notes=["신호 없음 — 빈 포트폴리오"],
        )

    # ── 재조정 필요 여부 판단 ─────────────────────
    def needs_rebalance(
        self,
        current_weights: dict[str, float],
        target_weights: dict[str, float],
    ) -> bool:
        all_tickers = set(current_weights) | set(target_weights)
        max_drift = max(
            abs(target_weights.get(t, 0.0) - current_weights.get(t, 0.0))
            for t in all_tickers
        ) if all_tickers else 0.0
        return max_drift >= REBALANCE_THRESHOLD

    # ── 비용 예측 ────────────────────────────────
    def estimate_cost(
        self,
        current_weights: dict[str, float],
        target_weights:  dict[str, float],
    ) -> float:
        all_tickers = set(current_weights) | set(target_weights)
        turnover = sum(
            abs(target_weights.get(t, 0.0) - current_weights.get(t, 0.0))
            for t in all_tickers
        )
        return turnover * self.transaction_cost

    # ── 히스토리 ─────────────────────────────────
    def history(self, n: int = 5) -> list[dict]:
        return [c.to_dict() for c in self._construction_history[-n:]]

    def latest(self) -> Optional[PortfolioConstruction]:
        return self._construction_history[-1] if self._construction_history else None

    def to_json(self, construction: PortfolioConstruction) -> str:
        return json.dumps(
            construction.to_dict(), cls=NumpyEncoder,
            ensure_ascii=False, indent=2,
        )


# ─────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────

def create_constructor(
    max_weight:         float = MAX_WEIGHT,
    min_weight:         float = MIN_WEIGHT,
    max_gross_exposure: float = 1.0,
    max_turnover:       float = MAX_TURNOVER,
    transaction_cost:   float = TRANSACTION_COST,
) -> PortfolioConstructor:
    return PortfolioConstructor(
        max_weight=max_weight,
        min_weight=min_weight,
        max_gross_exposure=max_gross_exposure,
        max_turnover=max_turnover,
        transaction_cost=transaction_cost,
    )


# ─────────────────────────────────────────────
# CLI / Quick Test
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(description="Portfolio Constructor")
    parser.add_argument("--regime", default="bull",
                        choices=[r.value for r in MarketRegime])
    parser.add_argument("--n-assets", type=int, default=20)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    from core.strategy_selector import SelectionResult, AVAILABLE_STRATEGIES

    np.random.seed(42)
    tickers = [f"STOCK{i:02d}" for i in range(args.n_assets)]

    # 더미 신호
    signals = []
    for strat in AVAILABLE_STRATEGIES:
        for ticker in tickers:
            signals.append(Signal(
                ticker=ticker,
                value=float(np.random.uniform(-0.8, 0.8)),
                strategy=strat,
                confidence=float(np.random.uniform(0.5, 1.0)),
            ))

    # 더미 선택 결과
    sel = SelectionResult(
        weights={"momentum": 0.4, "factor": 0.25, "ml_ensemble": 0.2,
                 "ensemble": 0.1, "mean_reversion": 0.05},
        rationale="테스트용",
        risk_level="medium",
        max_gross_exposure=1.0,
        rebalance_freq="daily",
        special_instructions=[],
        source="fallback",
    )

    # 더미 수익률
    dates   = pd.date_range("2023-01-01", periods=120, freq="B")
    returns = pd.DataFrame(
        np.random.normal(0.0003, 0.015, (120, args.n_assets)),
        index=dates, columns=tickers,
    )

    regime = MarketRegime(args.regime)
    constructor = create_constructor(max_gross_exposure=sel.max_gross_exposure)
    construction = constructor.construct(
        signals=signals,
        selection_result=sel,
        returns=returns,
        regime=regime,
    )

    if args.json:
        print(constructor.to_json(construction))
    else:
        print(construction.summary())
