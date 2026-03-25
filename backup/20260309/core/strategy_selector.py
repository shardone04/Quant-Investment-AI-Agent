from __future__ import annotations
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

try:
    import anthropic
    _ANTHROPIC_AVAILABLE = True
except ImportError:
    anthropic = None  # type: ignore
    _ANTHROPIC_AVAILABLE = False
import numpy as np
import pandas as pd

from core.market_regime import MarketRegime, RegimeState, NumpyEncoder

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────

MODEL             = "claude-sonnet-4-6"
MAX_TOKENS        = 2048
MAX_RETRIES       = 3
RETRY_DELAY       = 2.0          # seconds

AVAILABLE_STRATEGIES = [
    "momentum",
    "mean_reversion",
    "factor",
    "ml_ensemble",
    "ensemble",
]

# 체제별 사전 기대 가중치 (Claude 응답 실패 시 fallback)
REGIME_DEFAULT_WEIGHTS: dict[str, dict[str, float]] = {
    MarketRegime.BULL.value: {
        "momentum": 0.40, "factor": 0.25, "ml_ensemble": 0.20,
        "ensemble": 0.10, "mean_reversion": 0.05,
    },
    MarketRegime.BEAR.value: {
        "mean_reversion": 0.30, "factor": 0.25, "ml_ensemble": 0.20,
        "ensemble": 0.15, "momentum": 0.10,
    },
    MarketRegime.SIDEWAYS.value: {
        "mean_reversion": 0.35, "factor": 0.25, "ensemble": 0.20,
        "ml_ensemble": 0.15, "momentum": 0.05,
    },
    MarketRegime.CRISIS.value: {
        "mean_reversion": 0.10, "factor": 0.20, "ml_ensemble": 0.15,
        "ensemble": 0.15, "momentum": 0.00,
        # crisis: 현금/방어 비중을 risk manager 가 별도 처리
    },
    MarketRegime.RECOVERY.value: {
        "momentum": 0.30, "ml_ensemble": 0.25, "factor": 0.20,
        "ensemble": 0.15, "mean_reversion": 0.10,
    },
}


# ─────────────────────────────────────────────
# DataClasses
# ─────────────────────────────────────────────

@dataclass
class StrategyPerformance:
    """각 전략의 최근 성과 지표"""
    name: str
    sharpe_ratio:   float = 0.0
    total_return:   float = 0.0        # 최근 N일 누적 수익률
    max_drawdown:   float = 0.0
    win_rate:       float = 0.0
    avg_daily_pnl:  float = 0.0
    volatility:     float = 0.0
    calmar_ratio:   float = 0.0
    period_days:    int   = 30

    def to_dict(self) -> dict:
        return {
            "name":           self.name,
            "sharpe_ratio":   round(self.sharpe_ratio, 3),
            "total_return":   f"{self.total_return:.2%}",
            "max_drawdown":   f"{self.max_drawdown:.2%}",
            "win_rate":       f"{self.win_rate:.1%}",
            "avg_daily_pnl":  f"{self.avg_daily_pnl:.4%}",
            "volatility":     f"{self.volatility:.2%}",
            "calmar_ratio":   round(self.calmar_ratio, 3),
            "period_days":    self.period_days,
        }

    @classmethod
    def from_returns(
        cls,
        name: str,
        returns: pd.Series,
        period_days: int = 30,
    ) -> "StrategyPerformance":
        r = returns.dropna()
        if len(r) == 0:
            return cls(name=name, period_days=period_days)

        total      = float((1 + r).prod() - 1)
        vol        = float(r.std() * np.sqrt(252)) if len(r) > 1 else 0.0
        ann_ret    = float(r.mean() * 252)
        sharpe     = ann_ret / vol if vol > 1e-8 else 0.0
        cum        = (1 + r).cumprod()
        roll_max   = cum.cummax()
        dd         = ((cum - roll_max) / roll_max).min()
        mdd        = float(dd)
        calmar     = ann_ret / abs(mdd) if abs(mdd) > 1e-8 else 0.0
        win_rate   = float((r > 0).mean())
        avg_daily  = float(r.mean())

        return cls(
            name=name,
            sharpe_ratio=sharpe,
            total_return=total,
            max_drawdown=mdd,
            win_rate=win_rate,
            avg_daily_pnl=avg_daily,
            volatility=vol,
            calmar_ratio=calmar,
            period_days=period_days,
        )


@dataclass
class SelectionResult:
    """Claude 전략 선택 결과"""
    weights:           dict[str, float]       # 전략명 → 가중치
    rationale:         str                    # Claude 선택 근거
    risk_level:        str                    # low / medium / high / extreme
    max_gross_exposure: float                 # 최대 총 익스포저 배율
    rebalance_freq:    str                    # daily / weekly / monthly
    special_instructions: list[str]           # 추가 지시사항
    source:            str                    # "claude" or "fallback"
    selected_at:       datetime = field(default_factory=datetime.utcnow)
    raw_response:      str = ""

    def to_dict(self) -> dict:
        return {
            "weights":              {k: round(v, 4) for k, v in self.weights.items()},
            "rationale":            self.rationale,
            "risk_level":           self.risk_level,
            "max_gross_exposure":   round(self.max_gross_exposure, 2),
            "rebalance_freq":       self.rebalance_freq,
            "special_instructions": self.special_instructions,
            "source":               self.source,
            "selected_at":          self.selected_at.isoformat(),
        }


# ─────────────────────────────────────────────
# Prompt Builder
# ─────────────────────────────────────────────

def _build_selection_prompt(
    regime_state: RegimeState,
    performances: list[StrategyPerformance],
    portfolio_value: float,
    additional_context: str = "",
) -> str:
    perf_json = json.dumps(
        [p.to_dict() for p in performances],
        cls=NumpyEncoder, ensure_ascii=False, indent=2,
    )
    regime_dict = json.dumps(
        regime_state.to_dict(),
        cls=NumpyEncoder, ensure_ascii=False, indent=2,
    )

    return f"""당신은 세계 최고 수준의 퀀트 헤지펀드 포트폴리오 매니저(PM)입니다.
운용 철학: 리스크 조정 수익률 극대화, 꼬리 위험 통제, 체제 적응형 전략 배분.

## 현재 시장 체제
```json
{regime_dict}
```

## 전략별 최근 성과 (최근 {performances[0].period_days if performances else 30}일)
```json
{perf_json}
```

## 포트폴리오 현황
- 운용 자산(AUM): ${portfolio_value:,.0f}
{f"- 추가 컨텍스트: {additional_context}" if additional_context else ""}

## 선택 가능한 전략 목록
{json.dumps(AVAILABLE_STRATEGIES, ensure_ascii=False)}

## 당신의 임무
위 정보를 바탕으로 **현 시장 체제에 최적화된 전략 가중치**를 결정하십시오.

판단 기준:
1. 체제 적합성: 현 체제에서 역사적으로 어떤 전략이 우월한가?
2. 최근 모멘텀: 성과가 좋은 전략에 더 높은 가중치
3. 리스크 관리: 체제 전환 확률이 높으면 방어적 배분
4. 분산: 특정 전략에 60% 이상 쏠리는 것은 위험

## 반드시 아래 JSON 형식으로만 응답하십시오 (다른 텍스트 없이)
```json
{{
  "weights": {{
    "momentum": 0.00,
    "mean_reversion": 0.00,
    "factor": 0.00,
    "ml_ensemble": 0.00,
    "ensemble": 0.00
  }},
  "rationale": "한국어로 200자 이내 선택 근거",
  "risk_level": "low|medium|high|extreme 중 하나",
  "max_gross_exposure": 1.0,
  "rebalance_freq": "daily|weekly|monthly 중 하나",
  "special_instructions": ["추가 지시사항 리스트 (없으면 빈 배열)"]
}}
```

제약조건:
- weights 합계 = 1.0 (소수점 4자리)
- max_gross_exposure 범위: 0.5 ~ 2.0
- crisis 체제에서는 max_gross_exposure ≤ 0.8"""


# ─────────────────────────────────────────────
# Response Parser & Validator
# ─────────────────────────────────────────────

def _extract_json(text: str) -> str:
    """응답 텍스트에서 JSON 블록 추출"""
    # ```json ... ``` 블록 우선
    import re
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m:
        return m.group(1)
    # 첫 번째 { } 블록
    start = text.find("{")
    end   = text.rfind("}")
    if start != -1 and end != -1:
        return text[start:end+1]
    return text


def _parse_and_validate(raw: str) -> SelectionResult:
    """Claude 응답 파싱 및 유효성 검증"""
    cleaned = _extract_json(raw)
    data    = json.loads(cleaned)

    # weights 검증
    weights_raw = data.get("weights", {})
    if not weights_raw:
        raise ValueError("weights 필드 없음")

    # 알 수 없는 전략 제거
    weights = {k: float(v) for k, v in weights_raw.items()
               if k in AVAILABLE_STRATEGIES}

    # 음수 → 0
    weights = {k: max(v, 0.0) for k, v in weights.items()}

    # 합계 정규화
    total = sum(weights.values())
    if total < 1e-8:
        raise ValueError("weights 합계가 0에 가까움")
    weights = {k: v / total for k, v in weights.items()}

    # 없는 전략은 0으로 채우기
    for s in AVAILABLE_STRATEGIES:
        weights.setdefault(s, 0.0)

    # 기타 필드
    risk_level   = str(data.get("risk_level", "medium")).lower()
    if risk_level not in ("low", "medium", "high", "extreme"):
        risk_level = "medium"

    max_exp = float(data.get("max_gross_exposure", 1.0))
    max_exp = float(np.clip(max_exp, 0.5, 2.0))

    rebal = str(data.get("rebalance_freq", "daily")).lower()
    if rebal not in ("daily", "weekly", "monthly"):
        rebal = "daily"

    instructions = data.get("special_instructions", [])
    if not isinstance(instructions, list):
        instructions = [str(instructions)]

    return SelectionResult(
        weights=weights,
        rationale=str(data.get("rationale", "")),
        risk_level=risk_level,
        max_gross_exposure=max_exp,
        rebalance_freq=rebal,
        special_instructions=instructions,
        source="claude",
        raw_response=raw,
    )


def _fallback_result(regime: MarketRegime) -> SelectionResult:
    """Claude 실패 시 사전 기대 가중치로 fallback"""
    weights_raw = REGIME_DEFAULT_WEIGHTS.get(regime.value, REGIME_DEFAULT_WEIGHTS["sideways"])
    weights = dict(weights_raw)
    # 합계 정규화 (crisis 등 합이 1이 아닐 경우 대비)
    total = sum(weights.values())
    if total > 1e-8:
        weights = {k: v / total for k, v in weights.items()}
    # crisis 조정
    max_exp = 0.6 if regime == MarketRegime.CRISIS else 1.0
    return SelectionResult(
        weights=weights,
        rationale=f"[Fallback] Claude API 불가 — 체제({regime.value}) 기반 기본 가중치 적용",
        risk_level="extreme" if regime == MarketRegime.CRISIS else "medium",
        max_gross_exposure=max_exp,
        rebalance_freq="daily",
        special_instructions=["⚠️ fallback 가중치 사용 중 — Claude API 상태 확인 필요"],
        source="fallback",
    )


# ─────────────────────────────────────────────
# Strategy Selector
# ─────────────────────────────────────────────

class StrategySelector:
    """
    Claude API를 사용하여 현재 시장 체제와 전략 성과를 기반으로
    최적 전략 가중치를 결정하는 선택기.

    Parameters
    ----------
    api_key         : Anthropic API 키 (None이면 환경변수 ANTHROPIC_API_KEY 사용)
    model           : Claude 모델명
    performance_window : 성과 평가 기간 (영업일)
    weight_smoothing   : EMA 스무딩 계수 (0=스무딩 없음, 1=완전 이전 가중치 유지)
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = MODEL,
        performance_window: int = 30,
        weight_smoothing: float = 0.3,
    ):
        self.model              = model
        self.performance_window = performance_window
        self.weight_smoothing   = weight_smoothing
        if not _ANTHROPIC_AVAILABLE:
            self._client = None
        elif api_key:
            self._client = anthropic.Anthropic(api_key=api_key)
        else:
            self._client = anthropic.Anthropic()
        self._prev_weights: Optional[dict[str, float]] = None
        self._selection_history: list[SelectionResult] = []

    # ── 전략 성과 계산 ────────────────────────────
    def compute_performances(
        self,
        strategy_returns: dict[str, pd.Series],
    ) -> list[StrategyPerformance]:
        """
        Parameters
        ----------
        strategy_returns : 전략명 → 일별 수익률 시리즈

        Returns
        -------
        StrategyPerformance 리스트
        """
        perfs = []
        for name in AVAILABLE_STRATEGIES:
            ret = strategy_returns.get(name, pd.Series(dtype=float))
            # 최근 N일만 사용
            if len(ret) > self.performance_window:
                ret = ret.iloc[-self.performance_window:]
            perf = StrategyPerformance.from_returns(
                name=name, returns=ret, period_days=self.performance_window,
            )
            perfs.append(perf)
        return perfs

    # ── Claude API 호출 ───────────────────────────
    def _call_claude(self, prompt: str) -> str:
        if not _ANTHROPIC_AVAILABLE or self._client is None:
            raise RuntimeError("anthropic 패키지 미설치 또는 클라이언트 초기화 실패")
        system = (
            "당신은 퀀트 헤지펀드의 수석 포트폴리오 매니저입니다. "
            "시장 체제와 전략 성과를 분석하여 최적 전략 배분을 결정합니다. "
            "반드시 지정된 JSON 형식으로만 응답하십시오."
        )
        rate_err = getattr(anthropic, 'RateLimitError', Exception)
        api_err  = getattr(anthropic, 'APIError', Exception)
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = self._client.messages.create(
                    model=self.model,
                    max_tokens=MAX_TOKENS,
                    system=system,
                    messages=[{"role": "user", "content": prompt}],
                )
                return response.content[0].text
            except rate_err:
                wait = RETRY_DELAY * attempt
                logger.warning("Rate limit — %ds 후 재시도 (%d/%d)", wait, attempt, MAX_RETRIES)
                time.sleep(wait)
            except api_err as e:
                logger.error("Claude API 오류: %s (시도 %d/%d)", e, attempt, MAX_RETRIES)
                if attempt < MAX_RETRIES:
                    time.sleep(RETRY_DELAY)
        raise RuntimeError("Claude API 호출 실패")

    # ── 가중치 스무딩 ────────────────────────────
    def _smooth_weights(self, new_weights: dict[str, float]) -> dict[str, float]:
        if self._prev_weights is None or self.weight_smoothing <= 0.0:
            return new_weights
        α = self.weight_smoothing
        smoothed = {
            s: α * self._prev_weights.get(s, 0.0) + (1 - α) * new_weights.get(s, 0.0)
            for s in AVAILABLE_STRATEGIES
        }
        total = sum(smoothed.values())
        return {k: v / total for k, v in smoothed.items()}

    # ── 메인 선택 API ─────────────────────────────
    def select(
        self,
        regime_state: RegimeState,
        strategy_returns: dict[str, pd.Series],
        portfolio_value: float = 1_000_000.0,
        additional_context: str = "",
        force_fallback: bool = False,
    ) -> SelectionResult:
        """
        Claude 기반 전략 선택 실행.

        Parameters
        ----------
        regime_state       : MarketRegimeDetector.detect() 결과
        strategy_returns   : 전략명 → 일별 수익률 시리즈 dict
        portfolio_value    : 현재 포트폴리오 가치 (USD)
        additional_context : 추가 컨텍스트 (뉴스 요약, 이벤트 등)
        force_fallback     : True면 Claude 호출 없이 fallback

        Returns
        -------
        SelectionResult
        """
        performances = self.compute_performances(strategy_returns)

        if force_fallback:
            result = _fallback_result(regime_state.regime)
        else:
            prompt = _build_selection_prompt(
                regime_state=regime_state,
                performances=performances,
                portfolio_value=portfolio_value,
                additional_context=additional_context,
            )
            try:
                raw    = self._call_claude(prompt)
                result = _parse_and_validate(raw)
                logger.info(
                    "전략 선택 완료 (Claude): risk=%s, rebal=%s",
                    result.risk_level, result.rebalance_freq,
                )
            except Exception as e:
                logger.error("전략 선택 실패 → fallback: %s", e)
                result = _fallback_result(regime_state.regime)

        # Crisis 체제 강제 조정
        if regime_state.regime == MarketRegime.CRISIS:
            result.max_gross_exposure = min(result.max_gross_exposure, 0.8)
            if "momentum" in result.weights:
                excess = result.weights["momentum"] * 0.5
                result.weights["momentum"]     -= excess
                result.weights["mean_reversion"] = result.weights.get("mean_reversion", 0) + excess
            # 재정규화
            total = sum(result.weights.values())
            if total > 0:
                result.weights = {k: v / total for k, v in result.weights.items()}

        # EMA 스무딩
        result.weights = self._smooth_weights(result.weights)
        self._prev_weights = dict(result.weights)

        self._selection_history.append(result)
        return result

    # ── 성과 피드백 반영 ─────────────────────────
    def apply_performance_feedback(
        self,
        strategy_returns: dict[str, pd.Series],
        decay: float = 0.05,
    ) -> dict[str, float]:
        """
        최근 성과가 나쁜 전략의 가중치를 자동으로 감소.

        Parameters
        ----------
        strategy_returns : 전략별 최근 수익률
        decay            : 음수 샤프 전략에 적용할 감소율 (0~1)

        Returns
        -------
        조정된 가중치 dict
        """
        if self._prev_weights is None:
            return {}

        perfs = self.compute_performances(strategy_returns)
        perf_map = {p.name: p for p in perfs}

        adjusted = dict(self._prev_weights)
        for name, w in adjusted.items():
            p = perf_map.get(name)
            if p and p.sharpe_ratio < 0:
                penalty = decay * abs(p.sharpe_ratio)
                adjusted[name] = max(w * (1 - penalty), 0.0)

        total = sum(adjusted.values())
        if total > 1e-8:
            adjusted = {k: v / total for k, v in adjusted.items()}
        self._prev_weights = adjusted
        logger.info("성과 피드백 반영: %s", {k: f"{v:.2%}" for k, v in adjusted.items()})
        return adjusted

    # ── 선택 히스토리 ────────────────────────────
    def history(self, n: int = 5) -> list[dict]:
        return [r.to_dict() for r in self._selection_history[-n:]]

    def latest(self) -> Optional[SelectionResult]:
        return self._selection_history[-1] if self._selection_history else None

    def summary(self, result: SelectionResult) -> str:
        lines = [
            f"## 전략 선택 결과 [{result.source.upper()}]",
            f"- 리스크 레벨   : {result.risk_level}",
            f"- 최대 익스포저 : {result.max_gross_exposure:.1f}x",
            f"- 리밸런싱 주기 : {result.rebalance_freq}",
            "",
            "### 전략 가중치",
        ]
        for name, w in sorted(result.weights.items(), key=lambda x: -x[1]):
            bar = "█" * int(w * 40)
            lines.append(f"  {name:15s}: {w:5.1%}  {bar}")
        lines += [
            "",
            f"### 선택 근거",
            f"  {result.rationale}",
        ]
        if result.special_instructions:
            lines += ["", "### 특별 지시사항"]
            for inst in result.special_instructions:
                lines.append(f"  ⚠️  {inst}")
        return "\n".join(lines)

    def to_json(self, result: SelectionResult) -> str:
        return json.dumps(result.to_dict(), cls=NumpyEncoder, ensure_ascii=False, indent=2)


# ─────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────

def create_selector(
    api_key: Optional[str] = None,
    performance_window: int = 30,
    weight_smoothing: float = 0.3,
) -> StrategySelector:
    return StrategySelector(
        api_key=api_key,
        performance_window=performance_window,
        weight_smoothing=weight_smoothing,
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

    parser = argparse.ArgumentParser(description="Strategy Selector (Claude)")
    parser.add_argument("--regime",  default="bull",
                        choices=[r.value for r in MarketRegime],
                        help="테스트용 체제")
    parser.add_argument("--fallback", action="store_true",
                        help="Claude 호출 없이 fallback 테스트")
    parser.add_argument("--json",    action="store_true", help="JSON 출력")
    args = parser.parse_args()

    from core.market_regime import MarketRegime as MR

    # 더미 RegimeState 생성
    regime = MR(args.regime)
    state  = RegimeState(
        regime=regime,
        confidence=0.82,
        probabilities={r.value: (0.82 if r == regime else 0.045)
                       for r in MR},
        indicators={
            "annualized_return":   0.12 if regime == MR.BULL else -0.15,
            "realized_volatility": 0.14,
            "vix_normalized":      0.25,
            "yield_curve":         0.01,
            "momentum_1m":         0.02,
            "momentum_3m":         0.06,
            "momentum_12m":        0.15,
        },
        transition_probability=0.08,
    )

    # 더미 수익률
    np.random.seed(42)
    strategy_returns = {
        s: pd.Series(np.random.normal(0.0003, 0.01, 30))
        for s in AVAILABLE_STRATEGIES
    }
    # momentum 성과 더 좋게 (Bull 체제 테스트)
    strategy_returns["momentum"] = pd.Series(np.random.normal(0.0008, 0.008, 30))

    selector = create_selector()
    result   = selector.select(
        regime_state=state,
        strategy_returns=strategy_returns,
        portfolio_value=5_000_000,
        force_fallback=args.fallback,
    )

    if args.json:
        print(selector.to_json(result))
    else:
        print(selector.summary(result))
