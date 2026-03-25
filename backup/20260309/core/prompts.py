from __future__ import annotations
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))

import json
from datetime import datetime
from typing import Optional

from core.market_regime import NumpyEncoder


# ─────────────────────────────────────────────
# Shared helpers
# ─────────────────────────────────────────────

def _j(obj) -> str:
    """NumpyEncoder JSON 직렬화 헬퍼"""
    return json.dumps(obj, cls=NumpyEncoder, ensure_ascii=False, indent=2)


def _now() -> str:
    return datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")


# ─────────────────────────────────────────────
# 1. 시장 분석 프롬프트
# ─────────────────────────────────────────────

def market_analysis_prompt(
    regime_state_dict: dict,
    macro_snapshot: dict,
    recent_news: list[str],
    portfolio_summary: dict,
) -> str:
    """
    장 시작 전 / 주기적 시장 분석.
    Claude → JSON 반환:
      { outlook, key_risks, opportunities, confidence, recommended_action }
    """
    news_block = "\n".join(f"  - {n}" for n in recent_news[:10]) or "  (없음)"

    return f"""당신은 세계 최고 수준의 퀀트 헤지펀드 수석 포트폴리오 매니저(PM)입니다.
현재 시각: {_now()}

## 현재 시장 체제
```json
{_j(regime_state_dict)}
```

## 거시경제 스냅샷
```json
{_j(macro_snapshot)}
```

## 최근 주요 뉴스
{news_block}

## 현재 포트폴리오 상태
```json
{_j(portfolio_summary)}
```

## 임무
위 정보를 종합하여 **오늘의 시장 분석 보고서**를 작성하십시오.

## 반드시 아래 JSON 형식으로만 응답하십시오 (다른 텍스트 없이)
```json
{{
  "outlook": "bullish|bearish|neutral|cautious 중 하나",
  "market_summary": "현재 시장 상황 요약 (한국어, 150자 이내)",
  "key_risks": [
    "주요 리스크 1",
    "주요 리스크 2",
    "주요 리스크 3"
  ],
  "opportunities": [
    "기회 요인 1",
    "기회 요인 2"
  ],
  "sector_views": {{
    "technology": "overweight|neutral|underweight",
    "financials":  "overweight|neutral|underweight",
    "energy":      "overweight|neutral|underweight",
    "healthcare":  "overweight|neutral|underweight",
    "consumer":    "overweight|neutral|underweight"
  }},
  "confidence": 0.75,
  "recommended_action": "hold|reduce_risk|increase_risk|rebalance 중 하나",
  "action_rationale": "행동 근거 (한국어, 100자 이내)"
}}
```

제약: confidence 범위 0.0~1.0"""


# ─────────────────────────────────────────────
# 2. 전략 선택 프롬프트
# ─────────────────────────────────────────────

def strategy_selection_prompt(
    regime_state_dict: dict,
    strategy_performances: list[dict],
    portfolio_value: float,
    available_strategies: list[str],
    additional_context: str = "",
) -> str:
    """
    체제 + 성과 → 최적 전략 가중치 결정.
    Claude → JSON 반환:
      { weights, rationale, risk_level, max_gross_exposure, rebalance_freq, special_instructions }
    """
    perf_block = _j(strategy_performances)
    regime_block = _j(regime_state_dict)
    ctx_line = f"\n- 추가 컨텍스트: {additional_context}" if additional_context else ""

    return f"""당신은 세계 최고 수준의 퀀트 헤지펀드 포트폴리오 매니저(PM)입니다.
운용 철학: 리스크 조정 수익률 극대화, 꼬리 위험 통제, 체제 적응형 전략 배분.
현재 시각: {_now()}

## 현재 시장 체제
```json
{regime_block}
```

## 전략별 최근 성과
```json
{perf_block}
```

## 포트폴리오 현황
- 운용 자산(AUM): ${portfolio_value:,.0f}{ctx_line}

## 선택 가능 전략
{_j(available_strategies)}

## 판단 기준
1. 체제 적합성: 현 체제에서 역사적으로 어떤 전략이 우월한가?
2. 최근 성과 모멘텀: Sharpe/Calmar 우수 전략에 더 높은 가중치
3. 리스크 관리: 체제 전환 확률(transition_probability)이 높으면 방어적 배분
4. 분산: 단일 전략 60% 초과 금지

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
  "rationale": "선택 근거 (한국어, 200자 이내)",
  "risk_level": "low|medium|high|extreme 중 하나",
  "max_gross_exposure": 1.0,
  "rebalance_freq": "daily|weekly|monthly 중 하나",
  "special_instructions": ["추가 지시사항 (없으면 빈 배열)"]
}}
```

제약:
- weights 합계 = 1.0 (소수점 4자리)
- max_gross_exposure 범위: 0.5 ~ 2.0
- crisis 체제: max_gross_exposure ≤ 0.8, momentum 가중치 최소화"""


# ─────────────────────────────────────────────
# 3. 리스크 판단 프롬프트
# ─────────────────────────────────────────────

def risk_assessment_prompt(
    portfolio_risk_metrics: dict,
    regime_state_dict: dict,
    position_details: list[dict],
    risk_limits: dict,
) -> str:
    """
    실시간 리스크 모니터링 및 경보.
    Claude → JSON 반환:
      { risk_level, breaches, actions, stop_loss_triggers, commentary }
    """
    pos_block  = _j(position_details[:20])   # 상위 20 포지션만
    risk_block = _j(portfolio_risk_metrics)
    lim_block  = _j(risk_limits)

    return f"""당신은 퀀트 헤지펀드의 최고 리스크 관리자(CRO)입니다.
포트폴리오를 꼼꼼히 점검하고 즉각 조치가 필요한 사항을 보고하십시오.
현재 시각: {_now()}

## 포트폴리오 리스크 지표
```json
{risk_block}
```

## 현재 시장 체제
```json
{_j(regime_state_dict)}
```

## 주요 포지션 (상위 20)
```json
{pos_block}
```

## 리스크 한도
```json
{lim_block}
```

## 반드시 아래 JSON 형식으로만 응답하십시오 (다른 텍스트 없이)
```json
{{
  "overall_risk_level": "green|yellow|orange|red 중 하나",
  "breaches": [
    {{
      "metric": "위반된 지표명",
      "current_value": 0.0,
      "limit_value": 0.0,
      "severity": "warning|critical 중 하나"
    }}
  ],
  "immediate_actions": [
    "즉시 취해야 할 조치 1",
    "즉시 취해야 할 조치 2"
  ],
  "stop_loss_triggers": [
    {{
      "ticker": "종목명",
      "reason": "손절 사유",
      "suggested_action": "close|reduce_50pct|hedge 중 하나"
    }}
  ],
  "hedging_suggestions": [
    "헤지 제안 1"
  ],
  "commentary": "전반적 리스크 상황 코멘트 (한국어, 150자 이내)"
}}
```

breaches, immediate_actions, stop_loss_triggers, hedging_suggestions는 없으면 빈 배열."""


# ─────────────────────────────────────────────
# 4. 성과 리뷰 프롬프트
# ─────────────────────────────────────────────

def performance_review_prompt(
    period: str,
    portfolio_performance: dict,
    strategy_contributions: dict,
    benchmark_performance: dict,
    regime_history: list[dict],
    attribution: dict,
) -> str:
    """
    장 마감 후 / 주간 성과 리뷰.
    Claude → JSON 반환:
      { summary, attribution_analysis, strategy_adjustments, lessons, next_period_outlook }
    """
    return f"""당신은 퀀트 헤지펀드의 수석 포트폴리오 매니저(PM)입니다.
해당 기간의 성과를 분석하고 다음 기간 전략을 수립하십시오.
현재 시각: {_now()} | 리뷰 기간: {period}

## 포트폴리오 성과
```json
{_j(portfolio_performance)}
```

## 전략별 기여도
```json
{_j(strategy_contributions)}
```

## 벤치마크 성과
```json
{_j(benchmark_performance)}
```

## 체제 변화 이력
```json
{_j(regime_history)}
```

## 수익 귀속 분석
```json
{_j(attribution)}
```

## 반드시 아래 JSON 형식으로만 응답하십시오 (다른 텍스트 없이)
```json
{{
  "period_summary": "기간 성과 요약 (한국어, 200자 이내)",
  "vs_benchmark": "outperform|underperform|inline 중 하나",
  "alpha_sources": [
    "알파 원천 1",
    "알파 원천 2"
  ],
  "detractors": [
    "성과 저해 요인 1",
    "성과 저해 요인 2"
  ],
  "strategy_adjustments": [
    {{
      "strategy": "전략명",
      "current_weight": 0.0,
      "suggested_weight": 0.0,
      "reason": "조정 사유 (한국어)"
    }}
  ],
  "lessons_learned": [
    "배운 점 1",
    "배운 점 2"
  ],
  "next_period_outlook": "다음 기간 전망 (한국어, 150자 이내)",
  "regime_alignment_score": 0.0
}}
```

제약:
- strategy_adjustments의 suggested_weight 합계 = 1.0
- regime_alignment_score 범위: 0.0(최악) ~ 1.0(최고)"""


# ─────────────────────────────────────────────
# 5. 이상 감지 프롬프트
# ─────────────────────────────────────────────

def anomaly_detection_prompt(
    anomalies: list[dict],
    market_context: dict,
    portfolio_context: dict,
) -> str:
    """
    장 중 이상 징후 감지 및 대응.
    Claude → JSON 반환:
      { severity, anomaly_type, recommended_response, urgency }
    """
    return f"""당신은 퀀트 헤지펀드의 시장 감시 전문가입니다.
아래 이상 징후를 분석하고 즉각적인 대응 방안을 제시하십시오.
현재 시각: {_now()}

## 감지된 이상 징후
```json
{_j(anomalies)}
```

## 시장 컨텍스트
```json
{_j(market_context)}
```

## 포트폴리오 컨텍스트
```json
{_j(portfolio_context)}
```

## 반드시 아래 JSON 형식으로만 응답하십시오 (다른 텍스트 없이)
```json
{{
  "severity": "low|medium|high|critical 중 하나",
  "anomaly_classification": "flash_crash|liquidity_crisis|correlation_breakdown|regime_shift|fat_tail|other 중 하나",
  "is_systemic": true,
  "recommended_response": "monitor|reduce_exposure|halt_trading|emergency_hedge 중 하나",
  "specific_actions": [
    "구체적 조치 1",
    "구체적 조치 2"
  ],
  "estimated_impact_pct": 0.0,
  "urgency_minutes": 15,
  "commentary": "이상 감지 코멘트 (한국어, 150자 이내)"
}}
```

urgency_minutes: 대응이 필요한 시간(분), 즉시=0, 장중=60, 장마감전=240"""


# ─────────────────────────────────────────────
# Response validator (공통)
# ─────────────────────────────────────────────

import re as _re

def extract_and_validate_json(raw: str, required_keys: list[str]) -> dict:
    """
    Claude 응답에서 JSON 추출 및 필수 키 검증.

    Parameters
    ----------
    raw           : Claude 원문 응답
    required_keys : 반드시 존재해야 하는 키 목록

    Returns
    -------
    파싱된 dict

    Raises
    ------
    ValueError : JSON 파싱 실패 또는 필수 키 누락
    """
    # ```json ... ``` 블록 우선
    m = _re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, _re.DOTALL)
    if m:
        text = m.group(1)
    else:
        start = raw.find("{")
        end   = raw.rfind("}")
        if start == -1 or end == -1:
            raise ValueError(f"JSON 블록을 찾을 수 없음: {raw[:200]}")
        text = raw[start:end+1]

    data = json.loads(text)

    missing = [k for k in required_keys if k not in data]
    if missing:
        raise ValueError(f"필수 키 누락: {missing}")

    return data


# ─────────────────────────────────────────────
# Prompt registry
# ─────────────────────────────────────────────

PROMPT_REGISTRY: dict[str, dict] = {
    "market_analysis": {
        "fn":            market_analysis_prompt,
        "required_keys": ["outlook", "market_summary", "key_risks",
                          "confidence", "recommended_action"],
        "description":   "시장 체제 + 매크로 → 오늘 시장 분석",
    },
    "strategy_selection": {
        "fn":            strategy_selection_prompt,
        "required_keys": ["weights", "rationale", "risk_level",
                          "max_gross_exposure", "rebalance_freq"],
        "description":   "체제 + 성과 → 최적 전략 가중치",
    },
    "risk_assessment": {
        "fn":            risk_assessment_prompt,
        "required_keys": ["overall_risk_level", "breaches",
                          "immediate_actions", "commentary"],
        "description":   "포트폴리오 리스크 → 경보 및 조치",
    },
    "performance_review": {
        "fn":            performance_review_prompt,
        "required_keys": ["period_summary", "vs_benchmark",
                          "strategy_adjustments", "next_period_outlook"],
        "description":   "기간 성과 → 리뷰 및 전략 조정 제안",
    },
    "anomaly_detection": {
        "fn":            anomaly_detection_prompt,
        "required_keys": ["severity", "recommended_response",
                          "specific_actions", "urgency_minutes"],
        "description":   "이상 징후 → 즉각 대응 방안",
    },
}


def list_prompts() -> None:
    print("=== 사용 가능한 프롬프트 템플릿 ===")
    for name, meta in PROMPT_REGISTRY.items():
        print(f"  [{name}]")
        print(f"    설명     : {meta['description']}")
        print(f"    필수 키  : {meta['required_keys']}")
        print()


if __name__ == "__main__":
    list_prompts()

    # 샘플 출력
    sample_regime = {
        "regime": "bull", "confidence": 0.82,
        "probabilities": {"bull": 0.82, "bear": 0.05, "sideways": 0.08,
                          "crisis": 0.01, "recovery": 0.04},
        "indicators": {"annualized_return": 0.12, "realized_volatility": 0.14,
                       "vix_normalized": 0.25, "yield_curve": 0.01,
                       "momentum_1m": 0.02, "momentum_3m": 0.06},
        "transition_probability": 0.08,
    }
    prompt = market_analysis_prompt(
        regime_state_dict=sample_regime,
        macro_snapshot={"fed_rate": 5.25, "cpi_yoy": 3.1, "unemployment": 3.9},
        recent_news=["Fed, 기준금리 동결 결정", "S&P500 사상 최고치 경신"],
        portfolio_summary={"nav": 5_000_000, "gross_exposure": 0.95, "n_positions": 45},
    )
    print("=== market_analysis_prompt 샘플 (첫 30줄) ===")
    for line in prompt.split("\n")[:30]:
        print(line)
