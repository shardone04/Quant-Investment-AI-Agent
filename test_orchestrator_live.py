#!/usr/bin/env python3
"""
Live test for QuantOrchestrator.
더미 시장 데이터로 run_pipeline() 실행 → Claude API 실제 호출 확인.
실행: python3 test_orchestrator_live.py
"""
import sys
import os
import pathlib
import json
import logging

# ── .env 로드 ─────────────────────────────────────────────────────────────────
_env_path = pathlib.Path(__file__).parent / ".env"
if _env_path.exists():
    for _line in _env_path.read_text(encoding="utf-8").splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip())

# ── 프로젝트 루트 경로 추가 ───────────────────────────────────────────────────
sys.path.insert(0, str(pathlib.Path(__file__).parent))

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)

from core.orchestrator import OrchestratorConfig, create_orchestrator
from core.portfolio_constructor import Signal
from core.strategy_selector import AVAILABLE_STRATEGIES
from core.market_regime import MarketRegime

# ── 더미 시장 데이터 ──────────────────────────────────────────────────────────
N_ASSETS = 15
N_DAYS   = 500

np.random.seed(42)
_dates      = pd.date_range("2022-01-01", periods=N_DAYS, freq="B")
_rets       = np.random.normal(0.0003, 0.012, N_DAYS)
prices      = pd.Series(100 * np.cumprod(1 + _rets), index=_dates)
vix         = pd.Series(20 + 10 * np.abs(_rets) / 0.012, index=_dates)

TICKERS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL",
    "META", "TSLA", "JPM",  "V",    "AVGO",
    "SPY",  "QQQ",  "IWM",  "GLD",  "TLT",
]
ret_df = pd.DataFrame(
    np.random.normal(0.0003, 0.015, (N_DAYS, N_ASSETS)),
    index=_dates,
    columns=TICKERS,
)


def make_signals(regime: MarketRegime) -> list[Signal]:
    np.random.seed(7)
    sigs = []
    for strategy in AVAILABLE_STRATEGIES:
        for ticker in TICKERS:
            sigs.append(Signal(
                ticker=ticker,
                value=float(np.random.uniform(-0.5, 0.8)),
                strategy=strategy,
                confidence=float(np.random.uniform(0.5, 0.95)),
            ))
    return sigs


# ── API 키 확인 ───────────────────────────────────────────────────────────────
api_key = os.environ.get("ANTHROPIC_API_KEY")
print("\n" + "═" * 64)
print("  QuantOrchestrator Live Test")
print("═" * 64)
print(f"  ANTHROPIC_API_KEY : {'설정됨 ✓' if api_key else '없음 ✗ → .env 확인 필요'}")
if not api_key:
    sys.exit(1)

# ── Orchestrator 생성 ─────────────────────────────────────────────────────────
cfg = OrchestratorConfig(
    portfolio_value=5_000_000,
    use_claude=True,
    max_claude_calls_day=10,
)

orch = create_orchestrator(
    api_key=api_key,
    config=cfg,
    data_fn=lambda: (prices, vix),
    signal_fn=make_signals,
    returns_fn=lambda: ret_df,
)

print(f"  Claude 모델       : {orch._claude.MODEL}")
print(f"  자산 수           : {N_ASSETS}개 | 시계열: {N_DAYS}일")
print("\n  파이프라인 실행 중 (Claude API 2회 호출 예정)...\n")

# ── 파이프라인 실행 ───────────────────────────────────────────────────────────
result = orch.run_pipeline(
    prices=prices,
    vix=vix,
    returns=ret_df,
    macro_snapshot={
        "fed_rate":   5.25,
        "cpi_yoy":    3.1,
        "gdp_growth": 2.4,
        "unemployment": 3.9,
    },
    recent_news=[
        "Fed signals potential rate cuts in 2025 amid cooling inflation",
        "S&P 500 reaches all-time high on AI and tech sector optimism",
        "Treasury yields decline as recession fears ease",
    ],
    run_analysis=True,
    run_risk=True,
)

# ── 결과 출력 ─────────────────────────────────────────────────────────────────
print("\n" + "═" * 64)
print("  RESULTS")
print("═" * 64)

# 1. market_regime
print("\n▶ market_regime")
if result.regime_state:
    rs = result.regime_state
    print(f"  regime     : {rs.regime.value}")
    print(f"  confidence : {rs.confidence:.1%}")
    if rs.indicators:
        ind_str = {k: round(float(v), 3) for k, v in rs.indicators.items()}
        print(f"  indicators : {json.dumps(ind_str, ensure_ascii=False)}")
else:
    print("  ✗ 체제 감지 실패")

# 2. approved_orders (portfolio weights)
print("\n▶ approved_orders  (포트폴리오 포지션)")
if result.construction and result.construction.weights:
    c = result.construction
    print(f"  롱: {c.n_long}개 | 숏: {c.n_short}개 | "
          f"gross exposure: {c.gross_exposure:.3f}x | "
          f"예상 턴오버: {c.expected_turnover:.1%}")
    print()
    top = sorted(
        c.weights.items(),
        key=lambda x: abs(x[1].target_weight),
        reverse=True,
    )[:12]
    print(f"  {'TICKER':<10} {'WEIGHT':>8}  SIDE")
    print(f"  {'-'*10} {'-'*8}  {'-'*5}")
    for ticker, pos in top:
        side = "LONG " if pos.target_weight > 0 else "SHORT"
        print(f"  {ticker:<10} {pos.target_weight:>+7.2%}  {side}")
else:
    print("  ✗ 포트폴리오 구성 없음")

# 3. Claude 시장 분석
print("\n▶ Claude 시장 분석  (market_analysis)")
if result.market_analysis:
    for k, v in result.market_analysis.items():
        v_str = json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else str(v)
        print(f"  {k:<25}: {v_str}")
else:
    print("  ✗ 응답 없음 — API 오류 또는 파싱 실패")

# 4. Claude 리스크 평가
print("\n▶ Claude 리스크 평가  (risk_assessment)")
if result.risk_assessment:
    for k, v in result.risk_assessment.items():
        v_str = json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else str(v)
        print(f"  {k:<25}: {v_str}")
else:
    print("  ✗ 응답 없음 — API 오류 또는 파싱 실패")

# 5. 요약
print("\n" + "═" * 64)
claude_ok = result.market_analysis is not None or result.risk_assessment is not None
print(f"  소요 시간    : {result.elapsed_sec:.2f}s")
print(f"  Claude 호출  : {result.claude_calls}회  →  {'응답 수신 ✓' if claude_ok else '응답 없음 ✗'}")
if result.errors:
    print(f"  오류         : {result.errors}")
print("═" * 64 + "\n")
