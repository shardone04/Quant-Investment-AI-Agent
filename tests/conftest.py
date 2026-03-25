"""
tests/conftest.py

모든 테스트에서 공통으로 사용하는 pytest fixture 모음.
numpy/pandas seed 42로 재현 가능한 더미 데이터를 생성합니다.
"""

from __future__ import annotations

from datetime import datetime
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest


# ─────────────────────────────────────────────────────────────────────────────
# 1. sample_ohlcv_df
#    10개 종목 × 300 영업일 더미 OHLCV DataFrame
#    MultiIndex: (symbol, date)  — engine.load_data() / strategy features 공용
# ─────────────────────────────────────────────────────────────────────────────
@pytest.fixture
def sample_ohlcv_df() -> pd.DataFrame:
    """
    10개 종목 × 300 영업일 OHLCV DataFrame.

    Index
    -----
    MultiIndex(levels=[symbol, date])

    Columns
    -------
    open, high, low, close, volume
    """
    rng = np.random.default_rng(42)

    symbols = [
        "AAPL", "MSFT", "GOOGL", "AMZN", "TSLA",
        "META", "NVDA", "BRK.B", "JPM", "JNJ",
    ]
    dates = pd.date_range("2023-01-02", periods=300, freq="B")

    # 종목별 시작 가격 (현실적인 수준)
    base_prices: dict[str, float] = {
        "AAPL": 150.0, "MSFT": 280.0, "GOOGL": 100.0, "AMZN": 110.0,
        "TSLA": 200.0, "META": 160.0, "NVDA": 250.0, "BRK.B": 320.0,
        "JPM":  140.0, "JNJ":  165.0,
    }

    rows = []
    for sym in symbols:
        price = base_prices[sym]
        for date in dates:
            # 기하 브라운 운동 기반 일별 가격 변화
            daily_ret = float(rng.normal(0.0003, 0.015))
            price *= 1.0 + daily_ret

            open_p  = price * (1.0 + float(rng.uniform(-0.003, 0.003)))
            high_p  = max(open_p, price) * (1.0 + float(rng.uniform(0.001, 0.012)))
            low_p   = min(open_p, price) * (1.0 - float(rng.uniform(0.001, 0.012)))
            volume  = float(rng.integers(1_000_000, 20_000_000))

            rows.append({
                "symbol": sym,
                "date":   date,
                "open":   round(open_p, 4),
                "high":   round(high_p, 4),
                "low":    round(low_p,  4),
                "close":  round(price,  4),
                "volume": volume,
            })

    df = (
        pd.DataFrame(rows)
        .set_index(["symbol", "date"])
        .sort_index()
    )
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2. sample_prices_series
#    단일 종목 300일 종가 Series  (DatetimeIndex)
#    VolatilityTargeter.compute(), KellyCriterion.compute() 등에 활용
# ─────────────────────────────────────────────────────────────────────────────
@pytest.fixture
def sample_prices_series() -> pd.Series:
    """
    단일 종목(AAPL 기준) 300 영업일 종가 Series.

    Index  : DatetimeIndex (영업일 기준)
    Name   : "close"
    """
    rng = np.random.default_rng(42)
    dates = pd.date_range("2023-01-02", periods=300, freq="B")

    daily_rets = rng.normal(0.0003, 0.015, 300)
    prices = 150.0 * np.cumprod(1.0 + daily_rets)

    return pd.Series(prices, index=dates, name="close", dtype=float)


# ─────────────────────────────────────────────────────────────────────────────
# 3. sample_universe
#    전략 / 백테스트에서 공통으로 쓰는 거래 대상 종목 리스트
# ─────────────────────────────────────────────────────────────────────────────
@pytest.fixture
def sample_universe() -> list[str]:
    """5개 대형주 유니버스."""
    return ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]


# ─────────────────────────────────────────────────────────────────────────────
# 4. sample_portfolio_state
#    Portfolio / PositionSizer 테스트용 포트폴리오 상태 dict
# ─────────────────────────────────────────────────────────────────────────────
@pytest.fixture
def sample_portfolio_state() -> dict:
    """
    포트폴리오 현재 상태 더미 dict.

    Keys
    ----
    positions  : ticker → {quantity, avg_cost, market_value}
    cash       : 현금 잔고 ($)
    equity     : 주식 평가액 합계 ($)
    total_value: cash + equity ($)
    peak_value : 누적 최고 자산 ($)
    drawdown   : 현재 낙폭 (음수, 소수점)
    timestamp  : 스냅샷 시각
    """
    return {
        "positions": {
            "AAPL": {
                "quantity":     100,
                "avg_cost":     148.50,
                "market_value": 15_200.0,
            },
            "MSFT": {
                "quantity":      50,
                "avg_cost":     275.00,
                "market_value": 14_100.0,
            },
            "GOOGL": {
                "quantity":      80,
                "avg_cost":      98.30,
                "market_value":  8_160.0,
            },
        },
        "cash":        62_540.0,
        "equity":      37_460.0,
        "total_value": 100_000.0,
        "peak_value":  103_500.0,
        "drawdown":    -0.0338,
        "timestamp":   datetime(2024, 1, 15, 16, 0, 0),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 5. mock_anthropic_client
#    anthropic.Anthropic 클라이언트 MagicMock
#    core/orchestrator, core/prompts 등 AI 호출 테스트에 활용
# ─────────────────────────────────────────────────────────────────────────────
@pytest.fixture
def mock_anthropic_client() -> MagicMock:
    """
    anthropic.Anthropic 를 MagicMock으로 대체.

    사용 예시
    ---------
    def test_something(mock_anthropic_client, monkeypatch):
        monkeypatch.setattr("core.orchestrator.anthropic.Anthropic",
                            lambda **kw: mock_anthropic_client)
        ...
        mock_anthropic_client.messages.create.assert_called_once()
    """
    mock_client = MagicMock(name="AnthropicClient")
    mock_client.__class__.__name__ = "Anthropic"

    # messages.create() 반환값 구조 (SDK ContentBlock 모사)
    mock_content_block = MagicMock()
    mock_content_block.type = "text"
    mock_content_block.text = "Mock AI response for testing."

    mock_message = MagicMock(name="Message")
    mock_message.id            = "msg_mock_0000"
    mock_message.type          = "message"
    mock_message.role          = "assistant"
    mock_message.model         = "claude-sonnet-4-6"
    mock_message.stop_reason   = "end_turn"
    mock_message.stop_sequence = None
    mock_message.content       = [mock_content_block]
    mock_message.usage.input_tokens  = 100
    mock_message.usage.output_tokens =  50

    mock_client.messages.create.return_value = mock_message

    # stream() 컨텍스트 매니저 모사 (streaming API 테스트용)
    mock_stream = MagicMock()
    mock_stream.__enter__ = MagicMock(return_value=mock_stream)
    mock_stream.__exit__  = MagicMock(return_value=False)
    mock_stream.text_stream = iter(["Mock ", "streamed ", "response."])
    mock_client.messages.stream.return_value = mock_stream

    return mock_client
