"""
tests/test_backtesting.py

BacktestEngine, PerformanceAnalyser, StrategyOptimizer, ReportBuilder 테스트.
AlwaysBuyStrategy는 이 파일 내에 직접 정의하며, 실제 시장 데이터를 다운로드하지 않습니다.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backtesting.engine import (
    BacktestEngine,
    Order,
    OrderSide,
    OrderType,
    SlippageModel,
    StrategyBase,
)
from backtesting.optimizer import StrategyOptimizer
from backtesting.performance import PerformanceAnalyser
from backtesting.report import ReportBuilder


# ─────────────────────────────────────────────────────────────────────────────
# AlwaysBuyStrategy  (테스트 파일 내 정의)
#   - 각 종목에 대해 첫 바에 한 번만 시장가 매수 주문을 낸다.
# ─────────────────────────────────────────────────────────────────────────────
class AlwaysBuyStrategy(StrategyBase):
    """테스트용 전략: 각 종목을 처음 등장했을 때 target_value 어치 매수."""

    def __init__(self, target_value: float = 50_000.0) -> None:
        super().__init__(name="AlwaysBuy")
        self.target_value = target_value
        self._bought: set = set()

    def on_bar(self, bars, portfolio):
        orders = []
        for sym, bar in bars.items():
            if sym not in self._bought and bar.close > 0:
                qty = int(self.target_value / bar.close)
                if qty > 0:
                    orders.append(
                        Order(
                            symbol=sym,
                            side=OrderSide.BUY,
                            order_type=OrderType.MARKET,
                            quantity=float(qty),
                        )
                    )
                    self._bought.add(sym)
        return orders


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def _make_flat_ohlcv(
    symbols: tuple = ("AAPL", "MSFT"),
    n_days: int = 100,
) -> pd.DataFrame:
    """flat 형식 DataFrame (timestamp, symbol, open, high, low, close, volume)."""
    rng = np.random.default_rng(42)
    base_prices: dict = {"AAPL": 150.0, "MSFT": 280.0, "GOOGL": 100.0}
    dates = pd.date_range("2022-01-03", periods=n_days, freq="B")
    rows = []
    for sym in symbols:
        price = base_prices.get(sym, 100.0)
        for d in dates:
            ret = float(rng.normal(0.0003, 0.015))
            price = max(price * (1 + ret), 1.0)
            rows.append(
                {
                    "timestamp": d,
                    "symbol": sym,
                    "open": price * (1 + float(rng.uniform(-0.003, 0.003))),
                    "high": price * (1 + float(rng.uniform(0.001, 0.012))),
                    "low": price * (1 - float(rng.uniform(0.001, 0.012))),
                    "close": price,
                    "volume": float(rng.integers(1_000_000, 10_000_000)),
                }
            )
    return pd.DataFrame(rows)


def _make_equity_curve(n: int = 300, seed: int = 42) -> pd.Series:
    """300 영업일 랜덤워크 equity curve."""
    rng = np.random.default_rng(seed)
    daily_rets = rng.normal(0.0005, 0.015, n)
    prices = 100_000.0 * np.cumprod(1 + daily_rets)
    dates = pd.date_range("2022-01-03", periods=n, freq="B")
    return pd.Series(prices, index=dates, name="equity")


def _run_engine(symbols=("AAPL", "MSFT"), n_days=100, initial_capital=500_000) -> dict:
    df = _make_flat_ohlcv(symbols, n_days)
    engine = BacktestEngine(initial_capital=initial_capital)
    engine.load_data(df)
    return engine.run(AlwaysBuyStrategy(target_value=50_000.0))


# ─────────────────────────────────────────────────────────────────────────────
# 1. BacktestEngine
# ─────────────────────────────────────────────────────────────────────────────
class TestBacktestEngine:
    # ── result keys ──────────────────────────────────────────────────────────
    def test_result_has_equity_curve_key(self):
        result = _run_engine()
        assert "equity_curve" in result

    def test_result_has_trades_key(self):
        result = _run_engine()
        assert "trades" in result

    def test_result_has_final_value_key(self):
        result = _run_engine()
        assert "final_value" in result

    def test_result_has_num_trades_key(self):
        result = _run_engine()
        assert "num_trades" in result

    def test_result_has_total_return_pct_key(self):
        result = _run_engine()
        assert "total_return_pct" in result

    def test_result_has_initial_capital_key(self):
        result = _run_engine()
        assert "initial_capital" in result

    def test_result_has_strategy_key(self):
        result = _run_engine()
        assert "strategy" in result

    # ── equity_curve ─────────────────────────────────────────────────────────
    def test_equity_curve_is_series(self):
        result = _run_engine()
        assert isinstance(result["equity_curve"], pd.Series)

    def test_equity_curve_is_non_empty(self):
        result = _run_engine()
        assert len(result["equity_curve"]) > 0

    def test_equity_curve_has_datetime_index(self):
        result = _run_engine()
        assert isinstance(result["equity_curve"].index, pd.DatetimeIndex)

    # ── final_value ───────────────────────────────────────────────────────────
    def test_final_value_is_positive(self):
        result = _run_engine()
        assert result["final_value"] > 0

    def test_final_value_is_float(self):
        result = _run_engine()
        assert isinstance(result["final_value"], (int, float))

    # ── trades ────────────────────────────────────────────────────────────────
    def test_trades_is_dataframe(self):
        result = _run_engine()
        assert isinstance(result["trades"], pd.DataFrame)

    # ── initial_capital ───────────────────────────────────────────────────────
    def test_initial_capital_matches(self):
        result = _run_engine(initial_capital=500_000)
        assert result["initial_capital"] == 500_000

    def test_custom_initial_capital(self):
        result = _run_engine(initial_capital=1_000_000)
        assert result["initial_capital"] == 1_000_000

    # ── strategy name ─────────────────────────────────────────────────────────
    def test_strategy_name_in_result(self):
        result = _run_engine()
        assert result["strategy"] == "AlwaysBuy"

    # ── data formats ─────────────────────────────────────────────────────────
    def test_load_data_flat_format(self):
        """flat df (timestamp, symbol columns) 정상 처리."""
        df = _make_flat_ohlcv()
        engine = BacktestEngine(initial_capital=500_000)
        engine.load_data(df)
        result = engine.run(AlwaysBuyStrategy())
        assert "equity_curve" in result

    def test_load_data_multiindex_format(self):
        """MultiIndex (timestamp, symbol) 형식도 정상 처리."""
        df = _make_flat_ohlcv()
        mi_df = df.set_index(["timestamp", "symbol"]).sort_index()
        engine = BacktestEngine(initial_capital=500_000)
        engine.load_data(mi_df)
        result = engine.run(AlwaysBuyStrategy())
        assert "equity_curve" in result

    # ── slippage models ───────────────────────────────────────────────────────
    def test_slippage_sqrt_impact(self):
        df = _make_flat_ohlcv()
        engine = BacktestEngine(
            initial_capital=500_000,
            slippage_model=SlippageModel.SQRT_IMPACT,
        )
        engine.load_data(df)
        result = engine.run(AlwaysBuyStrategy())
        assert result["final_value"] > 0

    def test_slippage_fixed_spread(self):
        df = _make_flat_ohlcv()
        engine = BacktestEngine(
            initial_capital=500_000,
            slippage_model=SlippageModel.FIXED_SPREAD,
        )
        engine.load_data(df)
        result = engine.run(AlwaysBuyStrategy())
        assert result["final_value"] > 0

    def test_slippage_linear_impact(self):
        df = _make_flat_ohlcv()
        engine = BacktestEngine(
            initial_capital=500_000,
            slippage_model=SlippageModel.LINEAR_IMPACT,
        )
        engine.load_data(df)
        result = engine.run(AlwaysBuyStrategy())
        assert result["final_value"] > 0

    # ── edge cases ────────────────────────────────────────────────────────────
    def test_single_symbol(self):
        result = _run_engine(symbols=("AAPL",))
        assert result["final_value"] > 0

    def test_three_symbols(self):
        result = _run_engine(symbols=("AAPL", "MSFT", "GOOGL"))
        assert result["final_value"] > 0

    def test_short_date_range(self):
        result = _run_engine(n_days=20)
        assert "equity_curve" in result
        assert result["final_value"] > 0


# ─────────────────────────────────────────────────────────────────────────────
# 2. PerformanceAnalyser
# ─────────────────────────────────────────────────────────────────────────────
class TestPerformanceAnalyser:
    def _analyse(self, n: int = 300, **kwargs):
        equity = _make_equity_curve(n)
        analyser = PerformanceAnalyser(freq="1D", risk_free_rate=0.0)
        return analyser.analyse(equity, **kwargs)

    # ── sharpe_ratio ─────────────────────────────────────────────────────────
    def test_returns_sharpe_ratio_is_float(self):
        report = self._analyse()
        assert isinstance(report.returns.sharpe_ratio, float)

    def test_returns_sharpe_ratio_is_finite(self):
        report = self._analyse()
        import math
        assert math.isfinite(report.returns.sharpe_ratio)

    # ── max_drawdown ──────────────────────────────────────────────────────────
    def test_drawdown_max_drawdown_le_zero(self):
        report = self._analyse()
        assert report.drawdown.max_drawdown <= 0.0

    def test_drawdown_max_drawdown_is_float(self):
        report = self._analyse()
        assert isinstance(report.drawdown.max_drawdown, float)

    # ── other ReturnMetrics ───────────────────────────────────────────────────
    def test_returns_total_return_is_float(self):
        report = self._analyse()
        assert isinstance(report.returns.total_return, float)

    def test_returns_annualized_return_is_float(self):
        report = self._analyse()
        assert isinstance(report.returns.annualized_return, float)

    def test_returns_annualized_volatility_non_negative(self):
        report = self._analyse()
        assert report.returns.annualized_volatility >= 0.0

    def test_returns_sortino_ratio_is_float(self):
        report = self._analyse()
        assert isinstance(report.returns.sortino_ratio, float)

    def test_returns_calmar_ratio_is_float(self):
        report = self._analyse()
        assert isinstance(report.returns.calmar_ratio, float)

    def test_returns_omega_ratio_is_float(self):
        report = self._analyse()
        assert isinstance(report.returns.omega_ratio, float)

    # ── TradeMetrics ─────────────────────────────────────────────────────────
    def test_report_has_trades_metrics(self):
        report = self._analyse()
        assert report.trades is not None

    def test_num_bars_matches_input_length(self):
        report = self._analyse(n=200)
        assert report.num_bars == 200

    # ── optional params ───────────────────────────────────────────────────────
    def test_analyse_with_strategy_name(self):
        equity = _make_equity_curve()
        analyser = PerformanceAnalyser()
        report = analyser.analyse(equity, strategy_name="TestStrat")
        assert report is not None

    def test_analyse_with_initial_capital(self):
        equity = _make_equity_curve()
        analyser = PerformanceAnalyser()
        report = analyser.analyse(equity, initial_capital=100_000)
        assert report is not None

    def test_analyse_with_risk_free_rate(self):
        equity = _make_equity_curve()
        analyser = PerformanceAnalyser(risk_free_rate=0.04)
        report = analyser.analyse(equity)
        assert isinstance(report.returns.sharpe_ratio, float)

    # ── boundary conditions ───────────────────────────────────────────────────
    def test_max_drawdown_flat_equity_is_zero(self):
        """완전히 평탄한 equity는 낙폭 = 0."""
        dates = pd.date_range("2022-01-03", periods=100, freq="B")
        equity = pd.Series(np.ones(100) * 100_000.0, index=dates)
        analyser = PerformanceAnalyser()
        report = analyser.analyse(equity)
        assert report.drawdown.max_drawdown >= -1e-9

    def test_max_drawdown_declining_equity_is_negative(self):
        """단조감소 equity는 최대 낙폭 < 0."""
        dates = pd.date_range("2022-01-03", periods=100, freq="B")
        prices = np.linspace(100_000, 50_000, 100)
        equity = pd.Series(prices, index=dates)
        analyser = PerformanceAnalyser()
        report = analyser.analyse(equity)
        assert report.drawdown.max_drawdown < 0.0

    def test_analyse_returns_object_with_drawdown_attr(self):
        report = self._analyse()
        assert hasattr(report, "drawdown")
        assert hasattr(report, "returns")
        assert hasattr(report, "trades")


# ─────────────────────────────────────────────────────────────────────────────
# 3. StrategyOptimizer
# ─────────────────────────────────────────────────────────────────────────────
class TestStrategyOptimizer:
    def _make_optimizer(self, **kwargs) -> StrategyOptimizer:
        return StrategyOptimizer(
            engine_cls=BacktestEngine,
            strategy_cls=AlwaysBuyStrategy,
            **kwargs,
        )

    # ── constructor ───────────────────────────────────────────────────────────
    def test_init_engine_cls(self):
        opt = self._make_optimizer()
        assert opt.engine_cls is BacktestEngine

    def test_init_strategy_cls(self):
        opt = self._make_optimizer()
        assert opt.strategy_cls is AlwaysBuyStrategy

    def test_init_default_engine_kwargs_is_empty(self):
        opt = self._make_optimizer()
        assert opt.engine_kwargs == {}

    def test_init_custom_engine_kwargs(self):
        kw = {"initial_capital": 200_000}
        opt = self._make_optimizer(engine_kwargs=kw)
        assert opt.engine_kwargs == kw

    def test_init_scoring_sharpe(self):
        opt = self._make_optimizer(scoring="sharpe")
        assert opt.scoring_name == "sharpe"

    def test_init_scoring_calmar(self):
        opt = self._make_optimizer(scoring="calmar")
        assert opt.scoring_name == "calmar"

    def test_init_scoring_total_return(self):
        opt = self._make_optimizer(scoring="total_return")
        assert opt.scoring_name == "total_return"

    def test_init_max_workers(self):
        opt = self._make_optimizer(max_workers=2)
        assert opt.max_workers == 2

    def test_init_rng_is_not_none(self):
        opt = self._make_optimizer(random_seed=0)
        assert opt.rng is not None

    # ── static helpers ────────────────────────────────────────────────────────
    def test_expand_grid_count(self):
        grid = {"a": [1, 2], "b": [10, 20]}
        combos = StrategyOptimizer._expand_grid(grid)
        assert len(combos) == 4

    def test_expand_grid_keys(self):
        grid = {"x": [1, 2, 3], "y": [10]}
        combos = StrategyOptimizer._expand_grid(grid)
        assert all("x" in c and "y" in c for c in combos)

    def test_normalize_data_flat_produces_multiindex(self):
        df = _make_flat_ohlcv()
        normalized = StrategyOptimizer._normalize_data(df)
        assert isinstance(normalized.index, pd.MultiIndex)

    def test_normalize_data_multiindex_passthrough(self):
        df = _make_flat_ohlcv()
        mi_df = df.set_index(["timestamp", "symbol"])
        normalized = StrategyOptimizer._normalize_data(mi_df)
        assert isinstance(normalized.index, pd.MultiIndex)

    # ── monte_carlo (no backtest run needed) ──────────────────────────────────
    def test_monte_carlo_returns_result(self):
        equity = _make_equity_curve(n=200)
        opt = self._make_optimizer()
        mc = opt.monte_carlo(equity, n_simulations=50)
        assert mc is not None

    def test_monte_carlo_n_simulations(self):
        equity = _make_equity_curve(n=200)
        opt = self._make_optimizer()
        mc = opt.monte_carlo(equity, n_simulations=50)
        assert mc.n_simulations == 50

    def test_monte_carlo_p_value_in_unit_interval(self):
        equity = _make_equity_curve(n=200)
        opt = self._make_optimizer()
        mc = opt.monte_carlo(equity, n_simulations=50)
        assert 0.0 <= mc.p_value <= 1.0

    def test_monte_carlo_original_sharpe_is_float(self):
        equity = _make_equity_curve(n=200)
        opt = self._make_optimizer()
        mc = opt.monte_carlo(equity, n_simulations=30)
        assert isinstance(mc.original_sharpe, float)

    def test_monte_carlo_ci_keys(self):
        equity = _make_equity_curve(n=200)
        opt = self._make_optimizer()
        mc = opt.monte_carlo(equity, n_simulations=30)
        for key in ("sharpe", "max_drawdown", "total_return"):
            assert key in mc.confidence_intervals

    def test_monte_carlo_is_robust_is_bool(self):
        equity = _make_equity_curve(n=200)
        opt = self._make_optimizer()
        mc = opt.monte_carlo(equity, n_simulations=30)
        assert isinstance(mc.is_robust, bool)

    def test_monte_carlo_sharpe_percentile_in_unit_interval(self):
        equity = _make_equity_curve(n=200)
        opt = self._make_optimizer()
        mc = opt.monte_carlo(equity, n_simulations=30)
        assert 0.0 <= mc.sharpe_percentile <= 1.0


# ─────────────────────────────────────────────────────────────────────────────
# 4. ReportBuilder
# ─────────────────────────────────────────────────────────────────────────────
class TestReportBuilder:
    @pytest.fixture
    def engine_result(self):
        return _run_engine()

    # ── html() writes file ────────────────────────────────────────────────────
    def test_html_creates_file(self, tmp_path, engine_result):
        output_path = str(tmp_path / "report.html")
        builder = ReportBuilder()
        builder.add_engine_result(engine_result)
        builder.html(output_path=output_path)
        assert Path(output_path).exists()

    def test_html_file_is_non_empty(self, tmp_path, engine_result):
        output_path = str(tmp_path / "report.html")
        ReportBuilder().add_engine_result(engine_result).html(output_path=output_path)
        content = Path(output_path).read_text(encoding="utf-8")
        assert len(content) > 100

    def test_html_file_contains_doctype(self, tmp_path, engine_result):
        output_path = str(tmp_path / "report.html")
        ReportBuilder().add_engine_result(engine_result).html(output_path=output_path)
        content = Path(output_path).read_text(encoding="utf-8")
        assert "<!DOCTYPE html>" in content

    def test_html_file_contains_strategy_name(self, tmp_path, engine_result):
        output_path = str(tmp_path / "report.html")
        ReportBuilder().add_engine_result(engine_result).html(output_path=output_path)
        content = Path(output_path).read_text(encoding="utf-8")
        assert "AlwaysBuy" in content

    def test_html_creates_parent_dirs(self, tmp_path, engine_result):
        output_path = str(tmp_path / "sub" / "dir" / "report.html")
        ReportBuilder().add_engine_result(engine_result).html(output_path=output_path)
        assert Path(output_path).exists()

    # ── html() without file ───────────────────────────────────────────────────
    def test_html_returns_string(self, engine_result):
        html = ReportBuilder().add_engine_result(engine_result).html()
        assert isinstance(html, str)
        assert len(html) > 0

    def test_html_contains_html_tag(self, engine_result):
        html = ReportBuilder().add_engine_result(engine_result).html()
        assert "<html" in html.lower()

    # ── text() ───────────────────────────────────────────────────────────────
    def test_text_returns_string(self, engine_result):
        text = ReportBuilder().add_engine_result(engine_result).text()
        assert isinstance(text, str)

    def test_text_is_non_empty(self, engine_result):
        text = ReportBuilder().add_engine_result(engine_result).text()
        assert len(text) > 0

    # ── json() ───────────────────────────────────────────────────────────────
    def test_json_returns_valid_json(self, engine_result):
        json_str = ReportBuilder().add_engine_result(engine_result).json()
        parsed = json.loads(json_str)
        assert isinstance(parsed, dict)

    def test_json_contains_strategy_name(self, engine_result):
        json_str = ReportBuilder().add_engine_result(engine_result).json()
        parsed = json.loads(json_str)
        assert "strategy_name" in parsed

    # ── internal state ────────────────────────────────────────────────────────
    def test_add_engine_result_sets_strategy_name(self, engine_result):
        builder = ReportBuilder()
        builder.add_engine_result(engine_result)
        assert builder._data.strategy_name is not None

    def test_add_engine_result_sets_performance_report(self, engine_result):
        builder = ReportBuilder()
        builder.add_engine_result(engine_result)
        assert builder._data.performance_report is not None

    # ── chaining ──────────────────────────────────────────────────────────────
    def test_builder_supports_chaining(self, engine_result):
        builder = ReportBuilder().add_engine_result(engine_result)
        assert builder is not None

    # ── custom freq / rfr ─────────────────────────────────────────────────────
    def test_builder_with_risk_free_rate(self, engine_result):
        html = (
            ReportBuilder(freq="1D", risk_free_rate=0.04)
            .add_engine_result(engine_result)
            .html()
        )
        assert isinstance(html, str)
