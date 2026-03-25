"""
tests/test_main.py

main.py — CLI 파서, load_config, NumpyEncoder,
           EngineStrategyAdapter, import_backtesting 테스트.

조건:
- QuantAgent.run_backtest()는 mock 처리
- yfinance.download는 mock 처리
- argparse 테스트에 sys.argv 모킹 사용
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import yaml

# ── main 모듈에서 직접 임포트 ────────────────────────────────────────────────
from main import (
    EngineStrategyAdapter,
    NumpyEncoder,
    build_parser,
    import_backtesting,
    load_config,
)


# ─────────────────────────────────────────────────────────────────────────────
# Shared helpers
# ─────────────────────────────────────────────────────────────────────────────
def _make_logger() -> logging.Logger:
    logger = logging.getLogger("test_main")
    logger.setLevel(logging.DEBUG)
    return logger


def _make_adapter(universe=None) -> EngineStrategyAdapter:
    """더미 wrapped 전략과 함께 EngineStrategyAdapter 생성."""
    wrapped = MagicMock()
    wrapped.__class__.__name__ = "DummyStrategy"
    wrapped.name = "DummyStrategy"
    return EngineStrategyAdapter(
        wrapped=wrapped,
        universe=universe or ["AAPL", "MSFT"],
        logger=_make_logger(),
        initial_capital=1_000_000.0,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 1. CLI 파서 테스트
# ─────────────────────────────────────────────────────────────────────────────
class TestBuildParser:
    # ── --mode ───────────────────────────────────────────────────────────────
    def test_mode_backtest(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["quant-agent", "--mode", "backtest"])
        args = build_parser().parse_args()
        assert args.mode == "backtest"

    def test_mode_live(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["quant-agent", "--mode", "live"])
        args = build_parser().parse_args()
        assert args.mode == "live"

    def test_mode_dashboard(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["quant-agent", "--mode", "dashboard"])
        args = build_parser().parse_args()
        assert args.mode == "dashboard"

    def test_mode_full(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["quant-agent", "--mode", "full"])
        args = build_parser().parse_args()
        assert args.mode == "full"

    def test_mode_default_is_dashboard(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["quant-agent"])
        args = build_parser().parse_args()
        assert args.mode == "dashboard"

    def test_invalid_mode_raises_system_exit(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["quant-agent", "--mode", "invalid_mode"])
        with pytest.raises(SystemExit):
            build_parser().parse_args()

    # ── --start / --end ──────────────────────────────────────────────────────
    def test_start_date_parsing(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", [
            "quant-agent", "--mode", "backtest", "--start", "2022-01-01",
        ])
        args = build_parser().parse_args()
        assert args.start == "2022-01-01"

    def test_end_date_parsing(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", [
            "quant-agent", "--mode", "backtest", "--end", "2024-12-31",
        ])
        args = build_parser().parse_args()
        assert args.end == "2024-12-31"

    def test_start_default_value(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["quant-agent"])
        args = build_parser().parse_args()
        assert args.start == "2020-01-01"

    def test_start_and_end_together(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", [
            "quant-agent", "--mode", "backtest",
            "--start", "2022-06-01", "--end", "2023-06-01",
        ])
        args = build_parser().parse_args()
        assert args.start == "2022-06-01"
        assert args.end == "2023-06-01"

    # ── --output ─────────────────────────────────────────────────────────────
    def test_output_parsing(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", [
            "quant-agent", "--output", "my_results/",
        ])
        args = build_parser().parse_args()
        assert args.output == "my_results/"

    def test_output_default_value(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["quant-agent"])
        args = build_parser().parse_args()
        assert args.output == "results/"

    # ── --config ─────────────────────────────────────────────────────────────
    def test_config_parsing(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", [
            "quant-agent", "--config", "custom_config.yml",
        ])
        args = build_parser().parse_args()
        assert args.config == "custom_config.yml"

    def test_config_default_value(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["quant-agent"])
        args = build_parser().parse_args()
        assert args.config == "config.yml"

    # ── --log-level ───────────────────────────────────────────────────────────
    def test_log_level_debug(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", [
            "quant-agent", "--log-level", "DEBUG",
        ])
        args = build_parser().parse_args()
        assert args.log_level == "DEBUG"

    def test_log_level_default_is_info(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["quant-agent"])
        args = build_parser().parse_args()
        assert args.log_level == "INFO"

    def test_invalid_log_level_raises_system_exit(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", [
            "quant-agent", "--log-level", "VERBOSE",
        ])
        with pytest.raises(SystemExit):
            build_parser().parse_args()

    # ── --version ─────────────────────────────────────────────────────────────
    def test_version_flag_raises_system_exit(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["quant-agent", "--version"])
        with pytest.raises(SystemExit):
            build_parser().parse_args()

    # ── 복합 인자 ─────────────────────────────────────────────────────────────
    def test_full_backtest_args(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", [
            "quant-agent",
            "--mode", "backtest",
            "--start", "2021-01-01",
            "--end", "2023-12-31",
            "--output", "out/",
            "--config", "cfg.yml",
            "--log-level", "WARNING",
        ])
        args = build_parser().parse_args()
        assert args.mode == "backtest"
        assert args.start == "2021-01-01"
        assert args.end == "2023-12-31"
        assert args.output == "out/"
        assert args.config == "cfg.yml"
        assert args.log_level == "WARNING"


# ─────────────────────────────────────────────────────────────────────────────
# 2. load_config()
# ─────────────────────────────────────────────────────────────────────────────
class TestLoadConfig:
    def test_returns_dict_for_valid_file(self, tmp_path):
        cfg_file = tmp_path / "config.yml"
        cfg_file.write_text(
            yaml.dump({"data": {"universe": ["AAPL"]}, "risk": {"var_limit": 0.02}}),
            encoding="utf-8",
        )
        result = load_config(str(cfg_file))
        assert isinstance(result, dict)

    def test_reads_data_key(self, tmp_path):
        cfg_file = tmp_path / "config.yml"
        cfg_file.write_text(yaml.dump({"data": {"foo": "bar"}}), encoding="utf-8")
        result = load_config(str(cfg_file))
        assert "data" in result

    def test_reads_nested_values(self, tmp_path):
        cfg_file = tmp_path / "config.yml"
        cfg_file.write_text(
            yaml.dump({"risk": {"var_limit": 0.02, "mdd_limit": 0.15}}),
            encoding="utf-8",
        )
        result = load_config(str(cfg_file))
        assert result["risk"]["var_limit"] == pytest.approx(0.02)
        assert result["risk"]["mdd_limit"] == pytest.approx(0.15)

    def test_raises_file_not_found_for_missing_file(self):
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/path/config.yml")

    def test_raises_file_not_found_message_contains_path(self):
        missing = "/no/such/file.yml"
        with pytest.raises(FileNotFoundError, match=missing):
            load_config(missing)

    def test_empty_yaml_returns_none_or_dict(self, tmp_path):
        """빈 YAML은 None 반환 가능 (yaml.safe_load 동작)."""
        cfg_file = tmp_path / "config.yml"
        cfg_file.write_text("", encoding="utf-8")
        result = load_config(str(cfg_file))
        # yaml.safe_load("") → None
        assert result is None or isinstance(result, dict)

    def test_list_yaml_returns_list(self, tmp_path):
        """YAML이 리스트인 경우 그대로 반환."""
        cfg_file = tmp_path / "config.yml"
        cfg_file.write_text(yaml.dump(["AAPL", "MSFT"]), encoding="utf-8")
        result = load_config(str(cfg_file))
        assert isinstance(result, list)


# ─────────────────────────────────────────────────────────────────────────────
# 3. NumpyEncoder
# ─────────────────────────────────────────────────────────────────────────────
class TestNumpyEncoder:
    def _encode(self, obj) -> str:
        return json.dumps(obj, cls=NumpyEncoder)

    # ── numpy 정수형 ──────────────────────────────────────────────────────────
    def test_numpy_int64_serializable(self):
        result = self._encode(np.int64(42))
        assert json.loads(result) == 42

    def test_numpy_int32_serializable(self):
        result = self._encode(np.int32(10))
        assert json.loads(result) == 10

    def test_numpy_int64_in_dict(self):
        result = self._encode({"value": np.int64(99)})
        assert json.loads(result)["value"] == 99

    # ── numpy 실수형 ──────────────────────────────────────────────────────────
    def test_numpy_float32_serializable(self):
        result = self._encode(np.float32(3.14))
        assert abs(json.loads(result) - 3.14) < 1e-4

    def test_numpy_float64_serializable(self):
        result = self._encode(np.float64(2.718))
        assert abs(json.loads(result) - 2.718) < 1e-6

    def test_numpy_float_in_list(self):
        data = [np.float32(1.0), np.float64(2.0)]
        result = json.loads(self._encode(data))
        assert len(result) == 2

    # ── numpy ndarray ─────────────────────────────────────────────────────────
    def test_numpy_ndarray_1d_serializable(self):
        arr = np.array([1, 2, 3])
        result = self._encode(arr)
        assert json.loads(result) == [1, 2, 3]

    def test_numpy_ndarray_2d_serializable(self):
        arr = np.array([[1.0, 2.0], [3.0, 4.0]])
        parsed = json.loads(self._encode(arr))
        assert parsed == [[1.0, 2.0], [3.0, 4.0]]

    def test_numpy_ndarray_float_dtype(self):
        arr = np.array([0.1, 0.2, 0.3], dtype=np.float32)
        parsed = json.loads(self._encode(arr))
        assert len(parsed) == 3

    # ── datetime ──────────────────────────────────────────────────────────────
    def test_datetime_to_isoformat(self):
        dt = datetime(2024, 1, 15, 12, 0, 0)
        result = self._encode(dt)
        assert "2024-01-15" in json.loads(result)

    def test_datetime_result_is_string(self):
        dt = datetime(2023, 6, 1)
        parsed = json.loads(self._encode(dt))
        assert isinstance(parsed, str)

    def test_datetime_in_dict(self):
        data = {"ts": datetime(2024, 3, 1, 9, 30)}
        parsed = json.loads(self._encode(data))
        assert "2024-03-01" in parsed["ts"]

    # ── bool ─────────────────────────────────────────────────────────────────
    def test_numpy_bool_true(self):
        result = json.loads(self._encode(np.bool_(True)))
        assert result is True

    def test_numpy_bool_false(self):
        result = json.loads(self._encode(np.bool_(False)))
        assert result is False

    # ── 일반 Python 타입은 그대로 통과 ─────────────────────────────────────────
    def test_plain_int_passes_through(self):
        assert json.loads(self._encode(42)) == 42

    def test_plain_str_passes_through(self):
        assert json.loads(self._encode("hello")) == "hello"

    def test_plain_list_passes_through(self):
        assert json.loads(self._encode([1, 2, 3])) == [1, 2, 3]

    # ── 미지원 타입은 TypeError 발생 ─────────────────────────────────────────
    def test_unsupported_type_raises(self):
        class _Custom:
            pass
        with pytest.raises(TypeError):
            self._encode(_Custom())


# ─────────────────────────────────────────────────────────────────────────────
# 4. EngineStrategyAdapter
# ─────────────────────────────────────────────────────────────────────────────
class TestEngineStrategyAdapter:
    # ── 초기화 ───────────────────────────────────────────────────────────────
    def test_init_sets_universe(self):
        adapter = _make_adapter(["AAPL", "MSFT", "GOOGL"])
        assert adapter.universe == ["AAPL", "MSFT", "GOOGL"]

    def test_init_sets_initial_capital(self):
        wrapped = MagicMock()
        adapter = EngineStrategyAdapter(
            wrapped=wrapped,
            universe=["AAPL"],
            logger=_make_logger(),
            initial_capital=500_000.0,
        )
        assert adapter._initial_capital == pytest.approx(500_000.0)

    def test_init_name_from_wrapped(self):
        wrapped = MagicMock()
        wrapped.name = "TestStrategy"
        adapter = EngineStrategyAdapter(
            wrapped=wrapped,
            universe=[],
            logger=_make_logger(),
        )
        assert adapter.name == "TestStrategy"

    def test_init_name_fallback_to_class_name(self):
        wrapped = MagicMock(spec=[])           # name 속성 없음
        wrapped.__class__.__name__ = "FallbackStrat"
        adapter = EngineStrategyAdapter(
            wrapped=wrapped,
            universe=[],
            logger=_make_logger(),
        )
        assert adapter.name == "FallbackStrat"

    def test_init_history_rows_empty(self):
        adapter = _make_adapter()
        assert adapter._history_rows == []

    def test_init_fit_attempted_false(self):
        adapter = _make_adapter()
        assert adapter._fit_attempted is False

    # ── on_start() / on_end() ─────────────────────────────────────────────────
    def test_on_start_returns_none(self):
        adapter = _make_adapter()
        result = adapter.on_start()
        assert result is None

    def test_on_end_returns_none(self):
        adapter = _make_adapter()
        result = adapter.on_end()
        assert result is None

    def test_on_start_does_not_raise(self):
        adapter = _make_adapter()
        adapter.on_start()  # 예외 없이 통과

    def test_on_end_does_not_raise(self):
        adapter = _make_adapter()
        adapter.on_end()   # 예외 없이 통과

    def test_on_start_on_end_callable_multiple_times(self):
        adapter = _make_adapter()
        for _ in range(3):
            adapter.on_start()
            adapter.on_end()

    # ── on_bar() — 빈 bars ───────────────────────────────────────────────────
    def test_on_bar_empty_bars_returns_empty_list(self):
        adapter = _make_adapter()
        mock_portfolio = MagicMock()
        result = adapter.on_bar({}, mock_portfolio)
        assert result == []

    def test_on_bar_empty_bars_result_is_list(self):
        adapter = _make_adapter()
        mock_portfolio = MagicMock()
        result = adapter.on_bar({}, mock_portfolio)
        assert isinstance(result, list)

    def test_on_bar_empty_bars_does_not_modify_history(self):
        adapter = _make_adapter()
        mock_portfolio = MagicMock()
        adapter.on_bar({}, mock_portfolio)
        assert adapter._history_rows == []

    # ── engine 속성 ───────────────────────────────────────────────────────────
    def test_init_engine_is_none(self):
        adapter = _make_adapter()
        assert adapter.engine is None

    # ── max_gross / per_symbol_cap 기본값 ────────────────────────────────────
    def test_init_max_gross_default(self):
        adapter = _make_adapter()
        assert adapter._max_gross == pytest.approx(0.95)

    def test_init_per_symbol_cap_default(self):
        adapter = _make_adapter()
        assert adapter._per_symbol_cap == pytest.approx(0.12)


# ─────────────────────────────────────────────────────────────────────────────
# 5. import_backtesting()
# ─────────────────────────────────────────────────────────────────────────────
class TestImportBacktesting:
    @pytest.fixture
    def bt(self):
        cfg = {}
        logger = _make_logger()
        return import_backtesting(cfg, logger)

    def test_returns_dict(self, bt):
        assert isinstance(bt, dict)

    def test_has_engine_key(self, bt):
        assert "engine" in bt

    def test_has_performance_key(self, bt):
        assert "performance" in bt

    def test_has_report_key(self, bt):
        assert "report" in bt

    def test_engine_is_not_none(self, bt):
        from backtesting.engine import BacktestEngine
        assert isinstance(bt["engine"], BacktestEngine)

    def test_performance_is_not_none(self, bt):
        from backtesting.performance import PerformanceAnalyser
        assert isinstance(bt["performance"], PerformanceAnalyser)

    def test_report_is_not_none(self, bt):
        from backtesting.report import ReportBuilder
        assert isinstance(bt["report"], ReportBuilder)

    def test_optimizer_key_exists(self, bt):
        assert "optimizer" in bt

    def test_optimizer_value_is_none(self, bt):
        assert bt["optimizer"] is None

    def test_called_with_empty_cfg(self):
        """빈 cfg dict도 정상 처리."""
        result = import_backtesting({}, _make_logger())
        assert "engine" in result
        assert "performance" in result
        assert "report" in result

    def test_import_failure_returns_empty_dict(self):
        """ImportError 발생 시 빈 dict를 반환한다."""
        # import_backtesting 내부의 지연 임포트(from backtesting.engine ...)를
        # sys.modules에서 숨겨 ImportError를 유도한다.
        import sys
        import importlib

        saved = {
            k: sys.modules.pop(k)
            for k in list(sys.modules)
            if k.startswith("backtesting")
        }
        try:
            with patch.dict("sys.modules", {
                "backtesting": None,
                "backtesting.engine": None,
                "backtesting.performance": None,
                "backtesting.report": None,
            }):
                result = import_backtesting({}, _make_logger())
            assert isinstance(result, dict)
            assert result == {}
        finally:
            sys.modules.update(saved)


# ─────────────────────────────────────────────────────────────────────────────
# 6. QuantAgent.run_backtest() — mock 처리
# ─────────────────────────────────────────────────────────────────────────────
class TestQuantAgentRunBacktestMocked:
    """실제 네트워크/데이터 없이 run_backtest가 호출 가능한지만 검증."""

    @pytest.fixture
    def agent(self):
        from main import QuantAgent
        cfg = {}
        logger = _make_logger()
        with patch("main.signal.signal"):          # SIGINT/SIGTERM 등록 방지
            return QuantAgent(cfg=cfg, logger=logger)

    def test_run_backtest_is_callable(self, agent):
        assert callable(agent.run_backtest)

    def test_run_backtest_mocked(self, agent):
        with patch.object(agent, "run_backtest", return_value=None) as mock_rb:
            agent.run_backtest("2022-01-01", "2023-01-01", "results/")
            mock_rb.assert_called_once_with("2022-01-01", "2023-01-01", "results/")

    def test_run_backtest_with_yfinance_mock(self, agent, tmp_path):
        """yfinance.download를 mock 처리해 실제 다운로드 없이 run_backtest 호출."""
        empty_df = pd.DataFrame()

        with patch("main.import_backtesting") as mock_bt, \
             patch("main.import_strategies") as mock_strat, \
             patch("main.import_data_pipeline") as mock_dp, \
             patch("main.import_feature_engineering") as mock_fe, \
             patch("main.import_data_quality") as mock_dq, \
             patch("main.import_risk") as mock_risk, \
             patch("main.import_core") as mock_core, \
             patch("yfinance.download", return_value=empty_df):

            mock_bt.return_value = {}
            mock_strat.return_value = {}
            mock_dp.return_value = {}
            mock_fe.return_value = {}
            mock_dq.return_value = {}
            mock_risk.return_value = {}
            mock_core.return_value = {}

            # engine이 없으면 조기 return
            agent.run_backtest(
                start_date="2022-01-01",
                end_date="2022-12-31",
                output_dir=str(tmp_path),
            )

    def test_yfinance_download_is_mocked(self, agent, tmp_path):
        """yfinance.download가 실제로 호출되지 않음을 확인."""
        with patch("yfinance.download") as mock_dl, \
             patch("main.import_backtesting", return_value={}), \
             patch("main.import_strategies", return_value={}), \
             patch("main.import_data_pipeline", return_value={}), \
             patch("main.import_feature_engineering", return_value={}), \
             patch("main.import_data_quality", return_value={}), \
             patch("main.import_risk", return_value={}), \
             patch("main.import_core", return_value={}):

            agent.run_backtest(
                start_date="2022-01-01",
                end_date="2022-12-31",
                output_dir=str(tmp_path),
            )
            # engine이 없으므로 yf.download까지 도달하지 않음
            mock_dl.assert_not_called()
