"""
tests/test_data_pipeline.py

데이터 파이프라인 전체 구성요소 단위 테스트.

실제 API 호출·네트워크·DB 경로 없이 unittest.mock으로 외부 의존성을 대체합니다.
  - YFinanceCollector : yfinance.download 모킹
  - FREDCollector     : fredapi.Fred 인스턴스 직접 주입
  - DataProcessor     : 실제 더미 DataFrame 사용 (API 호출 없음)
  - DuckDBStorage     : pytest tmp_path 임시 DB 사용 (테스트 후 자동 삭제)
  - DataPipeline      : DuckDBStorage / DataVersionManager / DataProcessor 패치
"""

from __future__ import annotations

import sys
import types
from datetime import datetime, date
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

# ── 프로젝트 루트를 sys.path에 추가 ───────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data_pipeline.collectors.yfinance_collector import YFinanceCollector
from data_pipeline.collectors.fred_collector import FREDCollector
from data_pipeline.processors.data_processor import DataProcessor
from data_pipeline.storage.duckdb_storage import DuckDBStorage


# ══════════════════════════════════════════════════════════════════════════════
# 공통 헬퍼 / 설정 팩토리
# ══════════════════════════════════════════════════════════════════════════════

def _yf_cfg() -> types.SimpleNamespace:
    """YFinanceCollector 테스트용 최소 config (실제 CONFIG 불필요)."""
    return types.SimpleNamespace(
        request_delay=0,
        default_tickers=["AAPL", "MSFT"],
        default_period="1y",
        default_interval="1d",
    )


def _fred_cfg() -> types.SimpleNamespace:
    """FREDCollector 테스트용 최소 config."""
    return types.SimpleNamespace(
        observation_start="2022-01-01",
        frequency="d",
        series_ids={"DFF": "Fed Funds Rate", "DGS10": "10Y Treasury"},
    )


def _proc_cfg() -> types.SimpleNamespace:
    """DataProcessor 테스트용 최소 config."""
    return types.SimpleNamespace(
        max_missing_pct=0.30,
        outlier_std_threshold=5.0,
    )


def _make_ohlcv(n: int = 30, seed: int = 42) -> pd.DataFrame:
    """
    단일 종목 OHLCV DataFrame (DatetimeIndex).
    OHLC 논리적 일관성(high >= close >= low) 보장.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-02", periods=n, freq="B")
    close = 150.0 * np.cumprod(1.0 + rng.normal(0.0003, 0.008, n))
    df = pd.DataFrame(
        {
            "open":   close * (1.0 + rng.uniform(-0.004, 0.004, n)),
            "high":   close * (1.0 + rng.uniform(0.002, 0.012, n)),
            "low":    close * (1.0 - rng.uniform(0.002, 0.012, n)),
            "close":  close,
            "volume": rng.integers(1_000_000, 5_000_000, n).astype(float),
        },
        index=dates,
    )
    df.index.name = "date"
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 1. DataPipeline 초기화 테스트
# ══════════════════════════════════════════════════════════════════════════════

class TestDataPipelineInit:
    """DataPipeline.__init__ 동작 검증 (컴포넌트 3종 패치)."""

    def test_lazy_collectors_start_as_none(self):
        """
        목적: DataPipeline 초기화 직후 수집기 속성(_yf, _fred, _news, _alt)이
              None임을 검증한다. 첫 접근 전까지 네트워크 연결이 열리면 안 됨.
        """
        with (
            patch("data_pipeline.pipeline.DuckDBStorage"),
            patch("data_pipeline.pipeline.DataVersionManager"),
            patch("data_pipeline.pipeline.DataProcessor"),
        ):
            from data_pipeline.pipeline import DataPipeline
            pipeline = DataPipeline()

        assert pipeline._yf   is None, "_yf는 접근 전 None이어야 함"
        assert pipeline._fred is None, "_fred는 접근 전 None이어야 함"
        assert pipeline._news is None, "_news는 접근 전 None이어야 함"
        assert pipeline._alt  is None, "_alt는 접근 전 None이어야 함"

    def test_core_components_instantiated_once(self):
        """
        목적: __init__ 호출 시 DuckDBStorage / DataVersionManager / DataProcessor가
              각각 정확히 1회 인스턴스화되고 파이프라인 속성에 올바르게 바인딩됨을 검증.
        """
        with (
            patch("data_pipeline.pipeline.DuckDBStorage")    as mock_db,
            patch("data_pipeline.pipeline.DataVersionManager") as mock_vm,
            patch("data_pipeline.pipeline.DataProcessor")    as mock_proc,
        ):
            from data_pipeline.pipeline import DataPipeline
            pipeline = DataPipeline()

        mock_db.assert_called_once()
        mock_vm.assert_called_once()
        mock_proc.assert_called_once()
        assert pipeline.db        is mock_db.return_value,   "db가 DuckDBStorage 인스턴스여야 함"
        assert pipeline.processor is mock_proc.return_value, "processor가 DataProcessor 인스턴스여야 함"


# ══════════════════════════════════════════════════════════════════════════════
# 2. YFinanceCollector 테스트
# ══════════════════════════════════════════════════════════════════════════════

class TestYFinanceCollector:
    """YFinanceCollector.collect_price_history 검증 (yfinance.download 모킹)."""

    @pytest.fixture
    def collector(self):
        return YFinanceCollector(config=_yf_cfg())

    @pytest.fixture
    def mock_raw_download(self):
        """
        yf.download() 반환값 모사.
        컬럼 구조: MultiIndex (가격종류, 티커) — level-0=가격종류, level-1=티커.
        collect_price_history 내부에서 raw.xs(ticker, axis=1, level=1)로 접근.
        """
        rng = np.random.default_rng(42)
        tickers = ["AAPL", "MSFT"]
        dates = pd.date_range("2023-01-02", periods=20, freq="B")
        price_cols = ["Open", "High", "Low", "Close", "Volume"]

        data_dict: dict = {}
        for tkr in tickers:
            close = 150.0 * np.cumprod(1.0 + rng.normal(0.0003, 0.008, 20))
            data_dict[(tkr, "Open")]   = close * (1.0 + rng.uniform(-0.004, 0.004, 20))
            data_dict[(tkr, "High")]   = close * (1.0 + rng.uniform(0.002, 0.012, 20))
            data_dict[(tkr, "Low")]    = close * (1.0 - rng.uniform(0.002, 0.012, 20))
            data_dict[(tkr, "Close")]  = close
            data_dict[(tkr, "Volume")] = rng.integers(1_000_000, 5_000_000, 20).astype(float)

        columns = pd.MultiIndex.from_tuples(
            [(col, tkr) for tkr in tickers for col in price_cols],
            names=["Price", "Ticker"],
        )
        raw_matrix = np.column_stack(
            [data_dict[(tkr, col)] for tkr in tickers for col in price_cols]
        )
        df = pd.DataFrame(raw_matrix, index=dates, columns=columns)
        df.index.name = "Date"
        return df

    def test_collect_price_history_returns_multiindex(self, collector, mock_raw_download):
        """
        목적: yfinance.download 모킹 후 collect_price_history가
              (date, ticker) MultiIndex를 가진 non-empty DataFrame을 반환하는지 검증.
        """
        with patch("data_pipeline.collectors.yfinance_collector.yf.download",
                   return_value=mock_raw_download):
            df = collector.collect_price_history(tickers=["AAPL", "MSFT"])

        assert not df.empty, "결과 DataFrame이 비어있으면 안 됨"
        assert isinstance(df.index, pd.MultiIndex), \
            "결과 인덱스가 MultiIndex여야 함 (date, ticker)"

    def test_collect_price_history_ticker_count(self, collector, mock_raw_download):
        """
        목적: 2개 티커 요청 시 결과 DataFrame에 정확히 2개 티커가 포함되는지 검증.
        """
        with patch("data_pipeline.collectors.yfinance_collector.yf.download",
                   return_value=mock_raw_download):
            df = collector.collect_price_history(tickers=["AAPL", "MSFT"])

        n_tickers = df.index.get_level_values("ticker").nunique()
        assert n_tickers == 2, \
            f"티커 수가 2여야 하지만 {n_tickers}임"

    def test_collect_price_history_derived_columns_present(self, collector, mock_raw_download):
        """
        목적: collect_price_history 결과에 파생 컬럼(returns_1d, log_returns,
              dollar_volume)이 포함되는지 검증.
        """
        with patch("data_pipeline.collectors.yfinance_collector.yf.download",
                   return_value=mock_raw_download):
            df = collector.collect_price_history(tickers=["AAPL", "MSFT"])

        for col in ("returns_1d", "log_returns", "dollar_volume"):
            assert col in df.columns, f"파생 컬럼 '{col}'이 결과에 없음"

    def test_collect_price_history_propagates_exception(self, collector):
        """
        목적: yf.download가 예외를 발생시키면 collect_price_history도 예외를
              그대로 전파하는지 검증 (에러 무시 금지).
        """
        with patch("data_pipeline.collectors.yfinance_collector.yf.download",
                   side_effect=ConnectionError("network error")):
            with pytest.raises(Exception):
                collector.collect_price_history(tickers=["AAPL"])


# ══════════════════════════════════════════════════════════════════════════════
# 3. FREDCollector 테스트
# ══════════════════════════════════════════════════════════════════════════════

class TestFREDCollector:
    """FREDCollector의 시리즈 수집 및 파생 피처 계산 검증 (fredapi 직접 주입)."""

    @pytest.fixture
    def mock_fred_client(self):
        """fredapi.Fred 인스턴스를 MagicMock으로 대체."""
        rng = np.random.default_rng(42)
        dates = pd.date_range("2022-01-01", periods=100, freq="B")
        mock = MagicMock(name="FredClient")
        mock.get_series.return_value = pd.Series(
            rng.uniform(1.0, 5.5, 100),
            index=dates,
            name="DFF",
        )
        return mock

    @pytest.fixture
    def collector(self):
        return FREDCollector(api_key="dummy_key_test", config=_fred_cfg())

    def test_fetch_series_returns_pandas_series(self, collector, mock_fred_client):
        """
        목적: fetch_series가 fredapi.get_series 결과를 pd.Series로 반환하고
              name 속성과 DatetimeIndex가 올바르게 설정되는지 검증.
        """
        collector._fred = mock_fred_client  # API 호출 없이 직접 주입

        result = collector.fetch_series("DFF")

        assert isinstance(result, pd.Series), "결과가 pd.Series여야 함"
        assert result.name == "DFF", "시리즈 name이 요청한 series_id여야 함"
        assert isinstance(result.index, pd.DatetimeIndex), \
            "결과 인덱스가 DatetimeIndex여야 함"
        mock_fred_client.get_series.assert_called_once()

    def test_fetch_series_graceful_on_api_error(self, collector):
        """
        목적: fredapi 호출 중 예외 발생 시 fetch_series가 빈 Series를 반환하며
              예외를 전파하지 않는지 검증 (graceful degradation).
        """
        mock_fred = MagicMock()
        mock_fred.get_series.side_effect = RuntimeError("connection timeout")
        collector._fred = mock_fred

        result = collector.fetch_series("DFF")

        assert isinstance(result, pd.Series), "오류 시 빈 Series를 반환해야 함"
        assert result.empty, "오류 시 Series가 비어있어야 함"
        assert result.name == "DFF", "오류 시에도 name이 보존되어야 함"

    def test_derived_features_yield_curve_calculation(self, collector):
        """
        목적: _add_derived_features가 DGS10 - DGS2 로 yield_curve_10_2를 계산하고,
              DGS10 < DGS2인 시점에서 yield_curve_inverted = 1을 반환하는지 검증.
        """
        dates = pd.date_range("2022-01-01", periods=50, freq="B")
        # DGS2가 후반부에 DGS10을 역전하도록 설계
        df = pd.DataFrame(
            {
                "DGS10": np.linspace(3.0, 4.0, 50),
                "DGS2":  np.linspace(2.0, 4.5, 50),
            },
            index=dates,
        )

        result = collector._add_derived_features(df)

        assert "yield_curve_10_2" in result.columns, \
            "yield_curve_10_2 컬럼이 생성되어야 함"
        assert "yield_curve_inverted" in result.columns, \
            "yield_curve_inverted 컬럼이 생성되어야 함"

        # 역전 구간 검증: DGS10 < DGS2 인 행에서 yield_curve_inverted == 1
        inverted_mask = result["DGS10"] < result["DGS2"]
        assert inverted_mask.any(), "테스트 데이터에 역전 구간이 있어야 함"
        assert (result.loc[inverted_mask, "yield_curve_inverted"] == 1).all(), \
            "역전 구간에서 yield_curve_inverted가 모두 1이어야 함"


# ══════════════════════════════════════════════════════════════════════════════
# 4. DataProcessor 테스트
# ══════════════════════════════════════════════════════════════════════════════

class TestDataProcessor:
    """DataProcessor의 품질검사 / 정제 / 매크로 winsorize 검증 (실제 DataFrame 사용)."""

    @pytest.fixture
    def processor(self):
        return DataProcessor(config=_proc_cfg())

    @pytest.fixture
    def clean_df(self):
        """논리적으로 일관된 30일 OHLCV DataFrame."""
        return _make_ohlcv(n=30)

    # ── quality_check ─────────────────────────────────────────────────────────

    def test_quality_check_passes_on_clean_data(self, processor, clean_df):
        """
        목적: 결측치·이상치·비일관성이 없는 깨끗한 DataFrame은 quality_check의
              모든 항목을 통과하고 report.passed == True여야 함을 검증.
        """
        report = processor.quality_check(clean_df, "test_ohlcv")

        assert report.passed, \
            f"깨끗한 데이터는 품질검사를 통과해야 함. 요약: {report.summary()}"

    def test_quality_check_fails_on_missing_required_column(self, processor, clean_df):
        """
        목적: required_columns 중 하나(volume)가 없으면 quality_check가 실패하고
              'required_columns' 검사 항목이 기록되는지 검증.
        """
        df_no_vol = clean_df.drop(columns=["volume"])

        report = processor.quality_check(
            df_no_vol, "test_no_volume",
            required_columns=["close", "volume"],
        )

        assert not report.passed, \
            "필수 컬럼 누락 시 quality_check가 실패해야 함"
        check_names = [c["check"] for c in report.checks]
        assert "required_columns" in check_names, \
            "required_columns 검사 항목이 report에 포함되어야 함"

    def test_quality_check_fails_on_empty_dataframe(self, processor):
        """
        목적: 빈 DataFrame은 'not_empty' 검사를 통과하지 못하고
              report.passed == False를 반환해야 함을 검증.
        """
        report = processor.quality_check(pd.DataFrame(), "empty_dataset")

        assert not report.passed, "빈 DataFrame은 품질검사에서 실패해야 함"
        first_check = report.checks[0]
        assert first_check["check"] == "not_empty", \
            "첫 번째 검사 항목이 'not_empty'여야 함"
        assert not first_check["passed"], \
            "빈 DataFrame에서 'not_empty' 검사가 False여야 함"

    # ── clean_prices ──────────────────────────────────────────────────────────

    def test_clean_prices_removes_zero_close(self, processor, clean_df):
        """
        목적: close 가격이 0인 행은 clean_prices 후 0이 아닌 값(NaN 또는 ffill 값)으로
              대체되는지 검증. zero price → NaN → forward-fill.
        """
        df = clean_df.copy()
        zero_idx = df.index[5]
        df.loc[zero_idx, "close"] = 0.0

        cleaned = processor.clean_prices(df)

        assert cleaned.loc[zero_idx, "close"] != 0.0, \
            "zero price는 clean_prices 후 0으로 남으면 안 됨 (NaN 또는 ffill 값)"

    def test_clean_prices_nulls_ohlc_on_inconsistency(self, processor, clean_df):
        """
        목적: high < close인 OHLC 불일치 행에서 clean_prices가 해당 행의
              OHLC 컬럼을 NaN 처리하는지 검증.
        """
        df = clean_df.copy()
        bad_idx = df.index[10]
        df.loc[bad_idx, "high"] = 1.0  # close ≈ 150, high = 1 → 명백한 불일치

        cleaned = processor.clean_prices(df)

        # OHLC 불일치 행: open/high/low는 NaN으로 처리됨 (close는 ffill될 수 있음)
        assert pd.isna(cleaned.loc[bad_idx, "high"]), \
            "OHLC 불일치 시 high가 NaN이어야 함"
        assert pd.isna(cleaned.loc[bad_idx, "open"]), \
            "OHLC 불일치 시 open이 NaN이어야 함"

    # ── clean_macro ───────────────────────────────────────────────────────────

    def test_clean_macro_winsorizes_extreme_outliers(self, processor):
        """
        목적: clean_macro가 5σ를 초과하는 극단값을 5σ 이내로 클리핑(winsorize)하는지
              검증. 주입한 999.0 이상값이 클리핑 후 훨씬 작은 값으로 대체되어야 함.
        """
        rng = np.random.default_rng(42)
        dates = pd.date_range("2020-01-01", periods=100, freq="B")
        values = rng.normal(3.0, 0.3, 100)
        values[50] = 999.0  # 극단값 주입 (약 3300σ 이상)

        df = pd.DataFrame({"DFF": values}, index=dates)
        cleaned = processor.clean_macro(df)

        # clean_macro는 [mu - 5σ, mu + 5σ] 로 클리핑
        mu    = df["DFF"].mean()
        sigma = df["DFF"].std()
        upper = mu + 5 * sigma

        assert cleaned["DFF"].max() <= upper + 1e-6, \
            f"극단값이 5σ ({upper:.2f}) 이내로 클리핑되어야 함, 실제={cleaned['DFF'].max():.2f}"
        assert cleaned["DFF"].max() < 999.0, \
            "999.0 이상값이 그대로 남아있으면 안 됨"


# ══════════════════════════════════════════════════════════════════════════════
# 5. DuckDBStorage 테스트
# ══════════════════════════════════════════════════════════════════════════════

class TestDuckDBStorage:
    """
    DuckDBStorage 저장·조회·감사로그 검증.
    pytest tmp_path를 사용하여 임시 파일 DB를 생성하며, 테스트 후 자동 삭제됨.
    """

    @pytest.fixture
    def storage(self, tmp_path):
        """각 테스트마다 독립된 임시 DuckDB 인스턴스 생성 (사이드이펙트 없음)."""
        return DuckDBStorage(db_path=tmp_path / "test.duckdb")

    @pytest.fixture
    def prices_df(self):
        """write_prices 테스트용 최소 OHLCV DataFrame — date/ticker 일반 컬럼."""
        rng = np.random.default_rng(42)
        dates = pd.date_range("2023-01-02", periods=5, freq="B")
        tickers = ["AAPL", "MSFT"]
        rows = []
        for tkr in tickers:
            close = 150.0 * np.cumprod(1.0 + rng.normal(0.0003, 0.008, 5))
            for i, dt in enumerate(dates):
                rows.append({
                    "date":   dt.date(),
                    "ticker": tkr,
                    "open":   float(close[i] * 0.998),
                    "high":   float(close[i] * 1.010),
                    "low":    float(close[i] * 0.990),
                    "close":  float(close[i]),
                    "volume": int(rng.integers(1_000_000, 5_000_000)),
                })
        return pd.DataFrame(rows)

    def test_init_creates_all_schema_tables(self, storage):
        """
        목적: DuckDBStorage 초기화 후 SCHEMA에 정의된 모든 테이블이
              table_stats()에 나타나는지 검증. 테이블 누락 시 즉시 발견.
        """
        stats = storage.table_stats()
        expected = set(DuckDBStorage.SCHEMA.keys())
        actual   = set(stats["table"].tolist())

        missing = expected - actual
        assert not missing, f"초기화 후 누락된 테이블: {missing}"

    def test_write_prices_returns_correct_row_count(self, storage, prices_df):
        """
        목적: write_prices 호출이 입력 DataFrame의 행 수와 같은 값을 반환하는지
              검증. AAPL 5행 + MSFT 5행 = 10행 기대.
        """
        n_written = storage.write_prices(prices_df)

        assert n_written == len(prices_df), (
            f"write_prices가 {len(prices_df)}를 반환해야 하지만 {n_written} 반환"
        )

    def test_get_prices_ticker_filter(self, storage, prices_df):
        """
        목적: write_prices 후 get_prices(tickers=["AAPL"])가 AAPL 행만 반환하고
              다른 티커가 섞이지 않는지 검증.
        """
        storage.write_prices(prices_df)
        result = storage.get_prices(tickers=["AAPL"])

        assert not result.empty, "AAPL 데이터가 조회되어야 함"
        assert (result["ticker"] == "AAPL").all(), \
            "조회 결과에 AAPL 외 다른 티커가 포함되면 안 됨"
        assert len(result) == 5, \
            f"AAPL 데이터가 5행이어야 하지만 {len(result)}행"

    def test_upsert_empty_dataframe_returns_zero(self, storage):
        """
        목적: 빈 DataFrame을 upsert하면 0을 반환하고 예외가 발생하지 않는지 검증.
              빈 데이터는 조용히 무시되어야 함.
        """
        result = storage.upsert(
            pd.DataFrame(),
            "prices_daily",
            primary_keys=["date", "ticker"],
        )

        assert result == 0, f"빈 DataFrame upsert는 0을 반환해야 함 (실제: {result})"

    def test_log_pipeline_run_persisted_and_queryable(self, storage):
        """
        목적: log_pipeline_run 호출 후 pipeline_runs 테이블에서 해당 run_id가
              조회되고 status / rows_processed가 정확히 저장되는지 검증.
        """
        run_id = "unit-test-run-001"
        now = datetime.now()

        storage.log_pipeline_run(
            run_id=run_id,
            run_type="unit_test",
            started_at=now,
            completed_at=now,
            status="SUCCESS",
            rows_processed=42,
            errors=[],
            metadata={"env": "test"},
        )

        result = storage.query(
            f"SELECT * FROM pipeline_runs WHERE run_id = '{run_id}'"
        )

        assert len(result) == 1, \
            f"로그된 실행 기록이 1건이어야 하지만 {len(result)}건 조회됨"
        assert result.iloc[0]["status"] == "SUCCESS", \
            "status가 'SUCCESS'로 저장되어야 함"
        assert result.iloc[0]["rows_processed"] == 42, \
            "rows_processed가 42로 저장되어야 함"
