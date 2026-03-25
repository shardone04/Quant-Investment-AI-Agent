"""
tests/test_data_quality.py

Data Quality 모듈 테스트
========================

테스트 대상:
  1. QualityIssue / QualityReport    : 기반 데이터클래스·집계 메서드
  2. MissingDataHandler              : 결측치 탐지·처리 (ffill, drop)
  3. OutlierDetector                 : 이상치 탐지·처리 (IQR, price validity)
  4. SurvivalBiasRemover             : 생존 편향 제거 (short-history, post-delist)
  5. AuditTrail                      : 이벤트 로그 저장·조회
  6. DataQualityManager              : 오케스트레이터 (fix_missing / fix_outliers)

조건:
  - NaN, 이상치(평균의 10배), OHLC 논리 오류를 의도적으로 포함한 더미 데이터 사용
  - DuckDB는 pytest tmp_path fixture로 파일 격리
  - 외부 네트워크·실제 데이터베이스 경로 미사용 (mock 또는 tmp_path)
"""

from __future__ import annotations

import uuid
from datetime import datetime
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from data_quality.base import (
    CheckSeverity,
    IssueType,
    QualityIssue,
    QualityReport,
    RemediationAction,
)
from data_quality.missing_outlier.handler import (
    GapDetector,
    MissingDataHandler,
    OutlierDetector,
)
from data_quality.survival_bias.survival_bias import (
    DelistingDatabase,
    SurvivalBiasRemover,
)
from data_quality.audit.audit_trail import AuditTrail


# ─────────────────────────────────────────────────────────────────────────────
# 공통 헬퍼 팩토리
# ─────────────────────────────────────────────────────────────────────────────

def _make_report(name: str = "test_dataset", n_rows: int = 100) -> QualityReport:
    """테스트용 QualityReport 인스턴스."""
    return QualityReport(
        run_id=str(uuid.uuid4())[:8],
        dataset_name=name,
        started_at=datetime.now(),
        n_rows_input=n_rows,
    )


def _make_ohlcv(n: int = 100, seed: int = 42) -> pd.DataFrame:
    """
    단일 종목 OHLCV DatetimeIndex DataFrame.
    close, high, low, open, volume 포함. 이상치·NaN 없는 정상 데이터.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-02", periods=n, freq="B")
    close = 100.0 * np.cumprod(1.0 + rng.normal(0.0003, 0.012, n))
    open_ = close * (1.0 + rng.uniform(-0.002, 0.002, n))
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.001, 0.008, n))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.001, 0.008, n))
    volume = rng.integers(1_000_000, 10_000_000, n).astype(float)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=dates,
    )


def _make_multiindex_panel(
    tickers: list[str],
    n_per_ticker: dict[str, int] | int = 50,
    start: str = "2023-01-02",
    seed: int = 42,
) -> pd.DataFrame:
    """
    MultiIndex (date, ticker) OHLCV DataFrame.
    n_per_ticker: 종목별 row 수를 dict로 지정하거나 int로 동일 적용.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for tkr in tickers:
        n = n_per_ticker[tkr] if isinstance(n_per_ticker, dict) else n_per_ticker
        dates = pd.date_range(start, periods=n, freq="B")
        close = 100.0 * np.cumprod(1.0 + rng.normal(0.0003, 0.012, n))
        for d, c in zip(dates, close):
            rows.append({"date": d, "ticker": tkr, "close": c})
    return (
        pd.DataFrame(rows)
        .set_index(["date", "ticker"])
        .sort_index()
    )


def _make_issue(
    issue_type: IssueType = IssueType.NULL_VALUE,
    severity: CheckSeverity = CheckSeverity.WARNING,
    n_affected: int = 5,
    dataset: str = "test",
) -> QualityIssue:
    """테스트용 QualityIssue 인스턴스."""
    return QualityIssue(
        issue_id=f"test_{issue_type.value}",
        issue_type=issue_type,
        severity=severity,
        dataset=dataset,
        column="close",
        ticker=None,
        date_range=None,
        n_affected=n_affected,
        description="테스트 이슈",
        action_taken=RemediationAction.FLAG_ONLY,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 1. TestQualityBaseClasses
# ─────────────────────────────────────────────────────────────────────────────

class TestQualityBaseClasses:
    """QualityIssue / QualityReport 데이터클래스 기본 동작 검증."""

    def test_quality_issue_to_dict_has_required_keys(self):
        """QualityIssue.to_dict()가 필수 키를 모두 포함한다."""
        issue = _make_issue()
        d = issue.to_dict()
        for key in ["issue_id", "issue_type", "severity", "dataset",
                    "n_affected", "description", "action_taken"]:
            assert key in d, f"'{key}' 키 없음"
        # Enum 값이 문자열로 직렬화되는지 확인
        assert isinstance(d["issue_type"], str)
        assert isinstance(d["severity"], str)

    def test_quality_issue_to_json_is_parseable(self):
        """QualityIssue.to_json()이 유효한 JSON 문자열을 반환한다."""
        import json
        issue = _make_issue()
        j = issue.to_json()
        parsed = json.loads(j)
        assert parsed["issue_type"] == IssueType.NULL_VALUE.value

    def test_quality_report_summary_dict_structure(self):
        """QualityReport.summary_dict()가 rows/checks/data_quality 키를 가진다."""
        report = _make_report()
        report.n_rows_output = 95
        s = report.summary_dict()
        assert "rows" in s
        assert "checks" in s
        assert "data_quality" in s
        assert s["rows"]["input"] == 100
        assert s["passed"] is True

    def test_add_fatal_issue_fails_report(self):
        """FATAL 심각도 이슈를 추가하면 report.passed가 False가 된다."""
        report = _make_report()
        assert report.passed is True
        fatal_issue = _make_issue(severity=CheckSeverity.FATAL)
        report.add_issue(fatal_issue)
        assert report.passed is False

    def test_add_warning_issue_does_not_fail_report(self):
        """WARNING 이슈는 report.passed에 영향을 주지 않는다."""
        report = _make_report()
        report.add_issue(_make_issue(severity=CheckSeverity.WARNING))
        assert report.passed is True

    def test_error_issues_filter(self):
        """error_issues()가 ERROR / FATAL 이슈만 반환한다."""
        report = _make_report()
        report.add_issue(_make_issue(severity=CheckSeverity.INFO))
        report.add_issue(_make_issue(severity=CheckSeverity.WARNING))
        report.add_issue(_make_issue(severity=CheckSeverity.ERROR))
        report.add_issue(_make_issue(severity=CheckSeverity.FATAL))
        errors = report.error_issues()
        assert len(errors) == 2
        for e in errors:
            assert e.severity in (CheckSeverity.ERROR, CheckSeverity.FATAL)

    def test_by_type_filter(self):
        """by_type()이 특정 이슈 타입만 필터링한다."""
        report = _make_report()
        report.add_issue(_make_issue(issue_type=IssueType.NULL_VALUE))
        report.add_issue(_make_issue(issue_type=IssueType.NULL_VALUE))
        report.add_issue(_make_issue(issue_type=IssueType.ZERO_PRICE))
        null_issues = report.by_type(IssueType.NULL_VALUE)
        assert len(null_issues) == 2
        price_issues = report.by_type(IssueType.ZERO_PRICE)
        assert len(price_issues) == 1


# ─────────────────────────────────────────────────────────────────────────────
# 2. TestMissingDataHandler
# ─────────────────────────────────────────────────────────────────────────────

class TestMissingDataHandler:
    """MissingDataHandler.check() 결측치 탐지·처리 검증."""

    @pytest.fixture
    def handler(self):
        return MissingDataHandler(max_ffill_days=5, max_null_pct_row=0.80,
                                  max_null_pct_col=0.40)

    def test_null_count_decreases_after_check(self, handler):
        """close에 NaN이 있는 DataFrame을 처리하면 NaN 수가 줄어든다."""
        df = _make_ohlcv(100)
        # 중간 구간에 NaN 삽입 (5개)
        df.loc[df.index[30:35], "close"] = np.nan
        nulls_before = df.isna().sum().sum()

        report = _make_report(n_rows=len(df))
        result = handler.check(df, report)

        nulls_after = result.isna().sum().sum()
        assert nulls_after < nulls_before, \
            f"NaN 감소 실패: before={nulls_before}, after={nulls_after}"
        assert report.n_nulls_before > 0
        assert report.n_nulls_after <= report.n_nulls_before

    def test_ffill_strategy_fills_close(self, handler):
        """close의 NaN이 ffill 전략으로 채워진다 (limit=5 내)."""
        df = _make_ohlcv(50)
        # 3개 연속 NaN → limit=5 이내 → ffill로 복구 가능
        df.loc[df.index[10:13], "close"] = np.nan
        report = _make_report(n_rows=len(df))
        result = handler.check(df, report)

        # 첫 번째 유효값 이전 행은 ffill 불가이나, 중간 NaN은 채워져야 함
        remaining_nans = result.loc[df.index[10:13], "close"].isna().sum()
        assert remaining_nans == 0, \
            f"ffill 후 close NaN이 남아있음: {remaining_nans}개"

    def test_high_null_column_dropped(self, handler):
        """>40% null인 non-protected 컬럼이 제거된다."""
        df = _make_ohlcv(100)
        df["sparse_feature"] = np.nan  # 100% null → should be dropped
        assert "sparse_feature" in df.columns

        report = _make_report(n_rows=len(df))
        result = handler.check(df, report)

        assert "sparse_feature" not in result.columns, \
            "100% null 컬럼이 제거되지 않음"

    def test_protected_price_columns_not_dropped(self, handler):
        """close/high/low/open/volume은 null 비율이 높아도 제거되지 않는다."""
        df = _make_ohlcv(10)
        # close를 50% null로 만들어도 drop되면 안 됨
        df.loc[df.index[:5], "close"] = np.nan
        report = _make_report(n_rows=len(df))
        result = handler.check(df, report)

        for col in ["close", "high", "low", "open", "volume"]:
            assert col in result.columns, f"보호 컬럼 '{col}'이 삭제됨"

    def test_empty_dataframe_returns_empty(self, handler):
        """빈 DataFrame 입력 시 빈 DataFrame을 반환한다."""
        empty = pd.DataFrame(columns=["close", "high", "low", "open", "volume"])
        report = _make_report(n_rows=0)
        result = handler.check(empty, report)
        assert result.empty

    def test_report_only_mode_no_modification(self):
        """report_only=True이면 데이터가 수정되지 않는다."""
        handler_ro = MissingDataHandler(report_only=True)
        df = _make_ohlcv(50)
        df.loc[df.index[10:15], "close"] = np.nan
        nulls_before = df.isna().sum().sum()

        report = _make_report(n_rows=len(df))
        result = handler_ro.check(df, report)

        nulls_after = result.isna().sum().sum()
        assert nulls_after == nulls_before, \
            "report_only=True인데 데이터가 수정됨"

    def test_null_summary_static_method(self):
        """MissingDataHandler.null_summary()가 올바른 컬럼을 가진 DataFrame을 반환한다."""
        df = _make_ohlcv(50)
        df.loc[df.index[0:5], "close"] = np.nan
        summary = MissingDataHandler.null_summary(df)

        assert isinstance(summary, pd.DataFrame)
        for col in ["null_count", "null_pct"]:
            assert col in summary.columns, f"'{col}' 컬럼 없음"
        # close가 가장 높은 null_pct를 가져야 함
        assert summary.loc["close", "null_count"] == 5


# ─────────────────────────────────────────────────────────────────────────────
# 3. TestOutlierDetector
# ─────────────────────────────────────────────────────────────────────────────

class TestOutlierDetector:
    """OutlierDetector.check() 이상치 탐지·처리 검증."""

    def test_zero_price_set_to_nan(self):
        """close=0인 행이 NaN으로 변환된다."""
        detector = OutlierDetector(methods=["price"])
        df = _make_ohlcv(50)
        # 인위적으로 0 가격 삽입
        df.loc[df.index[20], "close"] = 0.0
        df.loc[df.index[20], "high"] = 0.0
        df.loc[df.index[20], "low"] = 0.0

        report = _make_report(n_rows=len(df))
        result = detector.check(df, report)

        assert pd.isna(result.loc[df.index[20], "close"]), \
            "zero close price가 NaN으로 변환되지 않음"
        assert report.n_outliers_fixed > 0

    def test_negative_price_fails_report(self):
        """음수 가격이 있으면 report.passed가 False가 된다."""
        detector = OutlierDetector(methods=["price"])
        df = _make_ohlcv(50)
        df.loc[df.index[10], "close"] = -5.0

        report = _make_report(n_rows=len(df))
        detector.check(df, report)

        assert report.passed is False, "음수 가격인데 report.passed가 True임"

    def test_ohlc_consistency_violation_nulled(self):
        """high < low (OHLC 논리 오류) 행이 NaN으로 처리된다."""
        detector = OutlierDetector(methods=["price"])
        df = _make_ohlcv(50)
        # high < low 오류 삽입
        idx = df.index[15]
        df.loc[idx, "high"] = 90.0
        df.loc[idx, "low"] = 110.0   # low > high: 논리 오류

        report = _make_report(n_rows=len(df))
        result = detector.check(df, report)

        assert pd.isna(result.loc[idx, "high"]), \
            "OHLC 오류 행의 high가 NaN으로 변환되지 않음"
        assert pd.isna(result.loc[idx, "low"]), \
            "OHLC 오류 행의 low가 NaN으로 변환되지 않음"

    def test_extreme_return_clipped_to_max_return(self):
        """returns 컬럼에서 max_return(0.5)을 초과하는 값이 클리핑된다."""
        detector = OutlierDetector(methods=["returns"], max_return=0.50)
        rng = np.random.default_rng(42)
        dates = pd.date_range("2023-01-02", periods=100, freq="B")
        returns = rng.normal(0.0, 0.01, 100)
        returns[50] = 2.0   # 극단값: +200%
        returns[51] = -1.5  # 극단값: -150%
        df = pd.DataFrame({"returns_1d": returns}, index=dates)

        report = _make_report(n_rows=len(df))
        result = detector.check(df, report)

        assert result["returns_1d"].max() <= 0.50, \
            f"극단 return 클리핑 실패: max={result['returns_1d'].max():.4f}"
        assert result["returns_1d"].min() >= -0.50, \
            f"극단 return 클리핑 실패: min={result['returns_1d'].min():.4f}"

    def test_iqr_outlier_clipped_in_stat_column(self):
        """IQR 방법으로 stat 컬럼(비-OHLCV)의 극단값이 IQR 범위 내로 클리핑된다."""
        detector = OutlierDetector(methods=["iqr"], iqr_multiplier=3.0)
        rng = np.random.default_rng(42)
        dates = pd.date_range("2023-01-02", periods=100, freq="B")
        # 정상 팩터 값 + 이상치 1개 (평균의 ~1000배)
        vals = rng.normal(1.0, 0.2, 100)
        vals[50] = 1000.0  # 극단 이상치 (1/100 = 1% < 5% → IQR 적용됨)
        df = pd.DataFrame(
            {"close": rng.normal(100, 5, 100),   # OHLCV → IQR 대상 아님
             "factor_score": vals},               # stat_col → IQR 대상
            index=dates,
        )

        report = _make_report(n_rows=len(df))
        result = detector.check(df, report)

        # 이상치가 클리핑되어 1000 미만이어야 함
        assert result["factor_score"].max() < 100.0, \
            f"IQR 이상치가 클리핑되지 않음: max={result['factor_score'].max():.1f}"

    def test_empty_dataframe_returns_empty(self):
        """빈 DataFrame 입력 시 빈 DataFrame을 반환한다."""
        detector = OutlierDetector(methods=["price", "iqr"])
        empty = pd.DataFrame(columns=["close", "high", "low"])
        report = _make_report(n_rows=0)
        result = detector.check(empty, report)
        assert result.empty

    def test_volume_zero_set_to_nan(self):
        """volume=0인 거래일(close>0)이 NaN으로 변환된다."""
        detector = OutlierDetector(methods=["volume"])
        df = _make_ohlcv(50)
        df.loc[df.index[25], "volume"] = 0.0

        report = _make_report(n_rows=len(df))
        result = detector.check(df, report)

        assert pd.isna(result.loc[df.index[25], "volume"]) or \
               result.loc[df.index[25], "volume"] != 0.0, \
            "zero volume이 처리되지 않음"


# ─────────────────────────────────────────────────────────────────────────────
# 4. TestSurvivorshipBiasRemover
# ─────────────────────────────────────────────────────────────────────────────

class TestSurvivorshipBiasRemover:
    """SurvivalBiasRemover.check() 생존 편향 제거 검증."""

    @pytest.fixture
    def delist_db(self, tmp_path):
        """격리된 DelistingDatabase (tmp_path 사용)."""
        return DelistingDatabase(tmp_path / "delist.duckdb")

    def test_short_history_ticker_removed(self, delist_db):
        """min_history_days=10 기준 5행뿐인 'TINY' 종목이 제거된다."""
        df = _make_multiindex_panel(
            tickers=["AAPL", "TINY"],
            n_per_ticker={"AAPL": 50, "TINY": 5},
        )
        remover = SurvivalBiasRemover(
            delist_db=delist_db,
            add_status_flags=False,
            apply_delist_returns=False,
            remove_post_delist=False,
            min_history_days=10,
        )
        report = _make_report(n_rows=len(df))
        result = remover.check(df, report)

        remaining_tickers = result.index.get_level_values("ticker").unique().tolist()
        assert "TINY" not in remaining_tickers, \
            "히스토리 부족 종목 'TINY'가 제거되지 않음"
        assert "AAPL" in remaining_tickers, \
            "충분한 히스토리의 'AAPL'이 잘못 제거됨"

    def test_long_history_ticker_kept(self, delist_db):
        """min_history_days=10 기준 50행 종목은 제거되지 않는다."""
        df = _make_multiindex_panel(["AAPL", "MSFT"], n_per_ticker=50)
        remover = SurvivalBiasRemover(
            delist_db=delist_db,
            add_status_flags=False,
            apply_delist_returns=False,
            remove_post_delist=False,
            min_history_days=10,
        )
        report = _make_report(n_rows=len(df))
        result = remover.check(df, report)

        remaining = result.index.get_level_values("ticker").unique().tolist()
        assert "AAPL" in remaining
        assert "MSFT" in remaining

    def test_status_flags_added(self, delist_db):
        """상장폐지 종목에 delist_flag=True, 정상 종목에 is_active=True가 설정된다."""
        # "GONE" 상장폐지 등록
        delist_db.add_delisting("GONE", "2023-06-01", "BANKRUPTCY", -1.0)

        df = _make_multiindex_panel(["AAPL", "GONE"], n_per_ticker=50)
        remover = SurvivalBiasRemover(
            delist_db=delist_db,
            add_status_flags=True,
            apply_delist_returns=False,
            remove_post_delist=False,
            min_history_days=1,
        )
        report = _make_report(n_rows=len(df))
        result = remover.check(df, report)

        assert "delist_flag" in result.columns, "delist_flag 컬럼이 없음"
        assert "is_active" in result.columns, "is_active 컬럼이 없음"

        # GONE 행은 delist_flag=True
        gone_rows = result.xs("GONE", level="ticker")
        assert gone_rows["delist_flag"].all(), \
            "GONE 종목 행에 delist_flag=True가 설정되지 않음"

        # AAPL 행은 is_active=True, delist_flag=False
        aapl_rows = result.xs("AAPL", level="ticker")
        assert aapl_rows["is_active"].all(), \
            "AAPL 종목 행에 is_active=True가 설정되지 않음"
        assert (~aapl_rows["delist_flag"]).all(), \
            "AAPL 종목 행에 delist_flag=False가 아님"

    def test_post_delist_rows_removed(self, delist_db):
        """상장폐지일 이후 데이터가 제거된다."""
        delist_db.add_delisting("GONE", "2023-06-01", "BANKRUPTCY", -1.0)

        # GONE: 2023-01-02 ~ 2023-12-31 (약 250 영업일, 6/1 이후 데이터 포함)
        dates = pd.date_range("2023-01-02", periods=200, freq="B")
        rows = []
        for d in dates:
            rows.append({"date": d, "ticker": "GONE", "close": 100.0})
            rows.append({"date": d, "ticker": "AAPL", "close": 150.0})
        df = (
            pd.DataFrame(rows)
            .set_index(["date", "ticker"])
            .sort_index()
        )

        remover = SurvivalBiasRemover(
            delist_db=delist_db,
            add_status_flags=False,
            apply_delist_returns=False,
            remove_post_delist=True,
            min_history_days=1,
        )
        report = _make_report(n_rows=len(df))
        result = remover.check(df, report)

        tickers_remaining = result.index.get_level_values("ticker").unique().tolist()
        if "GONE" in tickers_remaining:
            gone_dates = result.xs("GONE", level="ticker").index
            delist_ts = pd.Timestamp("2023-06-01")
            assert (gone_dates <= delist_ts).all(), \
                f"상장폐지일 이후 GONE 데이터가 남아있음: max_date={gone_dates.max()}"

        # AAPL은 영향받지 않아야 함
        assert "AAPL" in tickers_remaining
        aapl_count = result.xs("AAPL", level="ticker").shape[0]
        assert aapl_count == 200, f"AAPL 행 수가 변경됨: {aapl_count}"

    def test_report_survival_bias_removed_true(self, delist_db):
        """check() 호출 후 report.survival_bias_removed가 True가 된다."""
        df = _make_multiindex_panel(["AAPL"], n_per_ticker=50)
        remover = SurvivalBiasRemover(
            delist_db=delist_db,
            add_status_flags=False,
            apply_delist_returns=False,
            remove_post_delist=False,
            min_history_days=1,
        )
        report = _make_report(n_rows=len(df))
        remover.check(df, report)
        assert report.survival_bias_removed is True

    def test_non_multiindex_returns_unchanged(self, delist_db):
        """MultiIndex가 아닌 DataFrame은 수정 없이 반환된다."""
        df = _make_ohlcv(50)  # DatetimeIndex
        remover = SurvivalBiasRemover(
            delist_db=delist_db,
            add_status_flags=False,
            apply_delist_returns=False,
            remove_post_delist=False,
            min_history_days=1,
        )
        report = _make_report(n_rows=len(df))
        result = remover.check(df, report)
        # 비-MultiIndex → 경고 후 그대로 반환 (행 수 동일)
        assert len(result) == len(df)


# ─────────────────────────────────────────────────────────────────────────────
# 5. TestAuditTrail
# ─────────────────────────────────────────────────────────────────────────────

class TestAuditTrail:
    """AuditTrail 이벤트 로그 저장·조회 검증."""

    @pytest.fixture
    def audit(self, tmp_path):
        """격리된 AuditTrail (tmp_path 사용)."""
        return AuditTrail(db_path=tmp_path / "audit.duckdb")

    @pytest.fixture
    def sample_report(self) -> QualityReport:
        """이슈가 포함된 샘플 QualityReport."""
        report = QualityReport(
            run_id="test_run_01",
            dataset_name="prices",
            started_at=datetime(2024, 1, 15, 10, 0, 0),
            completed_at=datetime(2024, 1, 15, 10, 0, 5),
            n_rows_input=1000,
            n_rows_output=990,
            n_nulls_before=50,
            n_nulls_after=5,
            n_outliers_fixed=10,
        )
        report.add_issue(_make_issue(severity=CheckSeverity.WARNING, dataset="prices"))
        return report

    def test_log_run_persists_to_db(self, audit, sample_report):
        """log_run() 후 get_run_history()에서 해당 run이 조회된다."""
        audit.log_run(sample_report, pipeline_step="unit_test")
        history = audit.get_run_history(dataset_name="prices")

        assert isinstance(history, pd.DataFrame)
        assert len(history) >= 1
        run_ids = history["run_id"].tolist()
        assert "test_run_01" in run_ids

    def test_get_run_history_returns_dataframe(self, audit, sample_report):
        """get_run_history()가 pd.DataFrame을 반환한다."""
        audit.log_run(sample_report, pipeline_step="unit_test")
        history = audit.get_run_history()
        assert isinstance(history, pd.DataFrame)
        # 최소한 run_id, dataset_name, passed 컬럼을 포함
        for col in ["run_id", "dataset_name", "passed"]:
            assert col in history.columns, f"'{col}' 컬럼 없음"

    def test_get_run_history_filter_by_dataset(self, audit):
        """dataset_name 필터가 해당 데이터셋의 run만 반환한다."""
        report_a = QualityReport(
            run_id="run_prices_01", dataset_name="prices",
            started_at=datetime.now(), n_rows_input=100,
        )
        report_b = QualityReport(
            run_id="run_macro_01", dataset_name="macro",
            started_at=datetime.now(), n_rows_input=50,
        )
        audit.log_run(report_a, "test")
        audit.log_run(report_b, "test")

        prices_history = audit.get_run_history(dataset_name="prices")
        assert all(prices_history["dataset_name"] == "prices"), \
            "prices 필터에 다른 데이터셋 run이 포함됨"

    def test_log_schema_snapshot_no_error(self, audit):
        """log_schema_snapshot()이 오류 없이 완료된다."""
        df = _make_ohlcv(50)
        audit.log_schema_snapshot(df, "test_prices")  # Should not raise

    def test_multiple_runs_ordered_desc(self, audit):
        """복수의 run을 기록하면 get_run_history()가 최신 순으로 반환한다."""
        for i in range(3):
            r = QualityReport(
                run_id=f"run_{i:03d}", dataset_name="multi_test",
                started_at=datetime(2024, 1, i + 1, 0, 0, 0),
                completed_at=datetime(2024, 1, i + 1, 0, 0, 1),
                n_rows_input=100,
            )
            audit.log_run(r, "test")

        history = audit.get_run_history(dataset_name="multi_test")
        assert len(history) >= 3
        # 최신 날짜가 먼저 나와야 함 (ORDER BY started_at DESC)
        started_at = pd.to_datetime(history["started_at"].head(3))
        assert started_at.iloc[0] >= started_at.iloc[-1], \
            "get_run_history()가 내림차순으로 정렬되지 않음"


# ─────────────────────────────────────────────────────────────────────────────
# 6. TestDataQualityManager
# ─────────────────────────────────────────────────────────────────────────────

class TestDataQualityManager:
    """
    DataQualityManager 오케스트레이터 검증.
    DuckDBStorage / EnhancedVersionManager 등 외부 의존성은 Mock 처리.
    MissingDataHandler / OutlierDetector는 실제 객체 사용.
    """

    @pytest.fixture
    def dqm(self, tmp_path):
        """무거운 인프라 의존성을 Mock으로 교체한 DataQualityManager."""
        real_delist_db = DelistingDatabase(tmp_path / "delist.duckdb")
        real_audit     = AuditTrail(db_path=tmp_path / "audit.duckdb")

        with (
            patch("data_quality.data_quality_manager.DuckDBStorage"),
            patch("data_quality.data_quality_manager.EnhancedVersionManager"),
            patch("data_quality.data_quality_manager.IndexReconstitutionTracker"),
            patch("data_quality.data_quality_manager.DelistingDatabase",
                  return_value=real_delist_db),
            patch("data_quality.data_quality_manager.AuditTrail",
                  return_value=real_audit),
            patch("data_quality.data_quality_manager.QualityReporter"),
        ):
            from data_quality.data_quality_manager import DataQualityManager
            qm = DataQualityManager()

        return qm

    def test_fix_missing_returns_dataframe(self, dqm):
        """fix_missing()이 pd.DataFrame을 반환한다."""
        df = _make_ohlcv(100)
        df.loc[df.index[20:25], "close"] = np.nan

        result = dqm.fix_missing(df)

        assert isinstance(result, pd.DataFrame), \
            f"fix_missing() 반환 타입이 DataFrame이 아님: {type(result)}"
        assert len(result) > 0

    def test_fix_missing_reduces_nulls(self, dqm):
        """fix_missing() 적용 후 NaN 수가 줄어든다."""
        df = _make_ohlcv(100)
        df.loc[df.index[10:14], "close"] = np.nan   # 4개 NaN (ffill_5 범위 내)
        nulls_before = df.isna().sum().sum()

        result = dqm.fix_missing(df)
        nulls_after = result.isna().sum().sum()

        assert nulls_after < nulls_before, \
            f"fix_missing 후 NaN 감소 없음: before={nulls_before}, after={nulls_after}"

    def test_fix_outliers_returns_dataframe(self, dqm):
        """fix_outliers()가 pd.DataFrame을 반환한다."""
        df = _make_ohlcv(100)

        result = dqm.fix_outliers(df)

        assert isinstance(result, pd.DataFrame), \
            f"fix_outliers() 반환 타입이 DataFrame이 아님: {type(result)}"
        assert len(result) > 0

    def test_fix_outliers_removes_zero_price(self, dqm):
        """fix_outliers()가 zero price를 NaN으로 변환한다."""
        df = _make_ohlcv(50)
        df.loc[df.index[10], "close"] = 0.0
        df.loc[df.index[10], "high"]  = 0.0
        df.loc[df.index[10], "low"]   = 0.0

        result = dqm.fix_outliers(df)

        assert pd.isna(result.loc[df.index[10], "close"]), \
            "fix_outliers() 후 zero close가 NaN으로 변환되지 않음"

    def test_check_only_returns_quality_report(self, dqm):
        """check_only()가 QualityReport 인스턴스를 반환한다."""
        from data_quality.base import QualityReport as QR
        df = _make_ohlcv(50)

        report = dqm.check_only(df, "test_dataset")

        assert isinstance(report, QR), \
            f"check_only() 반환 타입이 QualityReport가 아님: {type(report)}"
        assert report.dataset_name == "test_dataset"
        assert report.n_rows_input == 50


# ─────────────────────────────────────────────────────────────────────────────
# 7. TestGapDetector
# ─────────────────────────────────────────────────────────────────────────────

class TestGapDetector:
    """GapDetector.check() 날짜 간격 탐지 검증."""

    def test_no_gap_in_continuous_series(self):
        """연속된 영업일 시계열에서 gap이 탐지되지 않는다."""
        detector = GapDetector(max_gap_days=5)
        df = _make_ohlcv(100)  # 연속 영업일
        report = _make_report(n_rows=len(df))
        detector.check(df, report)
        gap_issues = report.by_type(IssueType.GAP_IN_SERIES)
        assert len(gap_issues) == 0, \
            f"연속 시계열에서 gap이 탐지됨: {len(gap_issues)}개"

    def test_large_gap_is_detected(self):
        """20일 이상 gap이 있으면 이슈가 탐지된다."""
        detector = GapDetector(max_gap_days=5)
        # 앞 50일 + 30일 gap + 뒤 50일
        dates_before = pd.date_range("2023-01-02", periods=50, freq="B")
        dates_after  = pd.date_range("2023-04-01", periods=50, freq="B")
        all_dates = dates_before.append(dates_after)
        df = pd.DataFrame({"close": np.ones(len(all_dates))}, index=all_dates)

        report = _make_report(n_rows=len(df))
        detector.check(df, report)

        gap_issues = report.by_type(IssueType.GAP_IN_SERIES)
        assert len(gap_issues) >= 1, "큰 gap이 탐지되지 않음"
        assert any(issue.n_affected > 5 for issue in gap_issues), \
            "탐지된 gap의 크기가 max_gap_days를 초과하지 않음"

    def test_gap_detector_works_with_multiindex(self):
        """MultiIndex (date, ticker) DataFrame에서도 gap 탐지가 작동한다."""
        detector = GapDetector(max_gap_days=5)
        df = _make_multiindex_panel(["AAPL", "MSFT"], n_per_ticker=50)
        report = _make_report(n_rows=len(df))
        detector.check(df, report)
        # 정상 데이터라면 gap 없음
        gap_issues = report.by_type(IssueType.GAP_IN_SERIES)
        assert isinstance(gap_issues, list)
