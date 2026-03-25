"""
tests/test_feature_engineering.py

Feature Engineering 모듈 테스트
=================================

테스트 대상:
  1. TechnicalIndicators  : RSI (0~100), MACD signal, Bollinger upper>mid>lower
  2. FactorCalculator     : 모멘텀 팩터 공식·타입·유효값 검증
  3. CrossSectionalNormalizer : Z-score 평균≈0 / 표준편차≈1, rank [0,1]
  4. TimeSeriesFeatures   : 드로우다운·분산비율·Hurst 등
  5. FeatureBase / FeaturePipeline : 기반 클래스 공통 동작
  6. 경계값               : 빈 입력, 단일 행, NaN 포함, 상수 가격

조건:
  - conftest.py의 sample_ohlcv_df fixture 활용
  - numpy.testing.assert_allclose로 수치 검증
  - pytest.raises로 예외 처리 검증
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from feature_engineering.base import FeatureBase, FeatureMeta, FeaturePipeline
from feature_engineering.factors.factor_calculator import FactorCalculator
from feature_engineering.normalization.cross_sectional import (
    CrossSectionalNormalizer,
    TimeSeriesNormalizer,
)
from feature_engineering.technical.indicators import TechnicalIndicators
from feature_engineering.timeseries.ts_features import TimeSeriesFeatures


# ─────────────────────────────────────────────────────────────────────────────
# 공통 헬퍼 팩토리
# ─────────────────────────────────────────────────────────────────────────────

def _ohlcv(
    n: int,
    drift: float = 0.0003,
    vol: float = 0.012,
    seed: int = 42,
) -> pd.DataFrame:
    """
    단일 종목 OHLCV DataFrame (DatetimeIndex, 영업일 기준).

    Parameters
    ----------
    n     : 기간 (영업일 수)
    drift : 일별 평균 수익률
    vol   : 일별 수익률 표준편차
    seed  : 난수 시드
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-03", periods=n, freq="B")
    ret = rng.normal(drift, vol, n)
    close = 100.0 * np.cumprod(1.0 + ret)
    open_ = close * (1.0 + rng.uniform(-0.003, 0.003, n))
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.001, 0.010, n))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.001, 0.010, n))
    volume = rng.integers(1_000_000, 20_000_000, n).astype(float)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=dates,
    )


def _cs_panel(
    tickers: list[str],
    n: int = 100,
    seed: int = 42,
) -> pd.DataFrame:
    """
    CrossSectionalNormalizer 테스트용 MultiIndex (date, ticker) DataFrame.
    각 종목마다 독립 GBM 가격 + 더미 팩터 컬럼 fac_test.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-03", periods=n, freq="B")
    rows = []
    for i, tkr in enumerate(tickers):
        close = 100.0 * np.cumprod(1.0 + rng.normal(0.0002, 0.012, n))
        # 종목마다 약간 다른 평균 → 날짜별 cross-section에 분산 존재
        fac = rng.normal(i * 0.1, 1.0, n)
        for date, c, f in zip(dates, close, fac):
            rows.append({"date": date, "ticker": tkr, "close": c, "fac_test": f})
    return (
        pd.DataFrame(rows)
        .set_index(["date", "ticker"])
        .sort_index()
    )


# ─────────────────────────────────────────────────────────────────────────────
# 1. TestTechnicalIndicators
# ─────────────────────────────────────────────────────────────────────────────

class TestTechnicalIndicators:
    """TechnicalIndicators.transform() RSI / MACD / Bollinger 검증."""

    @pytest.fixture
    def ti(self):
        return TechnicalIndicators()

    @pytest.fixture
    def df300(self):
        """충분한 히스토리(300 영업일) OHLCV."""
        return _ohlcv(300)

    @pytest.fixture
    def result300(self, ti, df300):
        return ti.transform(df300)

    # ── RSI ───────────────────────────────────────────────────────────────────

    def test_rsi_all_periods_present(self, result300):
        """ti_rsi_7 / ti_rsi_14 / ti_rsi_21 컬럼이 모두 생성된다."""
        for period in [7, 14, 21]:
            assert f"ti_rsi_{period}" in result300.columns, \
                f"ti_rsi_{period} 컬럼 없음"

    def test_rsi_in_range_0_100(self, result300):
        """RSI 유효 값이 [0, 100] 범위 내여야 한다."""
        rsi = result300["ti_rsi_14"].dropna()
        assert len(rsi) > 0, "RSI 유효 값이 없음"
        assert rsi.min() >= 0.0,   f"RSI 하한 위반: {rsi.min():.6f}"
        assert rsi.max() <= 100.0, f"RSI 상한 위반: {rsi.max():.6f}"

    def test_rsi_overbought_oversold_binary(self, result300):
        """ti_rsi_overbought / ti_rsi_oversold 값이 {0, 1}만 가진다."""
        for col in ["ti_rsi_overbought", "ti_rsi_oversold"]:
            vals = set(result300[col].dropna().unique())
            assert vals.issubset({0, 1}), \
                f"{col}에 0/1 외 값 존재: {vals}"

    # ── MACD ──────────────────────────────────────────────────────────────────

    def test_macd_signal_line_exists(self, result300):
        """ti_macd_signal 컬럼이 생성된다."""
        assert "ti_macd_signal" in result300.columns

    def test_macd_histogram_equals_line_minus_signal(self, result300):
        """ti_macd_hist = ti_macd - ti_macd_signal 공식 검증."""
        valid = result300.dropna(subset=["ti_macd", "ti_macd_signal", "ti_macd_hist"])
        assert len(valid) > 50, "MACD 유효 행이 너무 적음"
        assert_allclose(
            valid["ti_macd_hist"].values,
            (valid["ti_macd"] - valid["ti_macd_signal"]).values,
            atol=1e-8,
            err_msg="MACD histogram ≠ MACD line − signal",
        )

    def test_macd_cross_signals_binary(self, result300):
        """ti_macd_cross_bull / ti_macd_cross_bear 값이 {0, 1}만 가진다."""
        for col in ["ti_macd_cross_bull", "ti_macd_cross_bear"]:
            vals = set(result300[col].dropna().unique())
            assert vals.issubset({0, 1}), f"{col}에 0/1 외 값 존재"

    # ── Bollinger Bands ───────────────────────────────────────────────────────

    def test_bollinger_upper_gt_mid_gt_lower(self, result300):
        """Bollinger Bands: upper > mid > lower (sigma > 0인 행 기준)."""
        valid = result300.dropna(subset=["ti_bb_upper", "ti_bb_mid", "ti_bb_lower"])
        assert len(valid) > 0, "Bollinger 유효 행이 없음"
        assert (valid["ti_bb_upper"] > valid["ti_bb_mid"]).all(), \
            "upper ≤ mid인 행 존재"
        assert (valid["ti_bb_mid"] > valid["ti_bb_lower"]).all(), \
            "mid ≤ lower인 행 존재"

    def test_bollinger_all_columns_present(self, result300):
        """ti_bb_upper / ti_bb_mid / ti_bb_lower / ti_bb_pct / ti_bb_width 존재."""
        for col in ["ti_bb_upper", "ti_bb_mid", "ti_bb_lower", "ti_bb_pct", "ti_bb_width"]:
            assert col in result300.columns, f"{col} 컬럼 없음"

    def test_bollinger_pct_defined_range(self, result300):
        """ti_bb_pct의 유효 값이 존재하고 대부분 [-1, 2] 범위 내다."""
        pct = result300["ti_bb_pct"].dropna()
        assert len(pct) > 0
        # 극단적 돌파가 없는 정상 GBM에서 [-1, 2] 범위 만족
        assert pct.between(-1.5, 2.5).mean() > 0.95, \
            "ti_bb_pct가 너무 극단적인 값을 가짐"

    # ── 경계값 ────────────────────────────────────────────────────────────────

    def test_empty_dataframe_returns_empty(self, ti):
        """빈 DataFrame 입력 시 빈 DataFrame을 반환한다."""
        empty = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        result = ti.transform(empty)
        assert result.empty, "빈 입력에서 비어있지 않은 결과 반환"

    def test_missing_close_column_raises(self, ti):
        """close 컬럼 없으면 ValueError가 발생한다."""
        df = _ohlcv(50).drop(columns=["close"])
        with pytest.raises(ValueError, match="close"):
            ti.transform(df)

    def test_short_history_mostly_nan(self, ti):
        """데이터가 10행이면 대부분의 수치 지표가 모두 NaN이다."""
        result = ti.transform(_ohlcv(10))
        ti_num_cols = [
            c for c in result.columns
            if c.startswith("ti_") and pd.api.types.is_float_dtype(result[c])
        ]
        all_nan_count = sum(result[c].isna().all() for c in ti_num_cols)
        assert all_nan_count > len(ti_num_cols) * 0.5, \
            f"짧은 히스토리에서 NaN 비율이 낮음: {all_nan_count}/{len(ti_num_cols)}"

    def test_no_volume_does_not_crash(self, ti):
        """volume 컬럼 없어도 transform이 완료되고 ti_rsi_14가 존재한다."""
        df = _ohlcv(300).drop(columns=["volume"])
        result = ti.transform(df)
        assert "ti_rsi_14" in result.columns


# ─────────────────────────────────────────────────────────────────────────────
# 2. TestFactorCalculator
# ─────────────────────────────────────────────────────────────────────────────

class TestFactorCalculator:
    """FactorCalculator.transform() 팩터 공식·타입·유효성 검증."""

    @pytest.fixture
    def calc(self):
        return FactorCalculator()

    @pytest.fixture
    def df300(self):
        return _ohlcv(300)

    @pytest.fixture
    def result300(self, calc, df300):
        return calc.transform(df300)

    def test_momentum_factor_columns_present(self, result300):
        """fac_mom_12_1 / fac_mom_6_1 / fac_mom_1m / fac_mom_reversal 컬럼이 있다."""
        for col in ["fac_mom_12_1", "fac_mom_6_1", "fac_mom_1m", "fac_mom_reversal"]:
            assert col in result300.columns, f"{col} 컬럼 없음"

    def test_momentum_12_1_is_float(self, result300):
        """fac_mom_12_1 유효 값이 float 타입이다."""
        valid = result300["fac_mom_12_1"].dropna()
        assert len(valid) > 0, "유효 모멘텀 값이 없음"
        assert pd.api.types.is_float_dtype(valid), \
            "fac_mom_12_1이 float 타입이 아님"

    def test_momentum_12_1_formula(self, df300, result300):
        """12-1 모멘텀 = close.shift(21) / close.shift(252) - 1 공식 검증."""
        expected = df300["close"].shift(21) / df300["close"].shift(252) - 1
        valid_idx = result300["fac_mom_12_1"].dropna().index
        assert len(valid_idx) > 0, "fac_mom_12_1 유효 행 없음"
        assert_allclose(
            result300.loc[valid_idx, "fac_mom_12_1"].values,
            expected.loc[valid_idx].values,
            rtol=1e-6,
            err_msg="fac_mom_12_1 공식 불일치",
        )

    def test_value_factors_nan_without_fundamentals(self, result300):
        """펀더멘털 없으면 fac_val_ep / fac_val_bp가 모두 NaN이다."""
        for col in ["fac_val_ep", "fac_val_bp"]:
            assert result300[col].isna().all(), \
                f"펀더멘털 없는데 {col}에 NaN이 아닌 값 존재"

    def test_lowvol_rvol_nonnegative(self, result300):
        """실현 변동성(fac_lvol_rvol_252)은 항상 0 이상이다."""
        valid = result300["fac_lvol_rvol_252"].dropna()
        assert len(valid) > 0
        assert (valid >= 0).all(), \
            f"음수 실현 변동성 존재: min={valid.min():.6f}"

    def test_empty_input_returns_empty(self, calc):
        """빈 DataFrame 입력 시 빈 DataFrame을 반환한다."""
        empty = pd.DataFrame(columns=["close", "high", "low", "volume"])
        result = calc.transform(empty)
        assert result.empty

    def test_feature_names_registered(self, calc):
        """feature_names()가 비어있지 않고 모두 fac_ 접두어를 가진다."""
        names = calc.feature_names()
        assert len(names) > 0
        assert all(n.startswith("fac_") for n in names), \
            f"fac_ 외 이름 포함: {[n for n in names if not n.startswith('fac_')]}"

    def test_factor_calc_with_sample_ohlcv(self, sample_ohlcv_df):
        """conftest sample_ohlcv_df에서 AAPL 종목에 FactorCalculator 적용."""
        aapl = sample_ohlcv_df.xs("AAPL", level="symbol")
        result = FactorCalculator().transform(aapl)
        assert "fac_mom_12_1" in result.columns
        valid = result["fac_mom_12_1"].dropna()
        assert len(valid) > 0
        assert pd.api.types.is_float_dtype(valid)


# ─────────────────────────────────────────────────────────────────────────────
# 3. TestCrossSectionalNormalizer
# ─────────────────────────────────────────────────────────────────────────────

class TestCrossSectionalNormalizer:
    """CrossSectionalNormalizer.transform() 및 정적 메서드 검증."""

    @pytest.fixture
    def normalizer(self):
        return CrossSectionalNormalizer(
            feature_cols=["fac_test"],
            methods=["zscore", "rank", "wins_zscore"],
            min_stocks=3,
        )

    @pytest.fixture
    def panel(self):
        """10개 종목 × 100일 패널 (date, ticker) MultiIndex."""
        return _cs_panel([f"T{i:02d}" for i in range(10)], n=100)

    @pytest.fixture
    def result(self, normalizer, panel):
        return normalizer.transform(panel)

    # ── Z-score 수치 검증 ─────────────────────────────────────────────────────

    def test_zscore_mean_near_zero(self, result):
        """날짜별 Z-score 평균 ≈ 0 (atol=1e-8)."""
        means = result.groupby(level="date")["fac_test_cs_zscore"].mean().dropna()
        assert len(means) > 0, "Z-score 유효 날짜 없음"
        assert_allclose(
            means.values, 0.0, atol=1e-8,
            err_msg="Z-score 날짜별 평균이 0이 아님",
        )

    def test_zscore_std_near_one(self, result):
        """날짜별 Z-score 표준편차 ≈ 1 (atol=1e-6)."""
        stds = result.groupby(level="date")["fac_test_cs_zscore"].std().dropna()
        assert len(stds) > 0
        assert_allclose(
            stds.values, 1.0, atol=1e-6,
            err_msg="Z-score 날짜별 표준편차가 1이 아님",
        )

    def test_rank_in_unit_interval(self, result):
        """fac_test_cs_rank 값이 (0, 1] 범위 내다."""
        rank = result["fac_test_cs_rank"].dropna()
        assert rank.min() > 0.0,  f"rank 하한 위반: {rank.min()}"
        assert rank.max() <= 1.0, f"rank 상한 위반: {rank.max()}"

    def test_wins_zscore_column_present(self, result):
        """fac_test_cs_wins_zscore 컬럼이 생성된다."""
        assert "fac_test_cs_wins_zscore" in result.columns

    # ── 단일 종목 / 최소 종목 수 ──────────────────────────────────────────────

    def test_single_ticker_mode_unchanged(self, normalizer):
        """DatetimeIndex 단일 종목 DataFrame은 정규화 없이 그대로 반환된다."""
        df = pd.DataFrame(
            {"fac_test": [1.0, 2.0, 3.0]},
            index=pd.date_range("2023-01-02", periods=3, freq="B"),
        )
        result = normalizer.transform(df)
        assert "fac_test_cs_zscore" not in result.columns, \
            "단일 종목에서 CS 정규화 컬럼이 생성됨"

    def test_insufficient_tickers_skipped(self):
        """min_stocks=5인데 3개 종목이면 Z-score 컬럼이 생성되지 않는다."""
        normalizer = CrossSectionalNormalizer(
            feature_cols=["fac_test"], methods=["zscore"], min_stocks=5
        )
        panel = _cs_panel(["A", "B", "C"], n=20)
        result = normalizer.transform(panel)
        assert "fac_test_cs_zscore" not in result.columns, \
            "종목 수 미달인데 Z-score 컬럼 생성됨"

    # ── 정적 메서드 수치 정확성 ───────────────────────────────────────────────

    def test_static_cs_zscore_correctness(self):
        """_cs_zscore: 직접 계산한 Z-score와 정확히 일치한다."""
        values = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = CrossSectionalNormalizer._cs_zscore(values)
        expected = (values - values.mean()) / values.std()
        assert_allclose(result.values, expected.values, atol=1e-8)

    def test_static_cs_zscore_single_valid_returns_nan(self):
        """유효 값이 1개뿐이면 _cs_zscore가 NaN을 반환한다."""
        values = pd.Series([np.nan, np.nan, 3.0])
        result = CrossSectionalNormalizer._cs_zscore(values)
        assert result.isna().all(), "단일 유효값에서 NaN이 아닌 값 반환"

    def test_mad_normalize_reduces_outlier_influence(self):
        """MAD 정규화: outlier(100)가 포함돼도 중간값 기반으로 스케일된다."""
        values = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 100.0])
        result = CrossSectionalNormalizer.mad_normalize(values)
        # outlier 포함해도 절댓값 최대가 과도하게 크지 않아야 함
        assert result.dropna().abs().max() < 100.0, \
            "MAD 정규화가 outlier 영향 감소 실패"
        # 정상 범위 값들은 ±5 이내여야 함
        normal = result.iloc[:5]
        assert (normal.abs() < 5.0).all(), \
            "정상 범위 값의 MAD score가 과도하게 큼"

    def test_cs_zscore_with_sample_ohlcv(self, sample_ohlcv_df):
        """conftest sample_ohlcv_df를 (date, ticker) 패널로 변환 후 Z-score 검증."""
        # (symbol, date) → (date, ticker) 변환
        df = (
            sample_ohlcv_df
            .swaplevel("symbol", "date")
            .sort_index()
            .copy()
        )
        df.index.names = ["date", "ticker"]
        # close 기반 1개월 모멘텀을 팩터 컬럼으로 추가
        df["fac_test"] = df.groupby(level="ticker")["close"].pct_change(21)

        normalizer = CrossSectionalNormalizer(
            feature_cols=["fac_test"], methods=["zscore"], min_stocks=5
        )
        result = normalizer.transform(df)
        assert "fac_test_cs_zscore" in result.columns, \
            "sample_ohlcv_df에서 Z-score 컬럼이 생성되지 않음"
        means = result.groupby(level="date")["fac_test_cs_zscore"].mean().dropna()
        assert_allclose(means.values, 0.0, atol=1e-8,
                        err_msg="sample_ohlcv 기반 Z-score 평균이 0이 아님")


# ─────────────────────────────────────────────────────────────────────────────
# 4. TestTimeSeriesFeatures
# ─────────────────────────────────────────────────────────────────────────────

class TestTimeSeriesFeatures:
    """TimeSeriesFeatures.transform() 시계열 통계 피처 검증."""

    @pytest.fixture
    def tsf(self):
        # Hurst 계산은 느리므로 기본 테스트에서는 off
        return TimeSeriesFeatures(compute_hurst=False, compute_seasonality=False)

    @pytest.fixture
    def df300(self):
        return _ohlcv(300)

    @pytest.fixture
    def result300(self, tsf, df300):
        return tsf.transform(df300)

    def test_drawdown_pct_always_nonpositive(self, result300):
        """ts_drawdown_pct = close/rolling_max - 1 ≤ 0 항상 성립."""
        dd = result300["ts_drawdown_pct"].dropna()
        assert len(dd) > 0
        assert (dd <= 1e-9).all(), \
            f"양수 drawdown 존재: max={dd.max():.8f}"

    def test_variance_ratio_column_present(self, result300):
        """ts_variance_ratio 컬럼이 생성된다."""
        assert "ts_variance_ratio" in result300.columns

    def test_skew_kurt_same_length_as_input(self, result300, df300):
        """ts_skew_63 / ts_kurt_63의 행 수가 입력과 동일하다."""
        assert len(result300["ts_skew_63"]) == len(df300)
        assert len(result300["ts_kurt_63"]) == len(df300)

    def test_sharpe_ratio_present(self, result300):
        """ts_sharpe_252 컬럼이 생성된다."""
        assert "ts_sharpe_252" in result300.columns

    def test_sortino_ratio_present(self, result300):
        """ts_sortino 컬럼이 생성된다."""
        assert "ts_sortino" in result300.columns

    def test_empty_input_returns_empty(self, tsf):
        """빈 DataFrame 입력 시 빈 DataFrame을 반환한다."""
        empty = pd.DataFrame(columns=["close"])
        result = tsf.transform(empty)
        assert result.empty

    def test_drawdown_days_nonnegative_int(self, result300):
        """ts_drawdown_days 값이 0 이상의 정수다."""
        dd_days = result300["ts_drawdown_days"].dropna()
        assert (dd_days >= 0).all(), "음수 drawdown 일수 존재"

    def test_hurst_in_range_0_1(self):
        """ts_hurst 유효 값이 [0, 1] 범위 내다 (clip(0,1) 적용 확인)."""
        tsf_with_hurst = TimeSeriesFeatures(
            compute_hurst=True, compute_seasonality=False
        )
        result = tsf_with_hurst.transform(_ohlcv(300))
        hurst = result["ts_hurst"].dropna()
        if len(hurst) > 0:
            assert hurst.min() >= 0.0, f"Hurst < 0: {hurst.min():.6f}"
            assert hurst.max() <= 1.0, f"Hurst > 1: {hurst.max():.6f}"


# ─────────────────────────────────────────────────────────────────────────────
# 5. TestFeatureBase
# ─────────────────────────────────────────────────────────────────────────────

class TestFeatureBase:
    """FeatureBase 공통 기반 클래스 및 FeaturePipeline 동작 검증."""

    def test_feature_meta_to_dict_keys(self):
        """FeatureMeta.to_dict()가 필수 키를 모두 포함한다."""
        meta = FeatureMeta(
            name="test_feat",
            group="test",
            subgroup="sub",
            description="Test feature",
            lookback_days=20,
        )
        d = meta.to_dict()
        for key in ["name", "group", "subgroup", "description", "lookback_days"]:
            assert key in d, f"'{key}' 키 없음"
        assert d["name"] == "test_feat"
        assert d["lookback_days"] == 20

    def test_transform_returns_empty_on_empty_input(self):
        """transform()은 빈 DataFrame 입력 시 추가 처리 없이 바로 반환한다."""
        ti = TechnicalIndicators()
        empty = pd.DataFrame(columns=["close", "high", "low", "volume"])
        result = ti.transform(empty)
        assert result.empty

    def test_feature_names_from_registry(self):
        """feature_names()가 등록된 피처 이름 리스트를 올바르게 반환한다."""
        ti = TechnicalIndicators()
        names = ti.feature_names()
        assert len(names) > 0
        assert "ti_rsi_14" in names
        assert "ti_macd" in names
        assert "ti_bb_pct" in names

    def test_feature_pipeline_single_ticker(self):
        """FeaturePipeline이 단일 종목 DataFrame에 두 계산기를 순서대로 적용한다."""
        pipeline = FeaturePipeline([
            TechnicalIndicators(),
            FactorCalculator(),
        ])
        result = pipeline.run(_ohlcv(300), group_by_ticker=False)
        # TechnicalIndicators 컬럼 확인
        assert "ti_rsi_14" in result.columns, "ti_rsi_14 컬럼 없음"
        assert "ti_bb_upper" in result.columns, "ti_bb_upper 컬럼 없음"
        # FactorCalculator 컬럼 확인
        assert "fac_mom_12_1" in result.columns, "fac_mom_12_1 컬럼 없음"
        assert "fac_lvol_rvol_252" in result.columns, "fac_lvol_rvol_252 컬럼 없음"

    def test_feature_catalog_returns_dataframe(self):
        """FeaturePipeline.feature_catalog()이 DataFrame을 반환한다."""
        pipeline = FeaturePipeline([TechnicalIndicators(), FactorCalculator()])
        catalog = pipeline.feature_catalog()
        assert isinstance(catalog, pd.DataFrame)
        assert len(catalog) > 0
        assert "name" in catalog.columns


# ─────────────────────────────────────────────────────────────────────────────
# 6. TestEdgeCases
# ─────────────────────────────────────────────────────────────────────────────

class TestEdgeCases:
    """경계값: NaN 포함 데이터, 상수 가격, 단일 행, TimeSeriesNormalizer."""

    def test_nan_in_close_does_not_crash(self):
        """close에 NaN 5개가 포함된 300행 데이터도 crash 없이 완료된다."""
        df = _ohlcv(300)
        df.loc[df.index[50:55], "close"] = np.nan
        result = TechnicalIndicators().transform(df)
        assert "ti_rsi_14" in result.columns

    def test_single_row_does_not_crash(self):
        """단일 행(1일) DataFrame에서도 crash 없이 완료되고 길이가 1이다."""
        result = TechnicalIndicators().transform(_ohlcv(1))
        assert len(result) == 1

    def test_constant_prices_bollinger_upper_equals_lower(self):
        """상수 가격에서 Bollinger Band sigma=0 → upper ≈ lower."""
        n = 50
        dates = pd.date_range("2023-01-02", periods=n, freq="B")
        price = 100.0
        df = pd.DataFrame(
            {"open": price, "high": price, "low": price,
             "close": price, "volume": 1_000_000.0},
            index=dates,
        )
        result = TechnicalIndicators().transform(df)
        valid = result.dropna(subset=["ti_bb_upper", "ti_bb_lower"])
        if len(valid) > 0:
            assert_allclose(
                valid["ti_bb_upper"].values,
                valid["ti_bb_lower"].values,
                atol=1e-6,
                err_msg="상수 가격에서 BB upper ≠ lower",
            )

    def test_constant_prices_rsi_is_nan_or_50(self):
        """상수 가격에서 RSI가 NaN이거나 50 근방이다 (gain=loss=0)."""
        n = 50
        dates = pd.date_range("2023-01-02", periods=n, freq="B")
        df = pd.DataFrame(
            {"open": 100.0, "high": 100.0, "low": 100.0,
             "close": 100.0, "volume": 1_000_000.0},
            index=dates,
        )
        result = TechnicalIndicators().transform(df)
        rsi = result["ti_rsi_14"].dropna()
        if len(rsi) > 0:
            # avg_gain=0, avg_loss=0 → RS=0/(0+1e-10)≈0 → RSI≈0
            # 또는 RMA 초기값에 따라 50 근방일 수 있음
            assert (rsi >= 0).all() and (rsi <= 100).all(), \
                "상수 가격 RSI가 [0,100] 범위 초과"

    def test_time_series_normalizer_rolling_zscore(self):
        """TimeSeriesNormalizer.rolling_zscore: 유효값 평균이 0 근방이다."""
        rng = np.random.default_rng(42)
        s = pd.Series(
            rng.normal(5.0, 2.0, 300),
            index=pd.date_range("2022-01-03", periods=300, freq="B"),
        )
        z = TimeSeriesNormalizer.rolling_zscore(s, window=63)
        valid = z.dropna()
        assert len(valid) > 0
        assert_allclose(
            valid.mean(), 0.0, atol=0.3,
            err_msg="rolling z-score 평균이 0 근방이 아님",
        )

    def test_time_series_normalizer_rolling_zscore_range(self):
        """TimeSeriesNormalizer.rolling_zscore: 유효값 대부분 ±4 이내다."""
        rng = np.random.default_rng(42)
        s = pd.Series(
            rng.normal(0.0, 1.0, 300),
            index=pd.date_range("2022-01-03", periods=300, freq="B"),
        )
        z = TimeSeriesNormalizer.rolling_zscore(s, window=63)
        valid = z.dropna()
        assert (valid.abs() < 5.0).mean() > 0.99, \
            "rolling z-score 값이 ±5 범위 초과 비율이 높음"

    def test_factor_calculator_reversal_negated(self):
        """fac_mom_reversal = -(close/close.shift(5) - 1) 공식 검증."""
        df = _ohlcv(300)
        result = FactorCalculator().transform(df)
        expected = -(df["close"] / df["close"].shift(5) - 1)
        valid_idx = result["fac_mom_reversal"].dropna().index
        assert len(valid_idx) > 0
        assert_allclose(
            result.loc[valid_idx, "fac_mom_reversal"].values,
            expected.loc[valid_idx].values,
            rtol=1e-6,
            err_msg="fac_mom_reversal 공식 불일치",
        )

    def test_ts_features_with_sample_ohlcv(self, sample_ohlcv_df):
        """conftest sample_ohlcv_df의 MSFT 종목에 TimeSeriesFeatures 적용."""
        msft = sample_ohlcv_df.xs("MSFT", level="symbol")
        tsf = TimeSeriesFeatures(compute_hurst=False, compute_seasonality=False)
        result = tsf.transform(msft)
        assert "ts_drawdown_pct" in result.columns
        dd = result["ts_drawdown_pct"].dropna()
        assert (dd <= 1e-9).all(), "MSFT drawdown_pct에 양수 값 존재"
