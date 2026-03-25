"""
strategies/ml_based/lgbm_predictor.py

LightGBM 수익률 예측 전략
- 멀티 호라이즌 예측 (1D, 5D, 21D)
- Purged K-Fold 교차검증 (룩어헤드 바이어스 방지)
- SHAP 기반 피처 중요도 & 설명가능성
- Walk-Forward 재학습 스케줄
- 확률적 예측 → 신뢰도 자동 계산
"""


from __future__ import annotations
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import logging
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import RobustScaler

warnings.filterwarnings("ignore")

try:
    import lightgbm as lgb
    LGB_AVAILABLE = True
except ImportError:
    LGB_AVAILABLE = False
    lgb = None

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    shap = None

from strategies.base_strategy import (
    BaseStrategy,
    Direction,
    MarketRegime,
    PortfolioSignal,
    PositionSizingMixin,
    Signal,
    SignalSmoothingMixin,
    StrategyType,
)

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Purged K-Fold (시계열 룩어헤드 방지)
# ──────────────────────────────────────────────

class PurgedKFold:
    """
    금융 시계열용 Purged K-Fold 교차검증
    - 훈련/검증 사이 embargo 기간 설정 (룩어헤드 바이어스 제거)
    - López de Prado (2018) "Advances in Financial ML" 기반
    """

    def __init__(
        self,
        n_splits:    int = 5,
        embargo_pct: float = 0.02,   # 전체 데이터의 2%를 embargo
    ) -> None:
        self.n_splits    = n_splits
        self.embargo_pct = embargo_pct

    def split(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
    ):
        """
        Purged train/test 인덱스 생성

        Yields
        ------
        (train_idx, test_idx)
        """
        n         = len(X)
        fold_size = n // self.n_splits
        embargo   = int(n * self.embargo_pct)

        for fold in range(self.n_splits):
            test_start = fold * fold_size
            test_end   = test_start + fold_size if fold < self.n_splits - 1 else n

            # Embargo: test 직전 구간 훈련에서 제외
            purge_start = max(0, test_start - embargo)
            # 훈련: test 이전 (embargo 제외) + test 이후
            train_before = list(range(0, purge_start))
            train_after  = list(range(test_end, n))
            train_idx    = train_before + train_after
            test_idx     = list(range(test_start, test_end))

            if len(train_idx) < 30 or len(test_idx) < 5:
                continue

            yield np.array(train_idx), np.array(test_idx)


# ──────────────────────────────────────────────
# 피처 엔지니어링 (ML 입력용)
# ──────────────────────────────────────────────

class MLFeatureBuilder:
    """
    feature_engineering 모듈 출력을 ML 입력으로 변환
    - 시계열 래깅
    - 수익률 / 변화율 변환
    - 상호작용 피처
    - 결측치 처리
    """

    # 기술적 지표 피처 (feature_engineering 출력 컬럼명 기준)
    PRICE_FEATURES = [
        "close", "open", "high", "low", "volume",
        "adj_close",
    ]
    RETURN_FEATURES = [
        "returns", "log_returns",
        "returns_5d", "returns_21d", "returns_63d",
    ]
    TECHNICAL_FEATURES = [
        "rsi_14", "macd", "macd_signal", "macd_hist",
        "bb_upper", "bb_lower", "bb_width", "bb_pct",
        "atr_14", "adx_14", "cci_20",
        "sma_20", "sma_50", "sma_200",
        "ema_12", "ema_26",
        "volume_ratio", "obv",
    ]
    FACTOR_FEATURES = [
        "momentum_1m", "momentum_3m", "momentum_6m", "momentum_12m",
        "volatility_21d", "volatility_63d",
        "beta_252d", "alpha_252d",
        "roe", "roa", "book_to_price", "earnings_yield",
        "debt_to_equity", "current_ratio",
    ]
    MACRO_FEATURES = [
        "vix", "yield_spread", "credit_spread",
        "market_returns", "risk_free_rate",
    ]

    def __init__(
        self,
        lag_periods:       List[int] = [1, 2, 3, 5, 10, 21],
        use_interactions:  bool      = True,
        scale:             bool      = True,
    ) -> None:
        self.lag_periods      = lag_periods
        self.use_interactions = use_interactions
        self.scale            = scale
        self._scaler          = RobustScaler() if scale else None
        self._feature_cols:   List[str] = []

    def build_features(
        self,
        features: pd.DataFrame,
        target_col: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, List[str]]:
        """
        ML 입력 피처 행렬 구성

        Parameters
        ----------
        features   : feature_engineering 출력 DataFrame
        target_col : 타겟 컬럼명 (제외용)

        Returns
        -------
        (X, feature_names)
        """
        df = features.copy()

        # ── 사용 가능한 컬럼 선별 ────────────
        available = [
            c for c in (
                self.RETURN_FEATURES +
                self.TECHNICAL_FEATURES +
                self.FACTOR_FEATURES +
                self.MACRO_FEATURES
            )
            if c in df.columns and c != target_col
        ]

        if not available:
            # 폴백: 수치형 컬럼 전체 사용
            available = [
                c for c in df.select_dtypes(include=[np.number]).columns
                if c != target_col and "target" not in c.lower()
            ]

        df_feat = df[available].copy()

        # ── 래그 피처 생성 ────────────────────
        lag_cols = []
        for col in available[:15]:  # 상위 15개 컬럼만 래깅 (차원 폭발 방지)
            for lag in self.lag_periods:
                lag_col = f"{col}_lag{lag}"
                df_feat[lag_col] = df_feat[col].shift(lag)
                lag_cols.append(lag_col)

        # ── 롤링 통계 피처 ────────────────────
        if "returns" in df.columns:
            for w in [5, 21, 63]:
                df_feat[f"ret_mean_{w}"] = df["returns"].rolling(w).mean()
                df_feat[f"ret_std_{w}"]  = df["returns"].rolling(w).std()
                df_feat[f"ret_skew_{w}"] = df["returns"].rolling(w).skew()

        # ── 상호작용 피처 (선택) ─────────────
        if self.use_interactions:
            if "momentum_1m" in df.columns and "volatility_21d" in df.columns:
                df_feat["mom_vol_ratio"] = df["momentum_1m"] / (df["volatility_21d"] + 1e-8)
            if "rsi_14" in df.columns and "volume_ratio" in df.columns:
                df_feat["rsi_vol_interact"] = df["rsi_14"] * df["volume_ratio"]

        # ── 결측치 처리 ───────────────────────
        df_feat = df_feat.ffill().bfill()
        df_feat = df_feat.replace([np.inf, -np.inf], np.nan)
        df_feat = df_feat.fillna(0)

        feature_names = [c for c in df_feat.columns]
        self._feature_cols = feature_names

        return df_feat, feature_names

    def build_target(
        self,
        prices:     pd.Series,
        horizon:    int   = 5,
        method:     str   = "return",   # 'return' | 'sign' | 'quantile'
        n_quantiles: int  = 3,
    ) -> pd.Series:
        """
        예측 타겟 생성

        Parameters
        ----------
        prices    : 가격 시계열
        horizon   : 예측 호라이즌 (거래일)
        method    : 타겟 유형
        n_quantiles: 'quantile' 방식일 때 분위 수

        Returns
        -------
        pd.Series : 타겟 값
        """
        fwd_ret = prices.pct_change(horizon).shift(-horizon)

        if method == "return":
            return fwd_ret
        elif method == "sign":
            return np.sign(fwd_ret)
        elif method == "quantile":
            return pd.qcut(
                fwd_ret.dropna(), q=n_quantiles, labels=False, duplicates="drop"
            ).reindex(fwd_ret.index)
        else:
            raise ValueError(f"알 수 없는 method: {method}")

    def fit_scaler(self, X: pd.DataFrame) -> "MLFeatureBuilder":
        if self._scaler is not None:
            self._scaler.fit(X.values)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if self._scaler is not None:
            return self._scaler.transform(X.values)
        return X.values


# ──────────────────────────────────────────────
# LightGBM 모델 래퍼
# ──────────────────────────────────────────────

@dataclass
class ModelResult:
    """단일 호라이즌 모델 학습 결과"""
    horizon:        int
    model:          Any                       # lgb.Booster
    feature_names:  List[str]
    val_scores:     List[float]               # Purged CV 검증 점수
    oos_ic:         float                     # Out-of-sample IC
    feature_importance: Dict[str, float]
    threshold_up:   float = 0.0               # 매수 임계값
    threshold_dn:   float = 0.0               # 매도 임계값


class LGBMModel:
    """LightGBM 단일 모델 래퍼"""

    DEFAULT_PARAMS = {
        "objective":        "regression",
        "metric":           "rmse",
        "boosting_type":    "gbdt",
        # 과적합 방지: num_leaves 31→16, min_child_samples 20→50으로 강화
        "num_leaves":       16,
        "learning_rate":    0.03,
        "feature_fraction": 0.6,
        "bagging_fraction": 0.6,
        "bagging_freq":     5,
        "min_child_samples": 50,
        # L1/L2 정규화 강화 (0.1→1.0)
        "lambda_l1":        1.0,
        "lambda_l2":        1.0,
        # 최대 깊이 제한 (과적합 방지)
        "max_depth":        4,
        "verbose":          -1,
        "n_jobs":           -1,
    }

    def __init__(
        self,
        params:     Optional[Dict[str, Any]] = None,
        n_estimators: int = 200,
        early_stopping: int = 30,
    ) -> None:
        if not LGB_AVAILABLE:
            raise ImportError("lightgbm을 설치하세요: pip install lightgbm")
        self.params          = {**self.DEFAULT_PARAMS, **(params or {})}
        self.n_estimators    = n_estimators
        self.early_stopping  = early_stopping
        self._booster        = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val:   Optional[np.ndarray] = None,
        y_val:   Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None,
    ) -> "LGBMModel":
        train_data = lgb.Dataset(X_train, label=y_train, feature_name=feature_names)
        callbacks  = [lgb.log_evaluation(period=-1)]

        if X_val is not None and y_val is not None:
            val_data  = lgb.Dataset(X_val, label=y_val, reference=train_data)
            callbacks.append(lgb.early_stopping(self.early_stopping, verbose=False))
            self._booster = lgb.train(
                self.params,
                train_data,
                num_boost_round=self.n_estimators,
                valid_sets=[val_data],
                callbacks=callbacks,
            )
        else:
            self._booster = lgb.train(
                self.params,
                train_data,
                num_boost_round=self.n_estimators,
                callbacks=callbacks,
            )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self._booster is None:
            raise RuntimeError("fit()을 먼저 호출하세요.")
        return self._booster.predict(X)

    def feature_importance(self, importance_type: str = "gain") -> np.ndarray:
        if self._booster is None:
            return np.array([])
        return self._booster.feature_importance(importance_type=importance_type)


# ──────────────────────────────────────────────
# 메인 전략 클래스
# ──────────────────────────────────────────────

class LGBMPredictorStrategy(BaseStrategy, SignalSmoothingMixin, PositionSizingMixin):
    """
    LightGBM 수익률 예측 전략

    동작 흐름
    ---------
    1. MLFeatureBuilder로 feature_engineering 출력 → ML 입력 변환
    2. PurgedKFold로 시계열 안전한 교차검증
    3. 멀티 호라이즌 (1D/5D/21D) 모델 독립 학습
    4. 예측값 → 호라이즌 가중 앙상블 → 최종 신호
    5. SHAP 값 기반 신뢰도 계산
    6. Walk-Forward 재학습 스케줄

    입력 DataFrame 컬럼
    --------------------
    필수  : 'close'
    권장  : feature_engineering 모듈 전체 출력
    형식  : 단일 DatetimeIndex (종목별 별도 호출) 또는 MultiIndex
    """

    STRATEGY_TYPE    = StrategyType.ML_BASED
    REQUIRED_COLUMNS = ["close"]
    MIN_HISTORY      = 504   # 최소 2년 (학습 + 검증)

    DEFAULT_PARAMS: Dict[str, Any] = {
        # 예측 호라이즌 (거래일) — 1D 제거: 슬리피지 대비 수익성 없음
        "horizons":          [5, 21],
        # 호라이즌 가중치 (예측 신호 결합용)
        "horizon_weights":   [0.40, 0.60],
        # 타겟 유형
        "target_method":     "return",   # 'return' | 'sign' | 'quantile'
        # 학습/검증 분할
        "train_ratio":       0.70,
        "purged_folds":      5,
        "embargo_pct":       0.02,
        # LightGBM 하이퍼파라미터 — 과적합 방지 강화
        "lgbm_params": {
            "num_leaves":       16,      # 복잡도 축소 (31→16)
            "learning_rate":    0.02,
            "n_estimators":     300,     # early_stopping이 있으므로 상향
            "feature_fraction": 0.6,    # 피처 샘플링 강화 (0.7→0.6)
            "bagging_fraction": 0.6,
            "bagging_freq":     5,
            "min_child_samples": 50,    # 리프 최소 샘플 수 강화 (default→50)
            "lambda_l1":        1.0,    # L1 정규화 강화
            "lambda_l2":        1.0,    # L2 정규화 강화
            "max_depth":        4,      # 최대 깊이 제한
        },
        # 피처 빌더
        "lag_periods":       [1, 2, 3, 5, 10, 21],
        "use_interactions":  True,
        # Walk-Forward 재학습 — 빈도 절반으로 감소 (과적합 방지)
        "refit_interval":    126,        # 거래일 (약 반년)
        "min_train_size":    504,        # 최소 2년 데이터 확보
        # 신호 생성 — 낮은 신뢰도 신호 필터링으로 거래 빈도 대폭 감소
        "signal_threshold":  0.3,        # 절댓값 이하 FLAT
        "vol_target":        0.08,       # 보수적 변동성 타겟 (기존 0.12)
        # SHAP 분석
        "compute_shap":      False,      # 느릴 수 있으므로 기본 비활성
        # 스무딩 강화
        "smooth_span":       5,
    }

    def __init__(
        self,
        name:     str                      = "lgbm_predictor",
        universe: Optional[List[str]]      = None,
        params:   Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        merged = {**self.DEFAULT_PARAMS, **(params or {})}
        # lgbm_params를 DEFAULT에서 병합
        if params and "lgbm_params" in params:
            merged["lgbm_params"] = {
                **self.DEFAULT_PARAMS["lgbm_params"],
                **params["lgbm_params"],
            }
        super().__init__(name=name, universe=universe or [], params=merged, **kwargs)

        self.horizons         = self.params["horizons"]
        self.horizon_weights  = self.params["horizon_weights"]
        self.target_method    = self.params["target_method"]
        self.train_ratio      = self.params["train_ratio"]
        self.refit_interval   = self.params["refit_interval"]
        self.min_train_size   = self.params["min_train_size"]
        self.vol_target       = self.params["vol_target"]
        self.compute_shap     = self.params["compute_shap"]
        self.smooth_span      = self.params["smooth_span"]

        # 모듈 초기화
        self.feature_builder = MLFeatureBuilder(
            lag_periods=self.params["lag_periods"],
            use_interactions=self.params["use_interactions"],
        )
        self.cv = PurgedKFold(
            n_splits=self.params["purged_folds"],
            embargo_pct=self.params["embargo_pct"],
        )

        # 모델 저장소 {ticker: {horizon: ModelResult}}
        self._models:         Dict[str, Dict[int, ModelResult]] = {}
        self._shap_values:    Dict[str, np.ndarray]             = {}
        self._last_preds:     Dict[str, Dict[int, float]]       = {}
        self._days_since_fit: Dict[str, int]                    = {}
        self._fit_history:    Dict[str, List[Dict]]             = {}

    # ══════════════════════════════════════════
    # 학습
    # ══════════════════════════════════════════

    def fit(
        self,
        features: pd.DataFrame,
        ticker:   str = "__all__",
        **kwargs: Any,
    ) -> "LGBMPredictorStrategy":
        """
        단일 종목 또는 전체 유니버스 모델 학습

        Parameters
        ----------
        features : feature_engineering 출력 DataFrame
        ticker   : 종목 코드 ('__all__'이면 유니버스 전체)
        """
        if not LGB_AVAILABLE:
            self.logger.error("lightgbm 미설치 - pip install lightgbm")
            return self

        if ticker == "__all__":
            tickers = self.universe
            if not tickers:
                self.logger.warning("[%s] fit('__all__') 호출됐으나 universe가 비어있음", self.name)
                return self
            features_dict = self._extract_ticker_features(features, tickers)
            for tk, feat_df in features_dict.items():
                self._fit_single(feat_df, tk)
        else:
            feat_df = self._get_ticker_features(features, ticker)
            if feat_df is not None:
                self._fit_single(feat_df, ticker)

        self._is_fitted = True
        return self

    def _fit_single(
        self,
        features: pd.DataFrame,
        ticker:   str,
    ) -> None:
        """단일 종목 멀티 호라이즌 모델 학습"""
        self.logger.info("[%s] 학습 시작: %s (%d rows)", self.name, ticker, len(features))

        if len(features) < self.min_train_size:
            self.logger.warning("[%s] 데이터 부족: %s (%d < %d)", self.name, ticker, len(features), self.min_train_size)
            return

        price_col  = "adj_close" if "adj_close" in features.columns else "close"
        prices     = features[price_col].dropna()

        # ── 피처 행렬 구성 ────────────────────
        X_df, feat_names = self.feature_builder.build_features(features)

        self._models[ticker]         = {}
        self._days_since_fit[ticker] = 0

        for horizon in self.horizons:
            y = self.feature_builder.build_target(prices, horizon, self.target_method)

            # 유효 인덱스 (X와 y 모두 유효한 구간)
            valid_idx = X_df.index.intersection(y.dropna().index)
            if len(valid_idx) < self.min_train_size:
                continue

            X_valid = X_df.loc[valid_idx]
            y_valid = y.loc[valid_idx]

            # 스케일러 학습
            train_end   = int(len(X_valid) * self.train_ratio)
            X_train_raw = X_valid.iloc[:train_end]
            self.feature_builder.fit_scaler(X_train_raw)
            X_scaled    = self.feature_builder.transform(X_valid)
            y_arr       = y_valid.values.astype(np.float32)

            # ── Purged K-Fold CV ───────────────
            val_scores: List[float] = []
            oof_preds = np.full(len(y_arr), np.nan)

            for train_idx, val_idx in self.cv.split(X_valid):
                if len(train_idx) < 30:
                    continue
                model_cv = LGBMModel(
                    params={
                        **self.DEFAULT_PARAMS["lgbm_params"],
                        **self.params.get("lgbm_params", {}),
                    },
                    n_estimators=self.params["lgbm_params"].get("n_estimators", 200),
                    early_stopping=20,
                )
                try:
                    model_cv.fit(
                        X_scaled[train_idx], y_arr[train_idx],
                        X_scaled[val_idx],   y_arr[val_idx],
                        feature_names=feat_names,
                    )
                    val_pred = model_cv.predict(X_scaled[val_idx])
                    oof_preds[val_idx] = val_pred

                    # IC 계산
                    ic, _ = stats_spearmanr(y_arr[val_idx], val_pred)
                    if not np.isnan(ic):
                        val_scores.append(float(ic))
                except Exception as e:
                    self.logger.debug("[%s] CV fold 실패 (%s): %s", self.name, ticker, e)

            # ── 전체 데이터 최종 모델 학습 ────────
            final_model = LGBMModel(
                params={**self.DEFAULT_PARAMS["lgbm_params"],
                        **self.params.get("lgbm_params", {})},
                n_estimators=self.params["lgbm_params"].get("n_estimators", 200),
            )
            try:
                final_model.fit(
                    X_scaled, y_arr,
                    feature_names=feat_names,
                )
            except Exception as e:
                self.logger.error("[%s] 최종 모델 학습 실패 (%s, h=%d): %s", self.name, ticker, horizon, e)
                continue

            # ── OOS IC ───────────────────────────
            valid_oof  = ~np.isnan(oof_preds)
            oos_ic     = 0.0
            if valid_oof.sum() > 10:
                ic, _  = stats_spearmanr(y_arr[valid_oof], oof_preds[valid_oof])
                oos_ic = float(ic) if not np.isnan(ic) else 0.0

            # ── 피처 중요도 ───────────────────────
            imp_vals = final_model.feature_importance("gain")
            imp_dict = {
                feat_names[i]: float(imp_vals[i])
                for i in range(min(len(feat_names), len(imp_vals)))
            } if len(imp_vals) > 0 else {}

            # ── 임계값 계산 ───────────────────────
            oof_clean = oof_preds[valid_oof]
            thresh_up = float(np.percentile(oof_clean, 70)) if len(oof_clean) > 10 else 0.0
            thresh_dn = float(np.percentile(oof_clean, 30)) if len(oof_clean) > 10 else 0.0

            self._models[ticker][horizon] = ModelResult(
                horizon=horizon,
                model=final_model,
                feature_names=feat_names,
                val_scores=val_scores,
                oos_ic=oos_ic,
                feature_importance=imp_dict,
                threshold_up=thresh_up,
                threshold_dn=thresh_dn,
            )

            mean_ic = float(np.mean(val_scores)) if val_scores else 0.0
            self.logger.info(
                "[%s] 학습 완료 (%s, h=%dd) | CV IC=%.3f | OOS IC=%.3f",
                self.name, ticker, horizon, mean_ic, oos_ic,
            )

        # 학습 이력 기록
        self._fit_history.setdefault(ticker, []).append({
            "timestamp":  pd.Timestamp.utcnow().isoformat(),
            "n_rows":     len(features),
            "horizons":   self.horizons,
        })

    # ══════════════════════════════════════════
    # 예측 & 신호 생성
    # ══════════════════════════════════════════

    def _predict_ticker(
        self,
        features: pd.DataFrame,
        ticker:   str,
    ) -> Dict[int, float]:
        """단일 종목 멀티 호라이즌 예측"""
        if ticker not in self._models or not self._models[ticker]:
            return {}

        X_df, _ = self.feature_builder.build_features(features)
        X_last  = X_df.iloc[[-1]]   # 최신 행만

        try:
            X_scaled = self.feature_builder.transform(X_last)
        except Exception:
            return {}

        preds: Dict[int, float] = {}
        for horizon, model_result in self._models[ticker].items():
            try:
                pred = float(model_result.model.predict(X_scaled)[0])
                preds[horizon] = pred
            except Exception as e:
                self.logger.debug("[%s] 예측 실패 (%s, h=%d): %s", self.name, ticker, horizon, e)

        self._last_preds[ticker] = preds
        return preds

    def _preds_to_signal(
        self,
        preds:    Dict[int, float],
        ticker:   str,
    ) -> Signal:
        """멀티 호라이즌 예측 → 단일 신호"""
        if not preds:
            return self._flat_signal("no_predictions")

        # 가중 평균 예측
        weights   = {h: w for h, w in zip(self.horizons, self.horizon_weights)}
        total_w   = 0.0
        weighted  = 0.0

        for horizon, pred in preds.items():
            w       = weights.get(horizon, 1.0 / len(self.horizons))
            weighted += pred * w
            total_w  += w

        if total_w == 0:
            return self._flat_signal("zero_weights")

        combined_pred = weighted / total_w

        # 신호 정규화 — 기준 수익률 3%로 상향 (신호 민감도 완화)
        raw_signal  = float(np.clip(combined_pred / 0.03, -1.0, 1.0))  # 3% 수익률 기준

        # 신뢰도: OOS IC 평균 + 호라이즌 일관성
        oos_ics    = []
        thresholds = []
        for horizon, pred in preds.items():
            mr = self._models.get(ticker, {}).get(horizon)
            if mr:
                oos_ics.append(mr.oos_ic)
                if pred > mr.threshold_up:
                    thresholds.append(1)
                elif pred < mr.threshold_dn:
                    thresholds.append(-1)
                else:
                    thresholds.append(0)

        mean_ic        = float(np.mean(oos_ics)) if oos_ics else 0.0
        consistency    = abs(np.mean(thresholds)) if thresholds else 0.0

        # OOS IC가 음수이면 모델 예측력 없음 → FLAT
        if mean_ic <= 0:
            return self._flat_signal("negative_oos_ic")

        # 신호 임계값 미만 → FLAT (과도한 소신호 거래 방지)
        sig_threshold = float(self.params.get("signal_threshold", 0.3))
        if abs(raw_signal) < sig_threshold:
            return self._flat_signal("below_signal_threshold")

        # 호라이즌 방향 일관성 요구: 두 호라이즌이 반대 방향이면 신뢰도 낮춤
        if len(thresholds) >= 2 and sum(thresholds) == 0:
            return self._flat_signal("horizon_conflict")

        confidence     = float(np.clip(
            0.3 + 0.4 * max(mean_ic, 0) + 0.3 * consistency, 0.0, 1.0
        ))

        direction = self._signal_to_direction(raw_signal)

        return Signal(
            signal=raw_signal,
            confidence=self._clip_confidence(confidence),
            direction=direction,
            metadata={
                "combined_pred": round(combined_pred, 6),
                "raw_signal":    round(raw_signal, 4),
                "mean_oos_ic":   round(mean_ic, 4),
                "consistency":   round(consistency, 4),
                **{f"pred_h{h}": round(v, 6) for h, v in preds.items()},
            },
        )

    # ══════════════════════════════════════════
    # BaseStrategy 구현
    # ══════════════════════════════════════════

    def generate_signal(
        self,
        features: pd.DataFrame,
        ticker:   str,
        **kwargs: Any,
    ) -> Signal:
        """단일 종목 LightGBM 신호"""
        self.validate_features(features)

        if not self._is_fitted or ticker not in self._models:
            # 자동 학습 시도
            if len(features) >= self.min_train_size:
                self.logger.info("[%s] 자동 학습 시작: %s", self.name, ticker)
                self._fit_single(features, ticker)
            else:
                return self._flat_signal("not_fitted_insufficient_data")

        # 재학습 체크
        days = self._days_since_fit.get(ticker, 0)
        if days >= self.refit_interval and len(features) >= self.min_train_size:
            self.logger.info("[%s] Walk-Forward 재학습: %s", self.name, ticker)
            self._fit_single(features, ticker)

        self._days_since_fit[ticker] = self._days_since_fit.get(ticker, 0) + 1

        # 예측
        preds = self._predict_ticker(features, ticker)
        sig   = self._preds_to_signal(preds, ticker)

        # 변동성 스케일링
        price_col = "adj_close" if "adj_close" in features.columns else "close"
        if price_col in features.columns:
            returns = features[price_col].pct_change().dropna()
            rv      = self._realised_vol(returns, 21)
            rv_val  = float(rv.iloc[-1]) if not rv.empty and not np.isnan(rv.iloc[-1]) else 0.15
        else:
            rv_val  = 0.15

        sized = self.volatility_scaled_size(sig.signal, max(rv_val, 0.005), self.vol_target)

        return Signal(
            signal=self._normalise_signal(sized),
            confidence=sig.confidence,
            direction=sig.direction,
            metadata={**sig.metadata, "realised_vol": round(rv_val, 4)},
        )

    def generate_portfolio_signals(
        self,
        features:  pd.DataFrame,
        universe:  Optional[List[str]] = None,
        **kwargs:  Any,
    ) -> PortfolioSignal:
        """포트폴리오 수준 LightGBM 신호"""
        tickers = universe or self.universe
        if not tickers:
            raise ValueError("universe가 비어있습니다.")

        if not self._is_fitted:
            self.logger.info("[%s] 포트폴리오 일괄 학습 시작...", self.name)
            self.fit(features, ticker="__all__")

        features_dict = self._extract_ticker_features(features, tickers)
        signals: Dict[str, Signal] = {}

        for ticker in tickers:
            feat_df = features_dict.get(ticker)
            if feat_df is None:
                signals[ticker] = self._flat_signal("no_features")
                continue
            try:
                signals[ticker] = self.generate_signal(feat_df, ticker)
            except Exception as e:
                self.logger.error("[%s] 신호 생성 실패 (%s): %s", self.name, ticker, e)
                signals[ticker] = self._flat_signal(str(e))

        n_long  = sum(1 for s in signals.values() if s.direction == Direction.LONG)
        n_short = sum(1 for s in signals.values() if s.direction == Direction.SHORT)

        return PortfolioSignal(
            signals=signals,
            strategy_name=self.name,
            metadata={
                "n_long":       n_long,
                "n_short":      n_short,
                "n_fitted":     len(self._models),
                "horizons":     self.horizons,
                "refit_interval": self.refit_interval,
            },
        )

    # ══════════════════════════════════════════
    # SHAP 분석
    # ══════════════════════════════════════════

    def compute_shap(
        self,
        features: pd.DataFrame,
        ticker:   str,
        horizon:  int = 5,
        n_samples: int = 100,
    ) -> Optional[pd.DataFrame]:
        """
        SHAP 값 계산 (피처 기여도 분석)

        Returns
        -------
        DataFrame : feature → shap_value (최신 예측 기준)
        """
        if not SHAP_AVAILABLE:
            self.logger.warning("shap 미설치 - pip install shap")
            return None

        if ticker not in self._models or horizon not in self._models[ticker]:
            return None

        model_result = self._models[ticker][horizon]
        X_df, _      = self.feature_builder.build_features(features)
        X_sample     = X_df.iloc[-min(n_samples, len(X_df)):]
        X_scaled     = self.feature_builder.transform(X_sample)

        try:
            explainer   = shap.TreeExplainer(model_result.model._booster)
            shap_vals   = explainer.shap_values(X_scaled)
            last_shap   = shap_vals[-1]
            return pd.Series(
                last_shap,
                index=model_result.feature_names[:len(last_shap)],
                name=f"shap_{ticker}_h{horizon}",
            ).sort_values(key=abs, ascending=False).to_frame()
        except Exception as e:
            self.logger.warning("[%s] SHAP 계산 실패: %s", self.name, e)
            return None

    # ══════════════════════════════════════════
    # 모델 분석 유틸리티
    # ══════════════════════════════════════════

    def get_model_summary(self) -> pd.DataFrame:
        """전체 모델 성능 요약"""
        rows = []
        for ticker, horizon_models in self._models.items():
            for horizon, mr in horizon_models.items():
                rows.append({
                    "ticker":      ticker,
                    "horizon":     horizon,
                    "oos_ic":      round(mr.oos_ic, 4),
                    "cv_ic_mean":  round(np.mean(mr.val_scores), 4) if mr.val_scores else np.nan,
                    "cv_ic_std":   round(np.std(mr.val_scores), 4) if mr.val_scores else np.nan,
                    "n_features":  len(mr.feature_names),
                })
        return pd.DataFrame(rows).sort_values(["ticker", "horizon"]) if rows else pd.DataFrame()

    def get_feature_importance(
        self,
        ticker:  str,
        horizon: int = 5,
        top_n:   int = 20,
    ) -> pd.DataFrame:
        """피처 중요도 Top-N"""
        if ticker not in self._models or horizon not in self._models[ticker]:
            return pd.DataFrame()
        imp = self._models[ticker][horizon].feature_importance
        s   = pd.Series(imp).sort_values(ascending=False).head(top_n)
        return s.to_frame("importance")

    # ══════════════════════════════════════════
    # 내부 헬퍼
    # ══════════════════════════════════════════

    def _extract_ticker_features(
        self,
        features: pd.DataFrame,
        tickers:  List[str],
    ) -> Dict[str, pd.DataFrame]:
        result: Dict[str, pd.DataFrame] = {}
        if isinstance(features.index, pd.MultiIndex):
            idx_names    = features.index.names
            ticker_level = 0 if idx_names[0] != "date" else 1
            for ticker in tickers:
                try:
                    result[ticker] = features.xs(ticker, level=ticker_level)
                except KeyError:
                    continue  # ticker absent from MultiIndex; skip
            return result
        for ticker in tickers:
            result[ticker] = features
        return result

    def _get_ticker_features(
        self,
        features: pd.DataFrame,
        ticker:   str,
    ) -> Optional[pd.DataFrame]:
        if isinstance(features.index, pd.MultiIndex):
            try:
                idx_names    = features.index.names
                ticker_level = 0 if idx_names[0] != "date" else 1
                return features.xs(ticker, level=ticker_level)
            except KeyError:
                return None
        return features


# scipy.stats 임포트 (순환 참조 방지)
from scipy.stats import spearmanr as stats_spearmanr


# ──────────────────────────────────────────────
# 동작 테스트
# ──────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    np.random.seed(42)

    if not LGB_AVAILABLE:
        print("lightgbm 미설치. pip install lightgbm 후 실행하세요.")
    else:
        dates  = pd.date_range("2018-01-01", periods=750, freq="B")
        n      = len(dates)

        # 실제 feature_engineering 출력을 모방한 더미 데이터
        df = pd.DataFrame({
            "close":          np.cumprod(1 + np.random.randn(n) * 0.01 + 0.0003) * 100,
            "returns":        np.random.randn(n) * 0.01,
            "returns_5d":     np.random.randn(n) * 0.02,
            "rsi_14":         np.random.uniform(20, 80, n),
            "macd":           np.random.randn(n) * 0.5,
            "bb_width":       np.random.uniform(0.01, 0.05, n),
            "volume_ratio":   np.random.uniform(0.5, 2.0, n),
            "momentum_1m":    np.random.randn(n) * 0.03,
            "momentum_3m":    np.random.randn(n) * 0.05,
            "volatility_21d": np.random.uniform(0.1, 0.3, n),
            "roe":            np.random.uniform(0.05, 0.25, n),
            "book_to_price":  np.random.uniform(0.1, 2.0, n),
        }, index=dates)

        strat = LGBMPredictorStrategy(
            name="lgbm_test",
            universe=["AAPL"],
            params={
                "horizons":     [1, 5, 21],
                "purged_folds": 3,
                "lgbm_params":  {"n_estimators": 100, "num_leaves": 15},
            },
        )

        strat._fit_single(df, "AAPL")
        sig = strat.generate_signal(df, "AAPL")

        print("\n" + "=" * 60)
        print("LGBMPredictorStrategy 테스트 결과")
        print("=" * 60)
        print(f"신호: {sig}")
        print(f"메타데이터: {sig.metadata}")

        print("\n[모델 성능 요약]")
        print(strat.get_model_summary().to_string(index=False))

        print("\n[피처 중요도 Top-10 (horizon=5)]")
        print(strat.get_feature_importance("AAPL", horizon=5, top_n=10).to_string())
