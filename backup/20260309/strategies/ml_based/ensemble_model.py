"""
strategies/ml_based/ensemble_model.py

앙상블 메타모델 전략
- Stacking: LightGBM + XGBoost + Ridge 기반 메타 러너
- 다양한 베이스 모델 결합 (예측 다양성 확보)
- 동적 모델 가중치 (최근 성과 기반 갱신)
- 불확실성 정량화 (예측 분산 → 신뢰도)
- 온라인 학습 지원 (스트리밍 업데이트)
"""


from __future__ import annotations
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import logging
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Type

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.preprocessing import RobustScaler
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

try:
    import lightgbm as lgb
    LGB_AVAILABLE = True
except ImportError:
    LGB_AVAILABLE = False

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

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
from strategies.ml_based.lgbm_predictor import (
    MLFeatureBuilder,
    PurgedKFold,
    LGBMModel,
)

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# 베이스 모델 래퍼 인터페이스
# ──────────────────────────────────────────────

class BaseModelWrapper:
    """베이스 모델 공통 인터페이스"""

    name: str = "base"

    def fit(self, X: np.ndarray, y: np.ndarray, **kw) -> "BaseModelWrapper":
        raise NotImplementedError

    def predict(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def is_available(self) -> bool:
        return True


class LGBMWrapper(BaseModelWrapper):
    name = "lgbm"

    def __init__(self, params: Optional[Dict] = None) -> None:
        self.params  = params or {}
        self._model: Optional[LGBMModel] = None

    def is_available(self) -> bool:
        return LGB_AVAILABLE

    def fit(self, X, y, X_val=None, y_val=None, feature_names=None, **kw) -> "LGBMWrapper":
        if not LGB_AVAILABLE:
            return self
        self._model = LGBMModel(params=self.params, n_estimators=self.params.get("n_estimators", 200))
        self._model.fit(X, y, X_val, y_val, feature_names=feature_names)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self._model is None:
            return np.zeros(len(X))
        return self._model.predict(X)


class XGBWrapper(BaseModelWrapper):
    name = "xgb"

    def __init__(self, params: Optional[Dict] = None) -> None:
        self.params  = params or {}
        self._model  = None

    def is_available(self) -> bool:
        return XGB_AVAILABLE

    def fit(self, X, y, X_val=None, y_val=None, **kw) -> "XGBWrapper":
        if not XGB_AVAILABLE:
            return self
        import xgboost as xgb_lib
        dtrain = xgb_lib.DMatrix(X, label=y)
        p      = {
            "objective":     "reg:squarederror",
            "max_depth":     4,
            "learning_rate": 0.05,
            "subsample":     0.8,
            "colsample_bytree": 0.8,
            "verbosity":     0,
            **self.params,
        }
        n_rounds = self.params.pop("n_estimators", 200)
        evals    = [(dtrain, "train")]
        if X_val is not None and y_val is not None:
            dval  = xgb_lib.DMatrix(X_val, label=y_val)
            evals = [(dtrain, "train"), (dval, "val")]

        self._model = xgb_lib.train(
            p, dtrain, num_boost_round=n_rounds,
            evals=evals,
            verbose_eval=False,
            early_stopping_rounds=20 if X_val is not None else None,
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self._model is None:
            return np.zeros(len(X))
        import xgboost as xgb_lib
        return self._model.predict(xgb_lib.DMatrix(X))


class RidgeWrapper(BaseModelWrapper):
    name = "ridge"

    def __init__(self, alphas: Optional[List[float]] = None) -> None:
        self.alphas  = alphas or [0.01, 0.1, 1.0, 10.0, 100.0]
        self._model  = RidgeCV(alphas=self.alphas, cv=3)

    def is_available(self) -> bool:
        return True

    def fit(self, X, y, **kw) -> "RidgeWrapper":
        self._model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(X)


# ──────────────────────────────────────────────
# 동적 모델 가중치 추적기
# ──────────────────────────────────────────────

class DynamicModelWeighter:
    """
    최근 예측 성과 기반 모델 가중치 동적 갱신
    - Exponential 감쇠 가중 IC
    - 성과 나쁜 모델 패널티
    """

    def __init__(
        self,
        decay:        float = 0.95,    # 과거 IC 감쇠율
        min_weight:   float = 0.05,    # 최소 가중치 (floor)
        window:       int   = 63,      # 성과 측정 윈도우
    ) -> None:
        self.decay      = decay
        self.min_weight = min_weight
        self.window     = window

        # {model_name: [ic_values]}
        self._ic_history: Dict[str, List[float]] = {}

    def update(
        self,
        model_preds: Dict[str, float],
        realised:    float,
    ) -> None:
        """실현 수익률과 예측값의 상관성으로 IC 업데이트"""
        for name, pred in model_preds.items():
            self._ic_history.setdefault(name, [])
            # 단일 관측 IC → 부호 일치 여부
            ic = float(np.sign(pred) == np.sign(realised))
            self._ic_history[name].append(ic)

    def get_weights(self, model_names: List[str]) -> Dict[str, float]:
        """
        Exponential 감쇠 가중 IC 기반 모델 가중치

        Returns
        -------
        Dict[str, float] : 재정규화된 가중치
        """
        weights: Dict[str, float] = {}

        for name in model_names:
            history = self._ic_history.get(name, [])
            if not history:
                weights[name] = 1.0 / len(model_names)
                continue

            recent = history[-self.window:]
            n      = len(recent)
            # 지수 감쇠 가중치
            exp_w  = np.array([self.decay ** (n - 1 - i) for i in range(n)])
            exp_w /= exp_w.sum()
            ew_ic  = float(np.dot(exp_w, recent))
            weights[name] = max(ew_ic, self.min_weight)

        # 재정규화
        total = sum(weights.values())
        if total > 0:
            weights = {k: v / total for k, v in weights.items()}

        return weights

    def get_ic_summary(self) -> pd.DataFrame:
        rows = []
        for name, ics in self._ic_history.items():
            if ics:
                rows.append({
                    "model":    name,
                    "ic_mean":  round(np.mean(ics[-self.window:]), 4),
                    "ic_std":   round(np.std(ics[-self.window:]), 4),
                    "n_obs":    len(ics),
                })
        return pd.DataFrame(rows)


# ──────────────────────────────────────────────
# 스태킹 메타 러너
# ──────────────────────────────────────────────

class StackingMetaLearner:
    """
    Level-1 베이스 모델 예측 → Level-2 메타 러너 결합

    Level-2: Ridge 회귀 (심플하고 과적합에 강건)
    """

    def __init__(
        self,
        meta_alphas: Optional[List[float]] = None,
        use_original_features: bool = True,
    ) -> None:
        self.use_original_features = use_original_features
        self._meta_model = RidgeCV(
            alphas=meta_alphas or [0.001, 0.01, 0.1, 1.0, 10.0],
            cv=3,
        )
        self._is_fitted  = False

    def fit(
        self,
        base_preds: np.ndarray,   # (n_samples, n_models)
        y:          np.ndarray,
        X_orig:     Optional[np.ndarray] = None,
    ) -> "StackingMetaLearner":
        """메타 러너 학습"""
        if self.use_original_features and X_orig is not None:
            meta_X = np.hstack([base_preds, X_orig[:, :10]])  # 원본 피처 상위 10개
        else:
            meta_X = base_preds

        self._meta_model.fit(meta_X, y)
        self._is_fitted = True
        return self

    def predict(
        self,
        base_preds: np.ndarray,
        X_orig:     Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if not self._is_fitted:
            # 폴백: 단순 평균
            return base_preds.mean(axis=1)

        if self.use_original_features and X_orig is not None:
            meta_X = np.hstack([base_preds, X_orig[:, :10]])
        else:
            meta_X = base_preds

        return self._meta_model.predict(meta_X)

    @property
    def meta_coefficients(self) -> Optional[np.ndarray]:
        """메타 러너 계수 (모델 가중치 해석용)"""
        if self._is_fitted:
            return self._meta_model.coef_
        return None


# ──────────────────────────────────────────────
# 불확실성 정량화
# ──────────────────────────────────────────────

class UncertaintyQuantifier:
    """
    예측 불확실성 정량화
    - 베이스 모델 예측 분산
    - 예측 구간 폭
    - 앙상블 다양성 지수
    """

    @staticmethod
    def prediction_std(
        model_preds: Dict[str, float],
    ) -> float:
        """베이스 모델 예측 표준편차 (불확실성 대용)"""
        vals = list(model_preds.values())
        if len(vals) < 2:
            return 0.0
        return float(np.std(vals))

    @staticmethod
    def diversity_index(
        model_preds: Dict[str, float],
    ) -> float:
        """
        앙상블 다양성 지수 [0, 1]
        모델 예측이 다양할수록 1에 가까움
        """
        vals = list(model_preds.values())
        if len(vals) < 2:
            return 0.0
        # 부호 불일치 비율
        signs    = [np.sign(v) for v in vals]
        n_agree  = sum(1 for s in signs if s == signs[0])
        return float(1.0 - n_agree / len(signs))

    @staticmethod
    def confidence_from_uncertainty(
        pred:     float,
        pred_std: float,
        ic:       float = 0.0,
        diversity: float = 0.0,
    ) -> float:
        """
        예측 불확실성 → 신뢰도 변환

        높은 불확실성 → 낮은 신뢰도
        높은 IC → 높은 신뢰도
        """
        # 예측 크기 대비 불확실성
        snr = abs(pred) / (pred_std + 1e-8)
        snr_conf = min(snr / 3.0, 1.0)  # SNR 3 이상이면 최대 신뢰

        # IC 기여
        ic_conf = max(ic, 0.0)

        # 다양성 패널티 (모델이 너무 불일치하면 신뢰도 하락)
        div_penalty = diversity * 0.2

        confidence = 0.3 + 0.4 * snr_conf + 0.3 * ic_conf - div_penalty
        return float(np.clip(confidence, 0.0, 1.0))


# ──────────────────────────────────────────────
# 메인 전략 클래스
# ──────────────────────────────────────────────

class EnsembleModelStrategy(BaseStrategy, SignalSmoothingMixin, PositionSizingMixin):
    """
    앙상블 메타모델 전략

    아키텍처
    --------
    Level-0 (베이스 모델):
      - LightGBM (단기 / 장기 버전)
      - XGBoost
      - Ridge 회귀 (선형 베이스라인)

    Level-1 (메타 러너):
      - Ridge 스태킹 (베이스 모델 예측 → 최종 예측)

    추가 기능:
      - DynamicModelWeighter: 최근 성과 기반 동적 가중치
      - UncertaintyQuantifier: 예측 분산 → 신뢰도
      - 온라인 갱신: 새 데이터로 점진적 업데이트

    입력 DataFrame 컬럼
    --------------------
    필수  : 'close'
    권장  : feature_engineering 전체 출력
    형식  : 단일 DatetimeIndex 또는 MultiIndex
    """

    STRATEGY_TYPE    = StrategyType.ML_BASED
    REQUIRED_COLUMNS = ["close"]
    MIN_HISTORY      = 504

    DEFAULT_PARAMS: Dict[str, Any] = {
        # 베이스 모델 활성화
        "use_lgbm":          True,
        "use_xgb":           True,
        "use_ridge":         True,
        # 메타 러너
        "use_stacking":      True,
        "meta_original_feat": True,
        # 동적 가중치
        "dynamic_weighting": True,
        "weight_decay":      0.95,
        # 호라이즌
        "horizon":           5,
        # 학습 설정
        "train_ratio":       0.70,
        "purged_folds":      5,
        "embargo_pct":       0.02,
        # 모델 파라미터
        "lgbm_short_params": {
            "num_leaves": 15, "learning_rate": 0.05, "n_estimators": 150,
        },
        "lgbm_long_params": {
            "num_leaves": 63, "learning_rate": 0.02, "n_estimators": 300,
        },
        "xgb_params": {
            "max_depth": 4, "learning_rate": 0.05, "n_estimators": 200,
        },
        # 신호
        "vol_target":        0.12,
        "smooth_span":       3,
        "refit_interval":    63,
        "min_train_size":    252,
    }

    def __init__(
        self,
        name:     str                      = "ensemble_model",
        universe: Optional[List[str]]      = None,
        params:   Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        # 중첩 dict 안전 병합
        merged = {**self.DEFAULT_PARAMS}
        for k, v in (params or {}).items():
            if isinstance(v, dict) and k in merged and isinstance(merged[k], dict):
                merged[k] = {**merged[k], **v}
            else:
                merged[k] = v

        super().__init__(name=name, universe=universe or [], params=merged, **kwargs)

        self.horizon        = self.params["horizon"]
        self.train_ratio    = self.params["train_ratio"]
        self.refit_interval = self.params["refit_interval"]
        self.min_train_size = self.params["min_train_size"]
        self.vol_target     = self.params["vol_target"]
        self.smooth_span    = self.params["smooth_span"]

        # 피처 빌더 & CV
        self.feature_builder = MLFeatureBuilder(use_interactions=True)
        self.cv              = PurgedKFold(
            n_splits=self.params["purged_folds"],
            embargo_pct=self.params["embargo_pct"],
        )

        # 보조 모듈
        self.meta_learner   = StackingMetaLearner(
            use_original_features=self.params["meta_original_feat"]
        ) if self.params["use_stacking"] else None

        self.weighter = DynamicModelWeighter(
            decay=self.params["weight_decay"]
        ) if self.params["dynamic_weighting"] else None

        self.uncertainty = UncertaintyQuantifier()

        # 모델 저장소 {ticker: {model_name: wrapper}}
        self._base_models:    Dict[str, Dict[str, BaseModelWrapper]] = {}
        self._oof_preds:      Dict[str, Dict[str, np.ndarray]]       = {}
        self._oos_ics:        Dict[str, Dict[str, float]]            = {}
        self._days_since_fit: Dict[str, int]                         = {}
        self._scaler:         Dict[str, RobustScaler]                = {}
        self._feature_names:  Dict[str, List[str]]                   = {}

    # ══════════════════════════════════════════
    # 학습
    # ══════════════════════════════════════════

    def fit(
        self,
        features: pd.DataFrame,
        ticker:   str = "__all__",
        **kwargs: Any,
    ) -> "EnsembleModelStrategy":
        if ticker == "__all__":
            tickers = self.universe or []
            feat_dict = self._extract_ticker_features(features, tickers)
            for tk, feat_df in feat_dict.items():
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
        """단일 종목 앙상블 학습"""
        self.logger.info("[%s] 앙상블 학습: %s (%d rows)", self.name, ticker, len(features))

        if len(features) < self.min_train_size:
            return

        price_col = "adj_close" if "adj_close" in features.columns else "close"
        prices    = features[price_col].dropna()

        # ── 피처 & 타겟 준비 ──────────────────
        X_df, feat_names = self.feature_builder.build_features(features)
        y = self.feature_builder.build_target(prices, self.horizon, "return")

        valid_idx = X_df.index.intersection(y.dropna().index)
        if len(valid_idx) < self.min_train_size:
            return

        X_valid = X_df.loc[valid_idx]
        y_valid = y.loc[valid_idx]

        # 스케일링
        scaler = RobustScaler()
        X_scaled = scaler.fit_transform(X_valid.values)
        y_arr    = y_valid.values.astype(np.float32)
        self._scaler[ticker]       = scaler
        self._feature_names[ticker] = feat_names

        train_end = int(len(X_scaled) * self.train_ratio)
        X_tr, X_te = X_scaled[:train_end], X_scaled[train_end:]
        y_tr, y_te = y_arr[:train_end],    y_arr[train_end:]

        # ── 베이스 모델 정의 ──────────────────
        base_wrappers: Dict[str, BaseModelWrapper] = {}

        if self.params["use_lgbm"] and LGB_AVAILABLE:
            base_wrappers["lgbm_short"] = LGBMWrapper(self.params["lgbm_short_params"])
            base_wrappers["lgbm_long"]  = LGBMWrapper(self.params["lgbm_long_params"])

        if self.params["use_xgb"] and XGB_AVAILABLE:
            base_wrappers["xgb"] = XGBWrapper(self.params["xgb_params"].copy())

        if self.params["use_ridge"]:
            base_wrappers["ridge"] = RidgeWrapper()

        if not base_wrappers:
            self.logger.warning("[%s] 사용 가능한 베이스 모델 없음", self.name)
            return

        # ── Purged K-Fold OOF 예측 ────────────
        oof_preds_dict: Dict[str, np.ndarray] = {n: np.full(len(y_arr), np.nan) for n in base_wrappers}

        for train_idx, val_idx in self.cv.split(X_valid):
            X_fold_tr = X_scaled[train_idx]
            y_fold_tr = y_arr[train_idx]
            X_fold_vl = X_scaled[val_idx]
            y_fold_vl = y_arr[val_idx]

            for model_name, wrapper in base_wrappers.items():
                if not wrapper.is_available():
                    continue
                try:
                    wrapper_cv = type(wrapper)(
                        **({} if not hasattr(wrapper, 'params') else {"params": wrapper.params.copy()}
                           if model_name != "ridge" else {})
                    )
                    if model_name.startswith("lgbm"):
                        wrapper_cv.fit(X_fold_tr, y_fold_tr, X_fold_vl, y_fold_vl, feature_names=feat_names)
                    else:
                        wrapper_cv.fit(X_fold_tr, y_fold_tr, X_fold_vl, y_fold_vl)
                    oof_preds_dict[model_name][val_idx] = wrapper_cv.predict(X_fold_vl)
                except Exception as e:
                    self.logger.debug("[%s] Fold 학습 실패 (%s, %s): %s", self.name, ticker, model_name, e)

        # ── 전체 데이터로 최종 베이스 모델 학습 ──
        self._base_models[ticker] = {}
        self._oof_preds[ticker]   = {}
        self._oos_ics[ticker]     = {}

        for model_name, wrapper in base_wrappers.items():
            if not wrapper.is_available():
                continue
            try:
                if model_name.startswith("lgbm"):
                    wrapper.fit(X_tr, y_tr, X_te, y_te, feature_names=feat_names)
                else:
                    wrapper.fit(X_tr, y_tr, X_te, y_te)

                self._base_models[ticker][model_name] = wrapper
                self._oof_preds[ticker][model_name]   = oof_preds_dict[model_name]

                # OOS IC
                te_pred = wrapper.predict(X_te)
                ic, _   = spearmanr(y_te, te_pred)
                self._oos_ics[ticker][model_name] = float(ic) if not np.isnan(ic) else 0.0
                self.logger.info(
                    "[%s] 베이스 모델 학습 완료 (%s, %s) OOS IC=%.3f",
                    self.name, ticker, model_name, self._oos_ics[ticker][model_name]
                )
            except Exception as e:
                self.logger.error("[%s] 베이스 모델 학습 실패 (%s, %s): %s", self.name, ticker, model_name, e)

        # ── 스태킹 메타 러너 학습 ─────────────
        if self.meta_learner is not None and self._base_models.get(ticker):
            valid_mask = np.all([
                ~np.isnan(oof_preds_dict[m])
                for m in self._base_models[ticker]
            ], axis=0)

            if valid_mask.sum() > 30:
                stacking_X = np.column_stack([
                    oof_preds_dict[m][valid_mask]
                    for m in self._base_models[ticker]
                ])
                try:
                    self.meta_learner.fit(stacking_X, y_arr[valid_mask], X_scaled[valid_mask])
                    self.logger.info("[%s] 메타 러너 학습 완료 (%s)", self.name, ticker)
                except Exception as e:
                    self.logger.error("[%s] 메타 러너 학습 실패 (%s): %s", self.name, ticker, e)

        self._days_since_fit[ticker] = 0

    # ══════════════════════════════════════════
    # 예측
    # ══════════════════════════════════════════

    def _predict_ensemble(
        self,
        features: pd.DataFrame,
        ticker:   str,
    ) -> Tuple[float, Dict[str, float], float]:
        """
        앙상블 예측 수행

        Returns
        -------
        (final_pred, {model_name: pred}, uncertainty)
        """
        if ticker not in self._base_models or not self._base_models[ticker]:
            return 0.0, {}, 1.0

        X_df, _  = self.feature_builder.build_features(features)
        X_last   = X_df.iloc[[-1]]
        scaler   = self._scaler.get(ticker)
        if scaler is None:
            return 0.0, {}, 1.0

        X_scaled = scaler.transform(X_last.values)

        # 베이스 모델 예측
        base_preds: Dict[str, float] = {}
        for model_name, wrapper in self._base_models[ticker].items():
            try:
                pred = float(wrapper.predict(X_scaled)[0])
                base_preds[model_name] = pred
            except Exception:
                pass  # base model prediction failed; exclude from ensemble

        if not base_preds:
            return 0.0, {}, 1.0

        pred_arr = np.array(list(base_preds.values()))

        # ── 동적 가중치 결합 ──────────────────
        if self.weighter is not None:
            dyn_weights = self.weighter.get_weights(list(base_preds.keys()))
            weighted_pred = sum(
                base_preds[m] * dyn_weights.get(m, 1.0 / len(base_preds))
                for m in base_preds
            )
        else:
            weighted_pred = float(pred_arr.mean())

        # ── 스태킹 메타 러너 ──────────────────
        if self.meta_learner is not None and self.meta_learner._is_fitted:
            stacking_X = pred_arr.reshape(1, -1)
            try:
                meta_pred     = float(self.meta_learner.predict(stacking_X, X_scaled)[0])
                final_pred    = 0.6 * meta_pred + 0.4 * weighted_pred  # 메타 + 동적가중치 혼합
            except Exception:
                final_pred    = weighted_pred
        else:
            final_pred = weighted_pred

        # 불확실성
        uncertainty = self.uncertainty.prediction_std(base_preds)

        return final_pred, base_preds, uncertainty

    # ══════════════════════════════════════════
    # BaseStrategy 구현
    # ══════════════════════════════════════════

    def generate_signal(
        self,
        features: pd.DataFrame,
        ticker:   str,
        **kwargs: Any,
    ) -> Signal:
        """단일 종목 앙상블 신호"""
        self.validate_features(features)

        if not self._is_fitted or ticker not in self._base_models:
            if len(features) >= self.min_train_size:
                self._fit_single(features, ticker)
            else:
                return self._flat_signal("not_fitted")

        # 재학습 체크
        days = self._days_since_fit.get(ticker, 0)
        if days >= self.refit_interval:
            self.logger.info("[%s] Walk-Forward 재학습: %s", self.name, ticker)
            self._fit_single(features, ticker)
        self._days_since_fit[ticker] = days + 1

        # 예측
        final_pred, base_preds, uncertainty = self._predict_ensemble(features, ticker)

        # 동적 가중치 업데이트 (최신 실현 수익률 사용)
        if self.weighter is not None and base_preds:
            price_col = "adj_close" if "adj_close" in features.columns else "close"
            if price_col in features.columns and len(features) > self.horizon:
                realised = float(features[price_col].pct_change(self.horizon).iloc[-1])
                self.weighter.update(base_preds, realised)

        # 신호 변환
        raw_signal = float(np.clip(final_pred / 0.02, -1.0, 1.0))

        # 신뢰도
        oos_ics    = list(self._oos_ics.get(ticker, {}).values())
        mean_ic    = float(np.mean(oos_ics)) if oos_ics else 0.0
        diversity  = self.uncertainty.diversity_index(base_preds)
        confidence = self.uncertainty.confidence_from_uncertainty(
            final_pred, uncertainty, mean_ic, diversity
        )

        # 변동성 스케일링
        price_col = "adj_close" if "adj_close" in features.columns else "close"
        rv_val    = 0.15
        if price_col in features.columns:
            returns = features[price_col].pct_change().dropna()
            rv      = self._realised_vol(returns, 21)
            if not rv.empty and not np.isnan(rv.iloc[-1]):
                rv_val = float(rv.iloc[-1])

        sized = self.volatility_scaled_size(raw_signal, max(rv_val, 0.005), self.vol_target)
        direction = self._signal_to_direction(sized)

        return Signal(
            signal=self._normalise_signal(sized),
            confidence=self._clip_confidence(confidence),
            direction=direction,
            metadata={
                "final_pred":   round(final_pred, 6),
                "raw_signal":   round(raw_signal, 4),
                "uncertainty":  round(uncertainty, 6),
                "diversity":    round(diversity, 4),
                "mean_ic":      round(mean_ic, 4),
                "realised_vol": round(rv_val, 4),
                **{f"pred_{k}": round(v, 6) for k, v in base_preds.items()},
            },
        )

    def generate_portfolio_signals(
        self,
        features:  pd.DataFrame,
        universe:  Optional[List[str]] = None,
        **kwargs:  Any,
    ) -> PortfolioSignal:
        """포트폴리오 수준 앙상블 신호"""
        tickers = universe or self.universe
        if not tickers:
            raise ValueError("universe가 비어있습니다.")

        if not self._is_fitted:
            self.logger.info("[%s] 포트폴리오 일괄 학습...", self.name)
            self.fit(features, "__all__")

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
                self.logger.error("[%s] 신호 실패 (%s): %s", self.name, ticker, e)
                signals[ticker] = self._flat_signal(str(e))

        n_long  = sum(1 for s in signals.values() if s.direction == Direction.LONG)
        n_short = sum(1 for s in signals.values() if s.direction == Direction.SHORT)

        # 동적 가중치 요약
        dyn_weights = {}
        if self.weighter and tickers:
            sample_ticker = next(iter(self._base_models), None)
            if sample_ticker:
                model_names = list(self._base_models[sample_ticker].keys())
                dyn_weights = {k: round(v, 4) for k, v in self.weighter.get_weights(model_names).items()}

        return PortfolioSignal(
            signals=signals,
            strategy_name=self.name,
            metadata={
                "n_long":          n_long,
                "n_short":         n_short,
                "n_fitted":        len(self._base_models),
                "horizon":         self.horizon,
                "dynamic_weights": dyn_weights,
                "stacking":        self.meta_learner is not None,
            },
        )

    # ══════════════════════════════════════════
    # 분석 유틸리티
    # ══════════════════════════════════════════

    def get_model_summary(self) -> pd.DataFrame:
        """모델별 OOS IC 요약"""
        rows = []
        for ticker, ics in self._oos_ics.items():
            for model_name, ic in ics.items():
                rows.append({"ticker": ticker, "model": model_name, "oos_ic": round(ic, 4)})
        return pd.DataFrame(rows) if rows else pd.DataFrame()

    def get_dynamic_weights(self) -> Optional[pd.DataFrame]:
        """현재 동적 가중치"""
        if self.weighter is None:
            return None
        return self.weighter.get_ic_summary()

    def get_meta_coefficients(
        self,
        ticker: Optional[str] = None,
    ) -> Optional[pd.Series]:
        """스태킹 메타 러너 계수"""
        if self.meta_learner is None or not self.meta_learner._is_fitted:
            return None
        coef = self.meta_learner.meta_coefficients
        if coef is None:
            return None
        t = ticker or (next(iter(self._base_models), None))
        if t and t in self._base_models:
            model_names = list(self._base_models[t].keys())
            return pd.Series(coef[:len(model_names)], index=model_names, name="meta_coef")
        return pd.Series(coef, name="meta_coef")

    # ══════════════════════════════════════════
    # 내부 헬퍼
    # ══════════════════════════════════════════

    def _extract_ticker_features(self, features, tickers):
        result = {}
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

    def _get_ticker_features(self, features, ticker):
        if isinstance(features.index, pd.MultiIndex):
            try:
                idx_names    = features.index.names
                ticker_level = 0 if idx_names[0] != "date" else 1
                return features.xs(ticker, level=ticker_level)
            except KeyError:
                return None
        return features


# ──────────────────────────────────────────────
# 동작 테스트
# ──────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    np.random.seed(99)

    avail = []
    if LGB_AVAILABLE:  avail.append("LightGBM")
    if XGB_AVAILABLE:  avail.append("XGBoost")
    avail.append("Ridge")
    print(f"사용 가능한 모델: {avail}")

    dates = pd.date_range("2018-01-01", periods=750, freq="B")
    n     = len(dates)

    df = pd.DataFrame({
        "close":          np.cumprod(1 + np.random.randn(n) * 0.01 + 0.0002) * 100,
        "returns":        np.random.randn(n) * 0.01,
        "returns_5d":     np.random.randn(n) * 0.02,
        "rsi_14":         np.random.uniform(20, 80, n),
        "macd":           np.random.randn(n) * 0.5,
        "bb_width":       np.random.uniform(0.01, 0.05, n),
        "volume_ratio":   np.random.uniform(0.5, 2.0, n),
        "momentum_1m":    np.random.randn(n) * 0.03,
        "volatility_21d": np.random.uniform(0.1, 0.3, n),
        "roe":            np.random.uniform(0.05, 0.25, n),
        "book_to_price":  np.random.uniform(0.1, 2.0, n),
    }, index=dates)

    strat = EnsembleModelStrategy(
        name="ensemble_test",
        universe=["AAPL"],
        params={
            "use_lgbm":      LGB_AVAILABLE,
            "use_xgb":       XGB_AVAILABLE,
            "use_ridge":     True,
            "use_stacking":  True,
            "horizon":       5,
            "purged_folds":  3,
            "min_train_size": 252,
            "lgbm_short_params": {"n_estimators": 80, "num_leaves": 15},
            "lgbm_long_params":  {"n_estimators": 150, "num_leaves": 31},
        },
    )

    strat._fit_single(df, "AAPL")
    sig = strat.generate_signal(df, "AAPL")

    print("\n" + "=" * 65)
    print("EnsembleModelStrategy 테스트 결과")
    print("=" * 65)
    print(f"신호     : {sig}")
    print(f"메타데이터: {sig.metadata}")

    print("\n[모델 OOS IC 요약]")
    print(strat.get_model_summary().to_string(index=False))

    coef = strat.get_meta_coefficients("AAPL")
    if coef is not None:
        print(f"\n[메타 러너 계수]\n{coef.to_string()}")

    dw = strat.get_dynamic_weights()
    if dw is not None and not dw.empty:
        print(f"\n[동적 모델 가중치]\n{dw.to_string(index=False)}")
