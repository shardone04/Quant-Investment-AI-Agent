"""
strategies/mean_reversion/statistical_arbitrage.py

통계적 차익거래 (Statistical Arbitrage)
- PCA 기반 공통 팩터 제거 → 잔차 평균회귀
- Kalman Filter 동적 헤지 비율 추정
- OU 프로세스 파라미터 추정 (θ, μ, σ)
- 포지션: 잔차 Z-score 기반, 포트폴리오 수준 중립화
"""


from __future__ import annotations
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import logging
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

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
warnings.filterwarnings("ignore")


# ──────────────────────────────────────────────
# OU 프로세스 파라미터
# ──────────────────────────────────────────────

@dataclass
class OUParams:
    """Ornstein-Uhlenbeck 프로세스 파라미터"""
    theta:     float   # 평균회귀 속도
    mu:        float   # 장기 평균
    sigma:     float   # 변동성
    half_life: float   # 반감기 = ln(2)/θ
    is_valid:  bool    # 유효 OU 프로세스 여부

    @property
    def entry_band(self) -> float:
        """OU 최적 진입 밴드 (σ/√(2θ))"""
        if self.theta <= 0:
            return 2.0
        return self.sigma / np.sqrt(2 * self.theta)


# ──────────────────────────────────────────────
# Kalman Filter 헤지 비율 추정기
# ──────────────────────────────────────────────

class KalmanFilterHedge:
    """
    Kalman Filter 기반 동적 헤지 비율 추정
    상태벡터: [β, α] (헤지 비율, 절편)
    """

    def __init__(
        self,
        delta:       float = 1e-4,   # 상태 전이 노이즈
        obs_noise:   float = 1e-3,   # 관측 노이즈
    ) -> None:
        self.delta     = delta
        self.obs_noise = obs_noise

    def filter(
        self,
        y: pd.Series,
        x: pd.Series,
    ) -> Tuple[pd.Series, pd.Series]:
        """
        Kalman Filter 실행

        Returns
        -------
        (beta_series, alpha_series) : 날짜별 동적 헤지 비율과 절편
        """
        n    = len(y)
        # 상태벡터 [β, α], 공분산 행렬
        beta  = np.zeros(n)
        alpha = np.zeros(n)
        P     = np.eye(2)                        # 초기 공분산
        Q     = self.delta * np.eye(2)           # 프로세스 노이즈
        R     = self.obs_noise                   # 관측 노이즈

        # 초기 상태
        theta = np.array([1.0, 0.0])             # [β_init, α_init]

        y_arr = y.values
        x_arr = x.values

        for t in range(n):
            F_t = np.array([x_arr[t], 1.0])      # 관측 행렬

            # Predict
            P = P + Q

            # Update
            S     = float(F_t @ P @ F_t) + R
            if abs(S) < 1e-12:
                beta[t]  = theta[0]
                alpha[t] = theta[1]
                continue

            K     = (P @ F_t) / S                # 칼만 이득
            inn   = y_arr[t] - float(F_t @ theta)  # 이노베이션
            theta = theta + K * inn
            P     = (np.eye(2) - np.outer(K, F_t)) @ P

            beta[t]  = theta[0]
            alpha[t] = theta[1]

        idx = y.index
        return pd.Series(beta, index=idx, name="beta"), pd.Series(alpha, index=idx, name="alpha")


# ──────────────────────────────────────────────
# OU 프로세스 파라미터 추정기
# ──────────────────────────────────────────────

class OUEstimator:
    """Ornstein-Uhlenbeck 프로세스 MLE 추정"""

    @staticmethod
    def fit(series: pd.Series) -> OUParams:
        """
        AR(1) 이산 근사로 OU 파라미터 추정
        dX = θ(μ - X)dt + σdW
        이산: X_{t+1} = μ(1-a) + a·X_t + ε
        where a = e^{-θΔt}
        """
        if len(series) < 20:
            return OUParams(theta=0.0, mu=float(series.mean()),
                            sigma=float(series.std()), half_life=np.inf, is_valid=False)

        x    = series.values
        x_t  = x[:-1]
        x_t1 = x[1:]

        # OLS: X_{t+1} = c + a·X_t
        A    = np.column_stack([np.ones(len(x_t)), x_t])
        try:
            res  = np.linalg.lstsq(A, x_t1, rcond=None)
            c, a = res[0]
        except Exception:
            return OUParams(theta=0.0, mu=float(series.mean()),
                            sigma=float(series.std()), half_life=np.inf, is_valid=False)

        if a <= 0 or a >= 1:
            return OUParams(theta=0.0, mu=float(series.mean()),
                            sigma=float(series.std()), half_life=np.inf, is_valid=False)

        # dt = 1 (일별)
        theta      = -np.log(a)
        mu_ou      = c / (1 - a)
        residuals  = x_t1 - (c + a * x_t)
        sigma      = float(np.std(residuals) / np.sqrt(1 - a ** 2))
        half_life  = float(np.log(2) / theta)

        is_valid = (
            theta > 0       and
            0 < half_life < 252    # 1거래일 ~ 1년
        )

        return OUParams(
            theta=round(theta, 6),
            mu=round(mu_ou, 6),
            sigma=round(sigma, 6),
            half_life=round(half_life, 2),
            is_valid=is_valid,
        )


# ──────────────────────────────────────────────
# PCA 잔차 추출기
# ──────────────────────────────────────────────

class PCAResidualExtractor:
    """
    PCA 공통 팩터 제거 후 잔차 추출
    잔차 = 종목 수익률 - 공통 팩터 설명 부분
    """

    def __init__(
        self,
        n_components:  int   = 5,
        window:        int   = 252,
        variance_thresh: float = 0.80,  # 누적 분산 설명 임계값
    ) -> None:
        self.n_components   = n_components
        self.window         = window
        self.variance_thresh = variance_thresh
        self._pca:   Optional[PCA]           = None
        self._scaler: Optional[StandardScaler] = None
        self._loadings: Optional[np.ndarray]  = None

    def fit(self, returns: pd.DataFrame) -> "PCAResidualExtractor":
        """수익률 행렬로 PCA 학습"""
        clean = returns.dropna(axis=1, thresh=len(returns) // 2).fillna(0)

        self._scaler  = StandardScaler()
        scaled        = self._scaler.fit_transform(clean)

        # 누적 분산 기준으로 컴포넌트 수 자동 결정
        pca_full = PCA()
        pca_full.fit(scaled)
        cum_var  = np.cumsum(pca_full.explained_variance_ratio_)
        n_comp   = int(np.searchsorted(cum_var, self.variance_thresh) + 1)
        n_comp   = min(n_comp, self.n_components, clean.shape[1] - 1)

        self._pca  = PCA(n_components=n_comp)
        self._pca.fit(scaled)
        self._loadings = self._pca.components_   # (n_comp, n_tickers)
        self._columns  = clean.columns.tolist()

        return self

    def transform(self, returns: pd.DataFrame) -> pd.DataFrame:
        """
        공통 팩터 제거 후 잔차 반환

        Returns
        -------
        DataFrame : 팩터-중립화된 잔차 수익률
        """
        if self._pca is None or self._scaler is None:
            raise RuntimeError("fit()을 먼저 호출하세요.")

        clean = returns.reindex(columns=self._columns).fillna(0)
        scaled = self._scaler.transform(clean)

        # 팩터 점수 및 재구성
        scores = self._pca.transform(scaled)     # (T, n_comp)
        recon  = self._pca.inverse_transform(scores)  # (T, n_tickers)

        # 잔차 = 원래 - 팩터 재구성
        residuals = scaled - recon
        # 역변환 (스케일 복원)
        residuals_orig = residuals * self._scaler.scale_

        return pd.DataFrame(residuals_orig, index=returns.index, columns=self._columns)

    def rolling_residuals(
        self,
        returns: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        롤링 윈도우로 PCA를 재학습하며 잔차 계산
        """
        all_residuals = []
        n = len(returns)

        for end in range(self.window, n + 1):
            window_ret = returns.iloc[end - self.window: end]
            try:
                extractor = PCAResidualExtractor(
                    n_components=self.n_components,
                    window=self.window,
                    variance_thresh=self.variance_thresh,
                )
                extractor.fit(window_ret)
                last_ret  = returns.iloc[[end - 1]]
                residual  = extractor.transform(last_ret)
                residual.index = [returns.index[end - 1]]
                all_residuals.append(residual)
            except Exception:
                pass  # PCA residual failed for this window; skip

        if not all_residuals:
            return pd.DataFrame()
        return pd.concat(all_residuals)


# ──────────────────────────────────────────────
# 메인 전략 클래스
# ──────────────────────────────────────────────

class StatisticalArbitrageStrategy(BaseStrategy, SignalSmoothingMixin, PositionSizingMixin):
    """
    통계적 차익거래 (Statistical Arbitrage)

    알고리즘
    --------
    1. 수익률 행렬에서 PCA로 공통 팩터 제거
    2. 잔차 누적합 → OU 프로세스 모델링
    3. Kalman Filter로 동적 헤지 비율 추정
    4. OU 파라미터 기반 최적 진입/청산 밴드 결정
    5. 잔차 Z-score로 신호 생성

    입력 DataFrame 컬럼
    --------------------
    필수 : 'close' 또는 'adj_close'
    형식 : Wide-format (columns = ticker) 또는 MultiIndex
    """

    STRATEGY_TYPE    = StrategyType.MEAN_REVERSION
    REQUIRED_COLUMNS = ["close"]
    MIN_HISTORY      = 252

    DEFAULT_PARAMS: Dict[str, Any] = {
        "pca_components":      5,      # PCA 컴포넌트 수
        "pca_variance_thresh": 0.80,   # 누적 분산 설명 임계값
        "pca_window":          252,    # PCA 학습 윈도우
        "use_kalman":          True,   # Kalman Filter 헤지 비율
        "kalman_delta":        1e-4,   # Kalman 상태 전이 노이즈
        "ou_min_halflife":     5.0,    # OU 유효 최소 반감기 (일) — 기존 2.0: 너무 빠른 평균회귀 노이즈 제외
        "ou_max_halflife":     63.0,   # OU 유효 최대 반감기 (일)
        "entry_z":             2.5,    # 진입 Z-score — 기존 2.0: 더 엄격한 진입 조건
        "exit_z":              0.5,    # 청산 Z-score
        "stop_z":              3.5,    # 손절 Z-score — 기존 4.0: 더 빠른 손절
        "zscore_window":       63,     # Z-score 계산 윈도우 — 기존 21: 더 안정적인 통계
        "vol_target":          0.08,   # 변동성 타겟 — 보수적 조정
        "refit_interval":      63,     # 재학습 주기 (거래일) — 기존 21: 과적합 방지
        "smooth_span":         3,      # 신호 스무딩 강화
        "dollar_neutral":      True,   # 달러 중립 포지션
    }

    def __init__(
        self,
        name:     str                      = "stat_arb",
        universe: Optional[List[str]]      = None,
        params:   Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        merged = {**self.DEFAULT_PARAMS, **(params or {})}
        super().__init__(name=name, universe=universe or [], params=merged, **kwargs)

        self.pca_components      = self.params["pca_components"]
        self.pca_variance_thresh = self.params["pca_variance_thresh"]
        self.pca_window          = self.params["pca_window"]
        self.use_kalman          = self.params["use_kalman"]
        self.entry_z             = self.params["entry_z"]
        self.exit_z              = self.params["exit_z"]
        self.stop_z              = self.params["stop_z"]
        self.zscore_window       = self.params["zscore_window"]
        self.vol_target          = self.params["vol_target"]
        self.refit_interval      = self.params["refit_interval"]
        self.smooth_span         = self.params["smooth_span"]
        self.dollar_neutral      = self.params["dollar_neutral"]
        self.ou_min_hl           = self.params["ou_min_halflife"]
        self.ou_max_hl           = self.params["ou_max_halflife"]

        # 모듈 초기화
        self.pca_extractor = PCAResidualExtractor(
            n_components=self.pca_components,
            window=self.pca_window,
            variance_thresh=self.pca_variance_thresh,
        )
        self.kalman_hedge = KalmanFilterHedge(
            delta=self.params["kalman_delta"]
        )
        self.ou_estimator = OUEstimator()

        # 학습 결과 캐시
        self._residuals:    Optional[pd.DataFrame]       = None
        self._ou_params:    Dict[str, OUParams]          = {}
        self._kf_betas:     Dict[str, pd.Series]         = {}
        self._zscore_hist:  Dict[str, pd.Series]         = {}
        self._days_since_fit: int = 0

    # ══════════════════════════════════════════
    # 학습
    # ══════════════════════════════════════════

    def fit(
        self,
        features: pd.DataFrame,
        **kwargs: Any,
    ) -> "StatisticalArbitrageStrategy":
        """
        PCA 학습 + OU 파라미터 추정 + Kalman Filter 실행
        """
        self.logger.info("[%s] StatArb 학습 시작...", self.name)
        prices_wide = self._to_wide(features)

        if prices_wide.empty or len(prices_wide) < self.MIN_HISTORY:
            self.logger.warning("[%s] 데이터 부족 - fit 스킵", self.name)
            return self

        returns = prices_wide.pct_change().dropna()

        # ── PCA 학습 ────────────────────────────
        try:
            self.pca_extractor.fit(returns.iloc[-self.pca_window:])
            residuals = self.pca_extractor.transform(returns)
            self._residuals = residuals.cumsum()   # 잔차 누적합 → mean-reverting 시계열
        except Exception as e:
            self.logger.error("[%s] PCA 실패: %s", self.name, e)
            return self

        # ── OU 파라미터 추정 ─────────────────────
        self._ou_params.clear()
        self._kf_betas.clear()

        for ticker in self._residuals.columns:
            resid_series = self._residuals[ticker].dropna()
            ou           = OUEstimator.fit(resid_series)

            # 유효성 필터
            if ou.is_valid and self.ou_min_hl <= ou.half_life <= self.ou_max_hl:
                self._ou_params[ticker] = ou
            else:
                ou.is_valid = False
                self._ou_params[ticker] = ou

        valid_count = sum(1 for p in self._ou_params.values() if p.is_valid)
        self.logger.info(
            "[%s] OU 추정 완료: %d/%d 종목 유효",
            self.name, valid_count, len(self._ou_params)
        )

        # ── Z-score 이력 계산 ────────────────────
        self._compute_zscore_history()

        self._is_fitted      = True
        self._days_since_fit = 0
        return self

    def _compute_zscore_history(self) -> None:
        """잔차 시계열의 Z-score 이력 계산"""
        if self._residuals is None:
            return
        self._zscore_hist.clear()
        for ticker, resid in self._residuals.items():
            mu  = resid.rolling(self.zscore_window, min_periods=self.zscore_window // 2).mean()
            std = resid.rolling(self.zscore_window, min_periods=self.zscore_window // 2).std()
            zscore = ((resid - mu) / std.replace(0, np.nan)).dropna()
            self._zscore_hist[ticker] = zscore

    # ══════════════════════════════════════════
    # 신호 생성
    # ══════════════════════════════════════════

    def _ticker_signal(self, ticker: str) -> Signal:
        """단일 종목 잔차 Z-score 기반 신호"""
        ou = self._ou_params.get(ticker)
        if ou is None or not ou.is_valid:
            return self._flat_signal(f"{ticker}_invalid_ou")

        zscore_series = self._zscore_hist.get(ticker)
        if zscore_series is None or zscore_series.empty:
            return self._flat_signal(f"{ticker}_no_zscore")

        current_z = float(zscore_series.iloc[-1])
        if np.isnan(current_z):
            return self._flat_signal(f"{ticker}_nan_zscore")

        # OU 기반 동적 진입 밴드 (고정 entry_z 보완)
        ou_band   = ou.entry_band
        eff_entry = max(self.entry_z, ou_band * 0.5)

        # 신호 결정
        if abs(current_z) > self.stop_z:
            return Signal(
                signal=0.0, confidence=0.1, direction=Direction.FLAT,
                metadata={"zscore": round(current_z, 4), "trigger": "stop",
                          "ticker": ticker, "half_life": ou.half_life},
            )

        if abs(current_z) > eff_entry:
            raw_sig   = -np.sign(current_z) * min(abs(current_z) / self.stop_z, 1.0)
            direction = Direction.SHORT if current_z > 0 else Direction.LONG
            # 반감기 기반 신뢰도: 짧을수록 고신뢰
            hl_factor  = min(1.0, 10.0 / max(ou.half_life, 1))
            confidence = 0.5 + 0.3 * abs(raw_sig) + 0.2 * hl_factor
            trigger    = "entry"

        elif abs(current_z) < self.exit_z:
            raw_sig    = 0.0
            direction  = Direction.FLAT
            confidence = 0.6
            trigger    = "exit"

        else:
            raw_sig    = -np.sign(current_z) * 0.2
            direction  = Direction.SHORT if current_z > 0 else Direction.LONG
            confidence = 0.25
            trigger    = "hold"

        # 변동성 스케일링
        resid        = self._residuals[ticker].dropna() if self._residuals is not None else pd.Series()
        resid_ret    = resid.pct_change().dropna()
        rv           = self._realised_vol(resid_ret, window=21) if len(resid_ret) > 21 else pd.Series([0.15])
        rv_val       = float(rv.iloc[-1]) if not rv.empty and not np.isnan(rv.iloc[-1]) else 0.15
        sized        = self.volatility_scaled_size(raw_sig, max(rv_val, 0.005), self.vol_target)

        return Signal(
            signal=self._normalise_signal(sized),
            confidence=self._clip_confidence(confidence),
            direction=direction,
            metadata={
                "zscore":      round(current_z, 4),
                "trigger":     trigger,
                "ticker":      ticker,
                "ou_theta":    round(ou.theta, 4),
                "ou_mu":       round(ou.mu, 4),
                "ou_sigma":    round(ou.sigma, 4),
                "half_life":   round(ou.half_life, 2),
                "entry_band":  round(eff_entry, 4),
                "resid_vol":   round(rv_val, 4),
            },
        )

    def generate_signal(
        self,
        features: pd.DataFrame,
        ticker:   str,
        **kwargs: Any,
    ) -> Signal:
        if not self._is_fitted:
            return self._flat_signal("not_fitted")
        return self._ticker_signal(ticker)

    def generate_portfolio_signals(
        self,
        features:  pd.DataFrame,
        universe:  Optional[List[str]] = None,
        **kwargs:  Any,
    ) -> PortfolioSignal:
        """포트폴리오 수준 StatArb 신호"""
        tickers = universe or self.universe or (
            list(self._ou_params.keys()) if self._ou_params else []
        )

        if not self._is_fitted:
            self.logger.warning("[%s] fit()을 먼저 실행하세요.", self.name)
            return PortfolioSignal(
                signals={t: self._flat_signal("not_fitted") for t in tickers},
                strategy_name=self.name,
            )

        # 재학습 체크
        self._days_since_fit += 1
        if self._days_since_fit >= self.refit_interval:
            self.logger.info("[%s] 재학습 실행 (days=%d)", self.name, self._days_since_fit)
            self.fit(features)

        signals: Dict[str, Signal] = {}
        for ticker in (tickers or list(self._ou_params.keys())):
            signals[ticker] = self._ticker_signal(ticker)

        # ── 달러 중립화 ──────────────────────────
        if self.dollar_neutral:
            signals = self._dollar_neutralise(signals)

        n_long  = sum(1 for s in signals.values() if s.direction == Direction.LONG)
        n_short = sum(1 for s in signals.values() if s.direction == Direction.SHORT)
        n_valid = sum(1 for p in self._ou_params.values() if p.is_valid)
        net_exp = sum(s.signal for s in signals.values())

        return PortfolioSignal(
            signals=signals,
            strategy_name=self.name,
            metadata={
                "n_valid_ou":     n_valid,
                "n_long":         n_long,
                "n_short":        n_short,
                "net_exposure":   round(net_exp, 4),
                "dollar_neutral": self.dollar_neutral,
                "pca_components": self.pca_extractor.n_components,
                "days_since_fit": self._days_since_fit,
            },
        )

    # ══════════════════════════════════════════
    # 달러 중립화
    # ══════════════════════════════════════════

    def _dollar_neutralise(
        self,
        signals: Dict[str, Signal],
    ) -> Dict[str, Signal]:
        """
        롱-숏 달러 노출 중립화
        총 롱 합계 = |총 숏 합계| 가 되도록 비례 조정
        """
        long_sum  = sum(s.signal for s in signals.values() if s.signal > 0)
        short_sum = abs(sum(s.signal for s in signals.values() if s.signal < 0))

        if long_sum == 0 or short_sum == 0:
            return signals

        neutralised = {}
        for ticker, sig in signals.items():
            if sig.signal > 0:
                scale = min(long_sum, short_sum) / long_sum
                new_s = sig.signal * scale
            elif sig.signal < 0:
                scale = min(long_sum, short_sum) / short_sum
                new_s = sig.signal * scale
            else:
                new_s = 0.0

            neutralised[ticker] = Signal(
                signal=self._normalise_signal(new_s),
                confidence=sig.confidence,
                direction=sig.direction,
                metadata={**sig.metadata, "dollar_neutral_scale": round(scale if sig.signal != 0 else 1.0, 4)},
            )
        return neutralised

    # ══════════════════════════════════════════
    # 분석 유틸리티
    # ══════════════════════════════════════════

    def get_ou_summary(self) -> pd.DataFrame:
        """OU 파라미터 요약 DataFrame"""
        rows = []
        for ticker, ou in self._ou_params.items():
            rows.append({
                "ticker":     ticker,
                "theta":      ou.theta,
                "mu":         ou.mu,
                "sigma":      ou.sigma,
                "half_life":  ou.half_life,
                "entry_band": ou.entry_band if ou.is_valid else np.nan,
                "is_valid":   ou.is_valid,
            })
        return pd.DataFrame(rows).sort_values("half_life") if rows else pd.DataFrame()

    def get_zscore_snapshot(self) -> pd.Series:
        """현재 시점의 모든 종목 Z-score"""
        snapshot = {}
        for ticker, zs in self._zscore_hist.items():
            if not zs.empty:
                snapshot[ticker] = round(float(zs.iloc[-1]), 4)
        return pd.Series(snapshot, name="zscore").sort_values()

    def pca_explained_variance(self) -> Optional[pd.Series]:
        """PCA 설명 분산 비율"""
        if self.pca_extractor._pca is None:
            return None
        ratios = self.pca_extractor._pca.explained_variance_ratio_
        return pd.Series(
            ratios,
            index=[f"PC{i+1}" for i in range(len(ratios))],
            name="explained_variance_ratio",
        )

    # ══════════════════════════════════════════
    # 내부 헬퍼
    # ══════════════════════════════════════════

    def _to_wide(self, features: pd.DataFrame) -> pd.DataFrame:
        """feature DataFrame → Wide-format"""
        price_col = "adj_close" if "adj_close" in features.columns else "close"

        if isinstance(features.index, pd.MultiIndex):
            idx_names    = features.index.names
            ticker_level = 0 if idx_names[0] != "date" else 1
            tickers      = features.index.get_level_values(ticker_level).unique()
            wide = {}
            for ticker in tickers:
                subset = features.xs(ticker, level=ticker_level)
                if price_col in subset.columns:
                    wide[ticker] = subset[price_col]
            return pd.DataFrame(wide)

        # Wide-format (컬럼이 ticker)
        if price_col not in features.columns:
            return features

        return features


# ──────────────────────────────────────────────
# 동작 테스트
# ──────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    np.random.seed(99)

    dates   = pd.date_range("2020-01-01", periods=700, freq="B")
    n       = len(dates)
    tickers = [f"STK_{i:02d}" for i in range(15)]

    # 공통 팩터 + 개별 노이즈 시뮬레이션
    market   = np.cumsum(np.random.randn(n) * 0.008)
    sector   = np.cumsum(np.random.randn(n) * 0.005)

    prices = {}
    for tk in tickers:
        b_m  = np.random.uniform(0.5, 1.5)
        b_s  = np.random.uniform(0.0, 0.8)
        idio = np.cumsum(np.random.randn(n) * 0.004)  # 평균회귀 성질 부여
        p    = 100 * np.exp(b_m * market + b_s * sector + idio)
        prices[tk] = p

    features = pd.DataFrame(prices, index=dates)
    features["close"] = features["STK_00"]

    strat = StatisticalArbitrageStrategy(
        name="stat_arb_test",
        universe=tickers,
        params={
            "pca_components":  3,
            "pca_window":      252,
            "entry_z":         1.8,
            "ou_max_halflife": 50.0,
        },
    )

    strat.fit(features)

    print("\n" + "=" * 65)
    print("StatisticalArbitrageStrategy 테스트 결과")
    print("=" * 65)

    print("\n[OU 파라미터 요약]")
    print(strat.get_ou_summary().to_string(index=False))

    print("\n[현재 Z-score]")
    print(strat.get_zscore_snapshot().to_string())

    if strat.pca_explained_variance() is not None:
        print("\n[PCA 설명 분산]")
        print(strat.pca_explained_variance().to_string())

    port = strat.generate_portfolio_signals(features, universe=tickers)
    df   = port.to_dataframe()
    print("\n[포트폴리오 신호 (상위 10)]")
    print(df[["signal", "confidence", "direction", "zscore", "half_life"]].head(10).to_string())
    print(f"\nMetadata: {port.metadata}")
