"""
strategies/mean_reversion/pairs_trading.py

페어 트레이딩 (Pairs Trading)
- Engle-Granger 2단계 공적분 검정
- OLS 헤지 비율 동적 추정 (롤링 OLS)
- 스프레드 Z-score 기반 진입/청산
- 페어 유효성 모니터링 (공적분 붕괴 감지)
"""


from __future__ import annotations
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import logging
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
from statsmodels.tsa.stattools import adfuller, coint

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
warnings.filterwarnings("ignore", category=FutureWarning)


# ──────────────────────────────────────────────
# 페어 메타데이터
# ──────────────────────────────────────────────

@dataclass
class PairInfo:
    """단일 페어의 공적분 분석 결과"""
    ticker_y:       str
    ticker_x:       str
    hedge_ratio:    float             # β (y = α + β·x + ε)
    intercept:      float             # α
    coint_pvalue:   float             # Engle-Granger p-value
    adf_pvalue:     float             # 잔차 ADF 검정 p-value
    half_life:      float             # 평균회귀 반감기 (거래일)
    spread_mean:    float             # 스프레드 평균
    spread_std:     float             # 스프레드 표준편차
    r_squared:      float             # OLS R²
    is_valid:       bool              # 유효 페어 여부
    last_updated:   pd.Timestamp = field(default_factory=pd.Timestamp.utcnow)
    metadata:       Dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        return (
            f"PairInfo({self.ticker_y}/{self.ticker_x} "
            f"β={self.hedge_ratio:.3f} "
            f"hl={self.half_life:.1f}d "
            f"valid={self.is_valid})"
        )


# ──────────────────────────────────────────────
# 공적분 검정 & 헤지 비율 추정
# ──────────────────────────────────────────────

class CointegrationAnalyzer:
    """Engle-Granger 공적분 분석 유틸리티"""

    def __init__(
        self,
        coint_pvalue_threshold: float = 0.05,
        adf_pvalue_threshold:   float = 0.05,
        min_half_life:          float = 5.0,    # 거래일
        max_half_life:          float = 126.0,  # 거래일 (약 6개월)
    ) -> None:
        self.coint_pvalue_threshold = coint_pvalue_threshold
        self.adf_pvalue_threshold   = adf_pvalue_threshold
        self.min_half_life          = min_half_life
        self.max_half_life          = max_half_life

    def fit_pair(
        self,
        y: pd.Series,
        x: pd.Series,
    ) -> PairInfo:
        """
        Engle-Granger 2단계 공적분 검정 + OLS 헤지 비율

        단계
        ----
        1. OLS 회귀: y = α + β·x + ε
        2. 잔차 ε에 ADF 검정 (단위근 없음 = 공적분)
        3. statsmodels coint() 추가 검증
        4. 반감기 계산: AR(1) 모형 기반
        """
        ticker_y = y.name or "Y"
        ticker_x = x.name or "X"

        # 정렬 및 결측치 제거
        df      = pd.concat([y, x], axis=1).dropna()
        y_clean = df.iloc[:, 0]
        x_clean = df.iloc[:, 1]

        if len(df) < 60:
            return self._invalid_pair(ticker_y, ticker_x, "insufficient_data")

        # ── OLS 회귀 ────────────────────────────
        X_mat   = add_constant(x_clean.values)
        model   = OLS(y_clean.values, X_mat).fit()
        alpha   = float(model.params[0])
        beta    = float(model.params[1])
        r2      = float(model.rsquared)
        spread  = y_clean - (alpha + beta * x_clean)

        # ── ADF 검정 (잔차) ──────────────────────
        try:
            adf_result = adfuller(spread.dropna(), autolag="AIC")
            adf_pval   = float(adf_result[1])
        except Exception:
            adf_pval = 1.0

        # ── Engle-Granger 공적분 검정 ────────────
        try:
            _, eg_pval, _ = coint(y_clean, x_clean)
            eg_pval       = float(eg_pval)
        except Exception:
            eg_pval = 1.0

        # ── 반감기 계산 ──────────────────────────
        half_life = self._calc_half_life(spread)

        # ── 유효성 판단 ──────────────────────────
        is_valid = (
            adf_pval  < self.adf_pvalue_threshold   and
            eg_pval   < self.coint_pvalue_threshold  and
            self.min_half_life <= half_life <= self.max_half_life
        )

        return PairInfo(
            ticker_y=ticker_y,
            ticker_x=ticker_x,
            hedge_ratio=beta,
            intercept=alpha,
            coint_pvalue=round(eg_pval, 4),
            adf_pvalue=round(adf_pval, 4),
            half_life=round(half_life, 2),
            spread_mean=round(float(spread.mean()), 6),
            spread_std=round(float(spread.std()), 6),
            r_squared=round(r2, 4),
            is_valid=is_valid,
            metadata={
                "n_obs":      len(df),
                "adf_stat":   round(float(adf_result[0]), 4) if adf_pval < 1.0 else None,
            },
        )

    @staticmethod
    def _calc_half_life(spread: pd.Series) -> float:
        """AR(1) 기반 평균회귀 반감기 (거래일)"""
        spread_lag  = spread.shift(1).dropna()
        delta       = spread.diff().dropna()
        common      = spread_lag.index.intersection(delta.index)
        if len(common) < 10:
            return np.inf

        try:
            ols     = OLS(delta[common].values, add_constant(spread_lag[common].values)).fit()
            rho     = float(ols.params[1])
            if rho >= 0 or np.isnan(rho):
                return np.inf
            return float(-np.log(2) / rho)
        except Exception:
            return np.inf

    @staticmethod
    def _invalid_pair(
        ticker_y: str,
        ticker_x: str,
        reason:   str,
    ) -> PairInfo:
        return PairInfo(
            ticker_y=ticker_y,
            ticker_x=ticker_x,
            hedge_ratio=1.0,
            intercept=0.0,
            coint_pvalue=1.0,
            adf_pvalue=1.0,
            half_life=np.inf,
            spread_mean=0.0,
            spread_std=1.0,
            r_squared=0.0,
            is_valid=False,
            metadata={"reason": reason},
        )

    def rolling_hedge_ratio(
        self,
        y:      pd.Series,
        x:      pd.Series,
        window: int = 63,
    ) -> pd.Series:
        """
        롤링 OLS 헤지 비율 (동적 헤지)

        Returns
        -------
        pd.Series : 날짜별 β
        """
        betas = []
        idx   = []

        for i in range(window, len(y) + 1):
            y_w = y.iloc[i - window: i]
            x_w = x.iloc[i - window: i]

            df_w = pd.concat([y_w, x_w], axis=1).dropna()
            if len(df_w) < window // 2:
                betas.append(np.nan)
            else:
                try:
                    m   = OLS(df_w.iloc[:, 0].values, add_constant(df_w.iloc[:, 1].values)).fit()
                    betas.append(float(m.params[1]))
                except Exception:
                    betas.append(np.nan)
            idx.append(y.index[i - 1])

        return pd.Series(betas, index=idx, name="hedge_ratio")


# ──────────────────────────────────────────────
# 메인 전략 클래스
# ──────────────────────────────────────────────

class PairsTradingStrategy(BaseStrategy, SignalSmoothingMixin, PositionSizingMixin):
    """
    Engle-Granger 공적분 기반 페어 트레이딩

    동작 흐름
    ---------
    1. fit() 단계: 후보 페어 공적분 검정 → 유효 페어 선별
    2. generate_signal() 단계:
       a. 현재 스프레드 계산
       b. Z-score = (spread - μ) / σ
       c. |Z| > entry_z  → 진입 신호
          |Z| < exit_z   → 청산 신호
          |Z| > stop_z   → 손절 (공적분 붕괴)
    3. 헤지 비율은 롤링 OLS로 동적 업데이트

    입력 DataFrame 컬럼
    --------------------
    필수 : 'close' 또는 'adj_close'
    형식 : Wide-format (columns = ticker) 또는 MultiIndex
    """

    STRATEGY_TYPE    = StrategyType.MEAN_REVERSION
    REQUIRED_COLUMNS = ["close"]
    MIN_HISTORY      = 252

    DEFAULT_PARAMS: Dict[str, Any] = {
        "formation_window":   252,    # 공적분 추정 윈도우 (거래일)
        "rolling_hedge":      True,   # 동적 헤지 비율 여부
        "rolling_window":     63,     # 롤링 OLS 윈도우
        "entry_z":            2.0,    # 진입 Z-score (1.5→2.0: 고확신 신호만)
        "exit_z":             0.5,    # 청산 Z-score 임계값
        "stop_z":             3.0,    # 손절 Z-score (2.5→3.0: 정상 범위 허용)
        "zscore_window":      21,     # Z-score 롤링 윈도우
        "coint_pvalue":       0.05,   # 공적분 p-value (0.10→0.05: 통계적 엄격성 강화)
        "min_half_life":      5.0,    # 최소 반감기 (3→5: 너무 빠른 반감기 제외)
        "max_half_life":      60.0,   # 최대 반감기 (63→60: 실질 회귀 가능 기간)
        "refit_interval":     63,     # 재학습 주기 (거래일)
        "vol_target":         0.08,   # 변동성 타겟 (0.10→0.08: 보수적 포지션)
        "max_pairs":          3,      # 최대 활성 페어 수 (20→3: 최우량 페어만)
        "smooth_span":        3,      # 신호 스무딩 (2→3: 안정적 신호)
        "max_holding_days":   20,     # 최대 보유 기간 (거래일): 시간 손절
        "min_r_squared":      0.80,   # 최소 OLS R² (0.70→0.80: 고품질 페어만)
    }

    def __init__(
        self,
        name:          str                       = "pairs_trading",
        pair_list:     Optional[List[Tuple[str, str]]] = None,
        universe:      Optional[List[str]]       = None,
        params:        Optional[Dict[str, Any]]  = None,
        **kwargs:      Any,
    ) -> None:
        merged = {**self.DEFAULT_PARAMS, **(params or {})}
        super().__init__(name=name, universe=universe or [], params=merged, **kwargs)

        self.pair_list         = pair_list or []   # [(y, x), ...] 고정 페어
        self.formation_window  = self.params["formation_window"]
        self.rolling_hedge     = self.params["rolling_hedge"]
        self.rolling_window    = self.params["rolling_window"]
        self.entry_z           = self.params["entry_z"]
        self.exit_z            = self.params["exit_z"]
        self.stop_z            = self.params["stop_z"]
        self.zscore_window     = self.params["zscore_window"]
        self.refit_interval    = self.params["refit_interval"]
        self.vol_target        = self.params["vol_target"]
        self.max_pairs         = self.params["max_pairs"]
        self.smooth_span       = self.params["smooth_span"]
        self.max_holding_days  = self.params.get("max_holding_days", 15)
        self.min_r_squared     = self.params.get("min_r_squared", 0.70)
        # 페어별 진입 날짜 추적 (시간 손절용)
        self._entry_date: Dict[Tuple[str, str], Optional[pd.Timestamp]] = {}

        # 공적분 분석기
        self.analyzer = CointegrationAnalyzer(
            coint_pvalue_threshold=self.params["coint_pvalue"],
            min_half_life=self.params["min_half_life"],
            max_half_life=self.params["max_half_life"],
        )

        # 학습된 페어 정보 캐시
        self._pair_info:  Dict[Tuple[str, str], PairInfo] = {}
        self._hedge_ratios: Dict[Tuple[str, str], pd.Series] = {}
        self._fit_date:   Optional[pd.Timestamp] = None
        self._days_since_fit: int = 0

    # ══════════════════════════════════════════
    # 학습 (공적분 검정)
    # ══════════════════════════════════════════

    def fit(
        self,
        features: pd.DataFrame,
        **kwargs: Any,
    ) -> "PairsTradingStrategy":
        """
        후보 페어 공적분 검정 수행

        Parameters
        ----------
        features : Wide-format DataFrame (columns = ticker, index = date)
                   또는 MultiIndex (ticker, date)
        """
        self.logger.info("[%s] 공적분 검정 시작...", self.name)
        prices_wide = self._to_wide(features)

        if prices_wide.empty:
            self.logger.warning("[%s] 가격 데이터 없음 - fit 스킵", self.name)
            return self

        # 후보 페어 생성
        candidates = self.pair_list if self.pair_list else self._generate_candidates(prices_wide)
        self.logger.info("[%s] 후보 페어 수: %d", self.name, len(candidates))

        self._pair_info.clear()
        self._hedge_ratios.clear()
        valid_count = 0

        for (ty, tx) in candidates:
            if ty not in prices_wide.columns or tx not in prices_wide.columns:
                continue

            y = prices_wide[ty].dropna()
            x = prices_wide[tx].dropna()
            # 공통 인덱스 최근 formation_window 기간
            common = y.index.intersection(x.index)[-self.formation_window:]
            if len(common) < 60:
                continue

            pair_info = self.analyzer.fit_pair(y[common].rename(ty), x[common].rename(tx))
            self._pair_info[(ty, tx)] = pair_info

            # R² 품질 필터 추가: 낮은 설명력 페어 제외
            if pair_info.is_valid and pair_info.r_squared < self.min_r_squared:
                pair_info.is_valid = False

            if pair_info.is_valid:
                valid_count += 1
                # 롤링 헤지 비율 계산
                if self.rolling_hedge:
                    self._hedge_ratios[(ty, tx)] = self.analyzer.rolling_hedge_ratio(
                        y[common], x[common], window=self.rolling_window
                    )

        # ── 상위 max_pairs 페어만 활성화 (R² 내림차순 + 반감기 오름차순) ──
        if valid_count > self.max_pairs:
            valid_pairs = [
                (key, info) for key, info in self._pair_info.items() if info.is_valid
            ]
            # R² 높고 반감기 짧은 순으로 정렬 → 최우량 max_pairs 개만 유지
            valid_pairs.sort(key=lambda kv: (-kv[1].r_squared, kv[1].half_life))
            keep_keys = {kv[0] for kv in valid_pairs[:self.max_pairs]}
            for key, info in self._pair_info.items():
                if info.is_valid and key not in keep_keys:
                    info.is_valid = False
                    if key in self._hedge_ratios:
                        del self._hedge_ratios[key]
            valid_count = min(valid_count, self.max_pairs)

        self._is_fitted  = True
        self._fit_date   = prices_wide.index[-1]
        self._days_since_fit = 0

        self.logger.info(
            "[%s] 공적분 검정 완료: %d/%d 페어 유효 (최대 %d 활성화)",
            self.name, valid_count, len(candidates), self.max_pairs,
        )
        return self

    # ══════════════════════════════════════════
    # 스프레드 & Z-score 계산
    # ══════════════════════════════════════════

    def _compute_spread(
        self,
        y:        pd.Series,
        x:        pd.Series,
        pair_key: Tuple[str, str],
    ) -> pd.Series:
        """
        스프레드 시계열 계산
        spread = y - (α + β·x)
        β는 롤링 OLS 또는 고정값 사용
        """
        pair_info = self._pair_info[pair_key]

        if self.rolling_hedge and pair_key in self._hedge_ratios:
            beta_series = self._hedge_ratios[pair_key].reindex(y.index, method="ffill")
        else:
            beta_series = pd.Series(pair_info.hedge_ratio, index=y.index)

        alpha   = pair_info.intercept
        spread  = y - (alpha + beta_series * x)
        return spread.dropna()

    def _compute_zscore(
        self,
        spread: pd.Series,
    ) -> pd.Series:
        """롤링 Z-score"""
        mu  = spread.rolling(self.zscore_window, min_periods=self.zscore_window // 2).mean()
        std = spread.rolling(self.zscore_window, min_periods=self.zscore_window // 2).std()
        return ((spread - mu) / std.replace(0, np.nan)).dropna()

    # ══════════════════════════════════════════
    # BaseStrategy 구현
    # ══════════════════════════════════════════

    def generate_signal(
        self,
        features: pd.DataFrame,
        ticker:   str,
        **kwargs: Any,
    ) -> Signal:
        """
        단일 종목 신호 (해당 종목이 포함된 모든 유효 페어의 평균)
        pair_key 를 kwargs로 전달하면 특정 페어 신호만 반환
        """
        if not self._is_fitted:
            self.logger.warning("[%s] fit()을 먼저 실행하세요.", self.name)
            return self._flat_signal("not_fitted")

        pair_key: Optional[Tuple[str, str]] = kwargs.get("pair_key")
        if pair_key:
            return self._single_pair_signal(features, pair_key)

        # ticker가 포함된 모든 유효 페어의 신호 평균
        related_signals = []
        prices_wide = self._to_wide(features)

        for (ty, tx), pair_info in self._pair_info.items():
            if not pair_info.is_valid:
                continue
            if ticker not in (ty, tx):
                continue
            if ty not in prices_wide.columns or tx not in prices_wide.columns:
                continue

            sig = self._single_pair_signal(features, (ty, tx))
            # ticker가 x 포지션이면 신호 반전
            if ticker == tx:
                sig = Signal(
                    signal=-sig.signal,
                    confidence=sig.confidence,
                    direction=Direction.SHORT if sig.direction == Direction.LONG
                              else (Direction.LONG if sig.direction == Direction.SHORT
                                    else Direction.FLAT),
                    metadata=sig.metadata,
                )
            related_signals.append(sig)

        if not related_signals:
            return self._flat_signal("no_valid_pairs")

        # 신뢰도 가중 평균
        weights = [s.confidence for s in related_signals]
        total_w = sum(weights) or 1.0
        avg_sig = sum(s.signal * w for s, w in zip(related_signals, weights)) / total_w
        avg_conf = sum(w for w in weights) / len(weights)
        direction = self._signal_to_direction(avg_sig)

        return Signal(
            signal=self._normalise_signal(avg_sig),
            confidence=self._clip_confidence(avg_conf),
            direction=direction,
            metadata={"n_pairs": len(related_signals)},
        )

    def _single_pair_signal(
        self,
        features: pd.DataFrame,
        pair_key: Tuple[str, str],
    ) -> Signal:
        """단일 페어 신호 생성"""
        pair_info = self._pair_info.get(pair_key)
        if pair_info is None or not pair_info.is_valid:
            return self._flat_signal("invalid_pair")

        ty, tx    = pair_key
        prices_wide = self._to_wide(features)

        if ty not in prices_wide.columns or tx not in prices_wide.columns:
            return self._flat_signal("ticker_not_in_features")

        y = prices_wide[ty].dropna()
        x = prices_wide[tx].dropna()

        common = y.index.intersection(x.index)
        if len(common) < self.zscore_window:
            return self._flat_signal("insufficient_overlap")

        y = y[common]
        x = x[common]

        spread  = self._compute_spread(y, x, pair_key)
        zscore  = self._compute_zscore(spread)

        if zscore.empty:
            return self._flat_signal("zscore_empty")

        current_z = float(zscore.iloc[-1])
        current_date = prices_wide.index[-1] if len(prices_wide.index) > 0 else None

        # ── 시간 손절 (max_holding_days) ─────────
        entry_date = self._entry_date.get(pair_key)
        if entry_date is not None and current_date is not None:
            try:
                days_held = (pd.Timestamp(current_date) - pd.Timestamp(entry_date)).days
                if days_held >= self.max_holding_days:
                    self._entry_date[pair_key] = None
                    return Signal(
                        signal=0.0,
                        confidence=0.3,
                        direction=Direction.FLAT,
                        metadata={
                            "zscore":    round(current_z, 4),
                            "trigger":   "time_stop",
                            "pair":      f"{ty}/{tx}",
                            "days_held": days_held,
                        },
                    )
            except Exception:
                pass

        # ── 신호 결정 로직 ────────────────────
        if abs(current_z) > self.stop_z:
            # 공적분 붕괴 의심 → 청산 (신뢰도 낮음)
            self._entry_date[pair_key] = None
            return Signal(
                signal=0.0,
                confidence=0.1,
                direction=Direction.FLAT,
                metadata={
                    "zscore":       round(current_z, 4),
                    "trigger":      "stop_loss",
                    "pair":         f"{ty}/{tx}",
                    "half_life":    pair_info.half_life,
                },
            )

        if abs(current_z) > self.entry_z:
            # 진입: z > 0 → y 고평가 → y 매도, x 매수 (신호 음수)
            #        z < 0 → y 저평가 → y 매수, x 매도 (신호 양수)
            raw_sig   = -np.sign(current_z) * min(abs(current_z) / self.stop_z, 1.0)
            direction = Direction.SHORT if current_z > 0 else Direction.LONG
            # 진입 날짜 기록 (최초 진입 시만)
            if self._entry_date.get(pair_key) is None and current_date is not None:
                self._entry_date[pair_key] = pd.Timestamp(current_date)
            # 반감기 기반 신뢰도 조정 (짧을수록 빠른 회귀 → 높은 신뢰)
            hl_factor  = min(1.0, 20.0 / max(pair_info.half_life, 1))
            confidence = 0.5 + 0.3 * abs(raw_sig) + 0.2 * hl_factor
            trigger    = "entry"

        elif abs(current_z) < self.exit_z:
            # 청산 구간
            self._entry_date[pair_key] = None
            raw_sig    = 0.0
            direction  = Direction.FLAT
            confidence = 0.6
            trigger    = "exit"

        else:
            # 관망 구간
            raw_sig    = -np.sign(current_z) * 0.3
            direction  = Direction.SHORT if current_z > 0 else Direction.LONG
            confidence = 0.3
            trigger    = "hold"

        # 변동성 스케일링
        spread_returns = spread.pct_change().dropna()
        rv = self._realised_vol(spread_returns, window=21)
        rv_val = float(rv.iloc[-1]) if not rv.empty and not np.isnan(rv.iloc[-1]) else 0.15
        sized  = self.volatility_scaled_size(raw_sig, max(rv_val, 0.005), self.vol_target)

        return Signal(
            signal=self._normalise_signal(sized),
            confidence=self._clip_confidence(confidence),
            direction=direction,
            metadata={
                "zscore":           round(current_z, 4),
                "trigger":          trigger,
                "pair":             f"{ty}/{tx}",
                "hedge_ratio":      round(pair_info.hedge_ratio, 4),
                "half_life":        pair_info.half_life,
                "coint_pvalue":     pair_info.coint_pvalue,
                "spread_vol":       round(rv_val, 4),
                "entry_z":          self.entry_z,
                "exit_z":           self.exit_z,
            },
        )

    def generate_portfolio_signals(
        self,
        features:  pd.DataFrame,
        universe:  Optional[List[str]] = None,
        **kwargs:  Any,
    ) -> PortfolioSignal:
        """
        모든 유효 페어에 대한 포트폴리오 신호

        Returns
        -------
        PortfolioSignal : 페어 키(y_x)를 ticker로 사용
        """
        if not self._is_fitted:
            self.logger.warning("[%s] fit()을 먼저 실행하세요.", self.name)
            all_tickers = universe or self.universe
            return PortfolioSignal(
                signals={t: self._flat_signal("not_fitted") for t in all_tickers},
                strategy_name=self.name,
            )

        # 재학습 체크
        self._days_since_fit += 1
        if self._days_since_fit >= self.refit_interval:
            self.logger.info("[%s] 재학습 실행 (days=%d)", self.name, self._days_since_fit)
            self.fit(features)

        signals: Dict[str, Signal] = {}
        valid_pairs = [
            (k, v) for k, v in self._pair_info.items()
            if v.is_valid
        ][:self.max_pairs]

        for pair_key, _ in valid_pairs:
            ty, tx    = pair_key
            pair_label = f"{ty}__{tx}"
            sig        = self._single_pair_signal(features, pair_key)
            signals[pair_label] = sig

        if not signals:
            return PortfolioSignal(
                signals={"no_pairs": self._flat_signal("no_valid_pairs")},
                strategy_name=self.name,
            )

        n_long  = sum(1 for s in signals.values() if s.direction == Direction.LONG)
        n_short = sum(1 for s in signals.values() if s.direction == Direction.SHORT)

        return PortfolioSignal(
            signals=signals,
            strategy_name=self.name,
            metadata={
                "n_valid_pairs":  len(valid_pairs),
                "n_long":         n_long,
                "n_short":        n_short,
                "entry_z":        self.entry_z,
                "exit_z":         self.exit_z,
                "days_since_fit": self._days_since_fit,
            },
        )

    # ══════════════════════════════════════════
    # 페어 분석 유틸리티
    # ══════════════════════════════════════════

    def get_valid_pairs(self) -> List[PairInfo]:
        """유효한 페어 목록 반환"""
        return [v for v in self._pair_info.values() if v.is_valid]

    def get_pair_summary(self) -> pd.DataFrame:
        """전체 페어 분석 결과 요약 DataFrame"""
        rows = []
        for (ty, tx), info in self._pair_info.items():
            rows.append({
                "pair":          f"{ty}/{tx}",
                "ticker_y":      ty,
                "ticker_x":      tx,
                "hedge_ratio":   info.hedge_ratio,
                "half_life":     info.half_life,
                "coint_pvalue":  info.coint_pvalue,
                "adf_pvalue":    info.adf_pvalue,
                "r_squared":     info.r_squared,
                "is_valid":      info.is_valid,
            })
        return pd.DataFrame(rows).sort_values("coint_pvalue") if rows else pd.DataFrame()

    def spread_zscore_history(
        self,
        features:  pd.DataFrame,
        pair_key:  Tuple[str, str],
    ) -> pd.DataFrame:
        """특정 페어의 스프레드 & Z-score 이력 반환"""
        if pair_key not in self._pair_info:
            raise ValueError(f"페어 {pair_key}가 없습니다. fit()을 먼저 실행하세요.")

        prices_wide = self._to_wide(features)
        ty, tx      = pair_key
        y = prices_wide[ty].dropna()
        x = prices_wide[tx].dropna()
        common = y.index.intersection(x.index)
        y, x   = y[common], x[common]

        spread = self._compute_spread(y, x, pair_key)
        zscore = self._compute_zscore(spread)

        return pd.DataFrame({"spread": spread, "zscore": zscore}).dropna()

    # ══════════════════════════════════════════
    # 내부 헬퍼
    # ══════════════════════════════════════════

    def _to_wide(self, features: pd.DataFrame) -> pd.DataFrame:
        """feature DataFrame → Wide-format (index=date, columns=ticker)"""
        price_col = "adj_close" if "adj_close" in features.columns else "close"

        if isinstance(features.index, pd.MultiIndex):
            idx_names    = features.index.names
            ticker_level = 0 if idx_names[0] != "date" else 1
            date_level   = 1 - ticker_level

            tickers = features.index.get_level_values(ticker_level).unique()
            wide    = {}
            for ticker in tickers:
                subset = features.xs(ticker, level=ticker_level)
                if price_col in subset.columns:
                    wide[ticker] = subset[price_col]
            return pd.DataFrame(wide)

        # Wide-format인 경우 그대로
        if price_col in features.columns:
            # 단일 종목 컬럼이 있으면 그대로 반환
            return features[[price_col]].rename(columns={price_col: features.columns[0]}) \
                   if len(features.columns) == 1 else features

        # 컬럼이 이미 ticker인 경우
        return features

    def _generate_candidates(
        self,
        prices: pd.DataFrame,
        max_candidates: int = 100,
    ) -> List[Tuple[str, str]]:
        """
        상관계수 기반 후보 페어 자동 생성
        (상관계수 높은 페어를 우선 검정)
        """
        returns = prices.pct_change().dropna()
        corr    = returns.corr()
        tickers = list(prices.columns)

        candidates: List[Tuple[float, str, str]] = []
        for i, ty in enumerate(tickers):
            for tx in tickers[i + 1:]:
                c = abs(corr.loc[ty, tx]) if (ty in corr.index and tx in corr.columns) else 0
                candidates.append((c, ty, tx))

        # 상관계수 높은 순 정렬
        candidates.sort(reverse=True)
        return [(ty, tx) for _, ty, tx in candidates[:max_candidates]]


# ──────────────────────────────────────────────
# 동작 테스트
# ──────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    np.random.seed(42)

    dates = pd.date_range("2021-01-01", periods=600, freq="B")
    n     = len(dates)

    # 공적분 관계 있는 페어 시뮬레이션
    x_base = np.cumsum(np.random.randn(n) * 0.01) + 100
    y_base = 1.5 * x_base + np.random.randn(n) * 0.5 + 10  # 공적분 O
    z_base = np.cumsum(np.random.randn(n) * 0.01) + 80      # 독립 자산

    features = pd.DataFrame({
        "AAPL": x_base,
        "MSFT": y_base,
        "GOOG": z_base,
        "close": x_base,
    }, index=dates)

    strat = PairsTradingStrategy(
        name="pairs_test",
        pair_list=[("MSFT", "AAPL"), ("GOOG", "AAPL")],
        params={"formation_window": 300, "entry_z": 1.5, "exit_z": 0.3},
    )

    strat.fit(features)

    print("\n" + "=" * 60)
    print("PairsTradingStrategy 테스트 결과")
    print("=" * 60)
    print("\n[페어 요약]")
    print(strat.get_pair_summary().to_string(index=False))

    port = strat.generate_portfolio_signals(features)
    print("\n[포트폴리오 신호]")
    df = port.to_dataframe()
    print(df[["signal", "confidence", "direction", "zscore", "trigger"]].to_string())
    print(f"\nMetadata: {port.metadata}")
