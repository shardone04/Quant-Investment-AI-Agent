"""
strategies/factor/multi_factor.py

AQR 스타일 멀티팩터 전략
- QMJ  (Quality Minus Junk)  : Asness, Frazzini & Pedersen (2019)
- HML  (High Minus Low)      : Fama & French 가치 팩터
- SMB  (Small Minus Big)     : Fama & French 규모 팩터
- MOM  (Momentum)            : Carhart (1997)
- BAB  (Betting Against Beta): Frazzini & Pedersen (2014)

각 팩터는 독립적으로 계산되며, 상관관계 기반 결합으로 최종 신호 생성
"""


from __future__ import annotations
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import logging
import warnings
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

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
# 팩터 열거형
# ──────────────────────────────────────────────

class FactorName(str, Enum):
    QMJ = "qmj"
    HML = "hml"
    SMB = "smb"
    MOM = "mom"
    BAB = "bab"


# ──────────────────────────────────────────────
# 팩터 스코어 컨테이너
# ──────────────────────────────────────────────

@dataclass
class FactorScores:
    """단일 종목의 모든 팩터 스코어"""
    ticker:    str
    qmj:       Optional[float] = None   # 품질 (높을수록 좋음)
    hml:       Optional[float] = None   # 가치 (높을수록 저평가)
    smb:       Optional[float] = None   # 규모 (낮을수록 소형주)
    mom:       Optional[float] = None   # 모멘텀
    bab:       Optional[float] = None   # 베타 (낮을수록 저베타)
    composite: Optional[float] = None   # 최종 결합 스코어

    def to_dict(self) -> Dict[str, Optional[float]]:
        return {
            "qmj": self.qmj, "hml": self.hml, "smb": self.smb,
            "mom": self.mom, "bab": self.bab, "composite": self.composite,
        }

    def available_factors(self) -> List[str]:
        result = []
        for f in ["qmj", "hml", "smb", "mom", "bab"]:
            v = getattr(self, f)
            if v is not None and not (isinstance(v, float) and np.isnan(v)):
                result.append(f)
        return result


# ──────────────────────────────────────────────
# 개별 팩터 계산기 (독립 컴포넌트)
# ──────────────────────────────────────────────

class FactorCalculator:
    """
    AQR 스타일 팩터 점수 계산기

    입력: feature_engineering 출력 DataFrame의 컬럼들
    출력: 정규화된 팩터 스코어 [-1, 1]
    """

    # ── QMJ (Quality Minus Junk) ─────────────

    @staticmethod
    def compute_qmj(
        features: pd.DataFrame,
        ticker:   str,
    ) -> Optional[float]:
        """
        품질 팩터 (QMJ)
        수익성 + 성장성 + 안전성 + 배당성향 합산

        필요 컬럼:
        - roe, roa, gross_margin (수익성)
        - earnings_growth, sales_growth (성장성)
        - debt_to_equity, current_ratio (안전성)
        - dividend_yield (배당성향)
        """
        quality_scores = []

        # 수익성
        for col in ["roe", "roa", "gross_margin"]:
            if col in features.columns:
                v = features[col].iloc[-1]
                if pd.notna(v):
                    quality_scores.append(float(v))

        # 안전성 (낮은 부채 = 높은 품질)
        if "debt_to_equity" in features.columns:
            v = features["debt_to_equity"].iloc[-1]
            if pd.notna(v):
                quality_scores.append(-float(v))  # 부채 낮을수록 품질 높음

        if "current_ratio" in features.columns:
            v = features["current_ratio"].iloc[-1]
            if pd.notna(v):
                quality_scores.append(float(v))

        # 배당 안정성
        if "dividend_yield" in features.columns:
            v = features["dividend_yield"].iloc[-1]
            if pd.notna(v):
                quality_scores.append(float(v))

        if not quality_scores:
            # 폴백: 기술적 대용 (변동성 역수 + 수익률 일관성 + 추세 품질)
            price_col = "adj_close" if "adj_close" in features.columns else "close"
            if price_col in features.columns:
                returns = features[price_col].pct_change().dropna()
                if len(returns) > 21:
                    vol    = returns.rolling(min(63, len(returns))).std().iloc[-1]
                    skew   = float(returns.tail(min(63, len(returns))).skew())
                    # 샤프 비율 기반 품질 점수
                    mean_r = float(returns.tail(63).mean())
                    std_r  = float(returns.tail(63).std()) + 1e-8
                    sharpe_proxy = mean_r / std_r
                    quality_scores = [
                        -float(vol) if pd.notna(vol) else 0.0,
                        float(skew) * 0.1 if pd.notna(skew) else 0.0,
                        float(np.clip(sharpe_proxy, -2, 2)) * 0.3,
                    ]

        if not quality_scores:
            return None

        raw = float(np.mean(quality_scores))
        return float(np.clip(raw, -3, 3) / 3)  # [-1, 1] 정규화

    # ── HML (High Minus Low) ─────────────────

    @staticmethod
    def compute_hml(
        features: pd.DataFrame,
        ticker:   str,
    ) -> Optional[float]:
        """
        가치 팩터 (HML)
        B/P, E/P, S/P, CF/P 등 복합 가치 지표

        필요 컬럼:
        - book_to_price, earnings_yield (= E/P = 1/PE)
        - sales_to_price, cf_to_price
        - ev_to_ebitda (낮을수록 저평가)
        """
        value_scores = []

        # Book-to-Price (B/P)
        if "book_to_price" in features.columns:
            v = features["book_to_price"].iloc[-1]
            if pd.notna(v) and v > 0:
                value_scores.append(float(np.log(v + 1e-6)))

        # Earnings Yield (E/P)
        if "earnings_yield" in features.columns:
            v = features["earnings_yield"].iloc[-1]
            if pd.notna(v):
                value_scores.append(float(v))
        elif "pe_ratio" in features.columns:
            v = features["pe_ratio"].iloc[-1]
            if pd.notna(v) and v > 0:
                value_scores.append(float(1.0 / v))

        # Sales-to-Price
        if "sales_to_price" in features.columns:
            v = features["sales_to_price"].iloc[-1]
            if pd.notna(v):
                value_scores.append(float(v))

        # EV/EBITDA (낮을수록 저평가 → 음수화)
        if "ev_to_ebitda" in features.columns:
            v = features["ev_to_ebitda"].iloc[-1]
            if pd.notna(v) and v > 0:
                value_scores.append(-float(np.log(v + 1e-6)))

        if not value_scores:
            # 기술적 대용: 가격 역모멘텀 (저평가 = 최근 하락 후 저가)
            price_col = "adj_close" if "adj_close" in features.columns else "close"
            if price_col in features.columns and len(features) > 63:
                prices  = features[price_col].dropna()
                # 52주 최저가 대비 현재 가격 → 낮을수록 저평가
                high_52 = prices.tail(252).max() if len(prices) >= 252 else prices.max()
                curr    = prices.iloc[-1]
                if high_52 > 0:
                    ratio = (curr / high_52) - 1.0   # 0에 가까울수록 고점, -0.5이면 반토막
                    return float(np.clip(-ratio / 0.5, -1.0, 1.0))
            return None

        raw = float(np.mean(value_scores))
        return float(np.clip(raw / 2.0, -1.0, 1.0))

    # ── SMB (Small Minus Big) ────────────────

    @staticmethod
    def compute_smb(
        features: pd.DataFrame,
        ticker:   str,
        universe_mcap: Optional[pd.Series] = None,
    ) -> Optional[float]:
        """
        규모 팩터 (SMB)
        시가총액 역수 기반 소형주 선호

        필요 컬럼:
        - market_cap
        - shares_outstanding + close (대체)

        Returns
        -------
        float : 양수 = 소형주, 음수 = 대형주
        """
        mcap = None

        if "market_cap" in features.columns:
            mcap = features["market_cap"].iloc[-1]
        elif "shares_outstanding" in features.columns and "close" in features.columns:
            shares = features["shares_outstanding"].iloc[-1]
            price  = features["close"].iloc[-1]
            if pd.notna(shares) and pd.notna(price):
                mcap = shares * price

        if mcap is None or pd.isna(mcap) or mcap <= 0:
            return None

        # 유니버스 중앙값 기준 정규화
        if universe_mcap is not None and not universe_mcap.empty:
            median_mcap = universe_mcap.median()
            if median_mcap > 0:
                # 중앙값 대비 상대 크기 → 소형주 = 양수
                ratio = float(np.log(median_mcap / mcap))
                return float(np.clip(ratio / 3.0, -1.0, 1.0))

        # 유니버스 없으면 절대 시총 기반 대략적 점수
        log_mcap = np.log10(mcap)
        # 소형주 < 10억달러 ≈ 10^9, 대형주 > 1000억달러 ≈ 10^11
        normalised = (11.0 - log_mcap) / 4.0   # 소형 → 양수
        return float(np.clip(normalised, -1.0, 1.0))

    # ── MOM (Momentum) ───────────────────────

    @staticmethod
    def compute_mom(
        features:        pd.DataFrame,
        ticker:          str,
        formation_months: int = 12,
        skip_months:     int  = 1,
    ) -> Optional[float]:
        """
        모멘텀 팩터 (MOM) — 12-1개월 수익률

        필요 컬럼: 'close' 또는 'adj_close'
        """
        price_col = "adj_close" if "adj_close" in features.columns else "close"
        if price_col not in features.columns:
            return None

        prices = features[price_col].dropna()
        if len(prices) < formation_months * 21:
            return None

        end_idx   = max(0, len(prices) - 1 - skip_months * 21)
        start_idx = max(0, len(prices) - 1 - formation_months * 21)

        if start_idx >= end_idx:
            return None

        start_p = prices.iloc[start_idx]
        end_p   = prices.iloc[end_idx]

        if start_p <= 0:
            return None

        ret = (end_p / start_p) - 1.0
        return float(np.clip(ret / 0.40, -1.0, 1.0))  # 40% 기준 정규화

    # ── BAB (Betting Against Beta) ───────────

    @staticmethod
    def compute_bab(
        features:       pd.DataFrame,
        ticker:         str,
        market_returns: Optional[pd.Series] = None,
        window:         int = 252,
    ) -> Optional[float]:
        """
        베타 팩터 (BAB) — 저베타 선호 (양수 = 저베타)

        필요 컬럼: 'close' 또는 'adj_close'
        market_returns: 시장 수익률 Series (없으면 피어 평균으로 대체)
        """
        price_col = "adj_close" if "adj_close" in features.columns else "close"
        if price_col not in features.columns:
            return None

        prices  = features[price_col].dropna()
        returns = prices.pct_change().dropna()

        if len(returns) < window // 2:
            return None

        asset_rets = returns.iloc[-window:]

        if market_returns is not None and len(market_returns) >= len(asset_rets):
            mkt = market_returns.reindex(asset_rets.index).dropna()
            common = asset_rets.index.intersection(mkt.index)
            if len(common) < 30:
                return None
            cov  = float(asset_rets[common].cov(mkt[common]))
            mvar = float(mkt[common].var())
            beta = cov / mvar if mvar > 0 else 1.0
        else:
            # 시장 없으면 변동성 기반 대용
            vol  = float(asset_rets.std() * np.sqrt(252))
            beta = vol / 0.15  # 시장 변동성 15% 기준

        # 저베타 = 양수 신호
        normalised = -(beta - 1.0)   # β=0.5 → +0.5, β=1.5 → -0.5
        return float(np.clip(normalised, -1.0, 1.0))


# ──────────────────────────────────────────────
# 팩터 결합기
# ──────────────────────────────────────────────

class FactorCombiner:
    """
    멀티팩터 결합 로직
    - 단순 가중 평균
    - 상관관계 디버시파이 가중
    - IC 가중 (신호 품질 기반)
    """

    def __init__(
        self,
        weights:         Optional[Dict[str, float]] = None,
        method:          str = "weighted",    # 'weighted' | 'ic_weighted' | 'equal'
        ic_window:       int = 63,
        corr_shrinkage:  float = 0.5,
    ) -> None:
        # 기본 가중치 (AQR 스타일)
        self.weights = weights or {
            FactorName.QMJ: 0.25,
            FactorName.HML: 0.25,
            FactorName.MOM: 0.25,
            FactorName.BAB: 0.15,
            FactorName.SMB: 0.10,
        }
        self.method         = method
        self.ic_window      = ic_window
        self.corr_shrinkage = corr_shrinkage

        # IC 이력 캐시 {factor_name: [ic_values]}
        self._ic_history: Dict[str, List[float]] = {f: [] for f in self.weights}

    def combine(
        self,
        scores: FactorScores,
        active_factors: Optional[List[str]] = None,
    ) -> float:
        """
        팩터 스코어 결합 → 최종 복합 점수 [-1, 1]
        """
        factors = active_factors or scores.available_factors()
        if not factors:
            return 0.0

        total_w = 0.0
        weighted_sum = 0.0

        for fname in factors:
            score = getattr(scores, fname)
            if score is None or np.isnan(score):
                continue

            w = self.weights.get(fname, 1.0 / len(factors))

            if self.method == "ic_weighted":
                ic_vals = self._ic_history.get(fname, [])
                if ic_vals:
                    ic_mean = np.mean(ic_vals[-self.ic_window:])
                    w = max(w * (1 + ic_mean), 0.01)  # IC > 0이면 가중치 부스트

            weighted_sum += score * w
            total_w      += w

        if total_w == 0:
            return 0.0

        combined = weighted_sum / total_w
        return float(np.clip(combined, -1.0, 1.0))

    def update_ic(self, factor_name: str, ic_value: float) -> None:
        """IC 이력 업데이트 (실시간 팩터 품질 추적)"""
        if factor_name in self._ic_history:
            self._ic_history[factor_name].append(ic_value)

    def get_ic_summary(self) -> pd.DataFrame:
        """팩터별 IC 통계 요약"""
        rows = []
        for fname, ic_list in self._ic_history.items():
            if ic_list:
                rows.append({
                    "factor":   fname,
                    "ic_mean":  round(np.mean(ic_list), 4),
                    "ic_std":   round(np.std(ic_list), 4),
                    "icir":     round(np.mean(ic_list) / (np.std(ic_list) + 1e-6), 4),
                    "n_obs":    len(ic_list),
                })
        return pd.DataFrame(rows)


# ──────────────────────────────────────────────
# 메인 전략 클래스
# ──────────────────────────────────────────────

class MultiFactorStrategy(BaseStrategy, SignalSmoothingMixin, PositionSizingMixin):
    """
    AQR 스타일 멀티팩터 전략

    지원 팩터
    ---------
    QMJ  : 품질 (수익성 + 안전성 + 성장성)
    HML  : 가치 (B/P, E/P, S/P)
    SMB  : 규모 (시가총액 역수)
    MOM  : 모멘텀 (12-1개월 수익률)
    BAB  : 베타 (저베타 선호)

    동작 흐름
    ---------
    1. 각 종목별 5개 팩터 스코어 계산
    2. 유니버스 내 크로스섹션 정규화 (Z-score)
    3. 팩터 가중 결합 → 복합 스코어
    4. 상위/하위 분위로 롱/숏 결정
    5. 변동성 스케일링으로 포지션 사이징

    입력 DataFrame 컬럼
    --------------------
    필수 : 'close' 또는 'adj_close'
    권장 : roe, roa, book_to_price, pe_ratio, market_cap, earnings_yield 등
    형식 : MultiIndex (ticker, date) 또는 Wide-format
    """

    STRATEGY_TYPE    = StrategyType.FACTOR
    REQUIRED_COLUMNS = ["close"]
    MIN_HISTORY      = 252

    DEFAULT_PARAMS: Dict[str, Any] = {
        # 팩터 활성화
        "active_factors":    ["qmj", "hml", "smb", "mom", "bab"],
        # 팩터 가중치 (None이면 균등)
        "factor_weights":    None,
        # 결합 방식
        "combine_method":    "weighted",   # 'weighted' | 'ic_weighted' | 'equal'
        # 포지션 결정 — 기존 0.30: 진입 종목 과다, 상하위 20%로 압축
        "long_quantile":     0.20,
        "short_quantile":    0.20,
        # 팩터별 설정
        "mom_formation":     12,
        "mom_skip":           1,
        "bab_window":        252,
        # 크로스섹션 정규화
        "normalise_method":  "rank",        # 'zscore' | 'rank'  ← rank: 항상 상위/하위 20% 명확 분리
        "winsorise_pct":     0.05,
        # 포지션 사이징 — 보수적 변동성 타겟
        "vol_target":        0.10,
        # 스무딩 강화 — 팩터 전략 특성상 월 단위 시그널이 적합
        "smooth_span":       10,
        # 최소 유효 팩터 수 — 가격 데이터만 있을 때도 MOM+BAB(2개)로 동작 가능
        "min_factors":       1,
        # 기술적 대용 팩터 활성화 (재무 데이터 없을 때 price 기반으로 QMJ/HML 근사)
        "use_technical_proxy": True,
        # 리밸런싱 주기 — 팩터 전략은 일 단위 거래 시 수수료가 알파 잠식
        # 5 = 주 1회, 21 = 월 1회 (540 trades → ~100 trades 목표)
        "rebalance_days":      5,
    }

    def __init__(
        self,
        name:     str                      = "multi_factor",
        universe: Optional[List[str]]      = None,
        params:   Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        merged = {**self.DEFAULT_PARAMS, **(params or {})}
        super().__init__(name=name, universe=universe or [], params=merged, **kwargs)

        self.active_factors  = self.params["active_factors"]
        self.long_quantile   = self.params["long_quantile"]
        self.short_quantile  = self.params["short_quantile"]
        self.mom_formation   = self.params["mom_formation"]
        self.mom_skip        = self.params["mom_skip"]
        self.bab_window      = self.params["bab_window"]
        self.normalise_method = self.params["normalise_method"]
        self.winsorise_pct   = self.params["winsorise_pct"]
        self.vol_target      = self.params["vol_target"]
        self.smooth_span     = self.params["smooth_span"]
        self.min_factors     = self.params.get("min_factors", 1)
        self.use_technical_proxy = self.params.get("use_technical_proxy", True)
        self.rebalance_days  = int(self.params.get("rebalance_days", 5))

        # 팩터 계산기 & 결합기
        self.calc     = FactorCalculator()
        self.combiner = FactorCombiner(
            weights=self.params.get("factor_weights"),
            method=self.params["combine_method"],
        )

        # 캐시
        self._market_returns: Optional[pd.Series] = None
        self._universe_mcap:  Optional[pd.Series] = None
        # 리밸런싱 캐시 — rebalance_days마다만 신호 재계산
        self._rebal_counter:   int                         = 0
        self._cached_portfolio: Optional[PortfolioSignal]  = None

    # ══════════════════════════════════════════
    # 팩터 스코어 계산
    # ══════════════════════════════════════════

    def _compute_factor_scores(
        self,
        features: pd.DataFrame,
        ticker:   str,
    ) -> FactorScores:
        """단일 종목 모든 팩터 스코어 계산"""
        scores = FactorScores(ticker=ticker)

        if "qmj" in self.active_factors:
            scores.qmj = self.calc.compute_qmj(features, ticker)

        if "hml" in self.active_factors:
            scores.hml = self.calc.compute_hml(features, ticker)

        if "smb" in self.active_factors:
            scores.smb = self.calc.compute_smb(
                features, ticker, self._universe_mcap
            )

        if "mom" in self.active_factors:
            scores.mom = self.calc.compute_mom(
                features, ticker, self.mom_formation, self.mom_skip
            )

        if "bab" in self.active_factors:
            scores.bab = self.calc.compute_bab(
                features, ticker, self._market_returns, self.bab_window
            )

        return scores

    def _cross_section_normalise(
        self,
        scores_dict: Dict[str, FactorScores],
    ) -> Dict[str, FactorScores]:
        """
        유니버스 내 크로스섹션 팩터 정규화
        각 팩터를 유니버스 전체 기준으로 Z-score / 랭크 정규화
        """
        for fname in self.active_factors:
            raw_vals = {
                ticker: getattr(s, fname)
                for ticker, s in scores_dict.items()
                if getattr(s, fname) is not None
                and not (isinstance(getattr(s, fname), float) and np.isnan(getattr(s, fname)))
            }
            if len(raw_vals) < 3:
                continue

            series = pd.Series(raw_vals)

            # 윈저라이즈
            if self.winsorise_pct > 0:
                lo = series.quantile(self.winsorise_pct)
                hi = series.quantile(1 - self.winsorise_pct)
                series = series.clip(lo, hi)

            # 정규화
            if self.normalise_method == "zscore":
                mu, sd = series.mean(), series.std()
                normalised = ((series - mu) / (sd + 1e-9)).clip(-3, 3) / 3.0
            else:
                normalised = (series.rank(pct=True) * 2 - 1).clip(-1, 1)

            for ticker, val in normalised.items():
                setattr(scores_dict[ticker], fname, float(val))

        return scores_dict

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
        단일 종목 멀티팩터 신호
        (크로스섹션 컨텍스트 없이 절대 팩터 기준)
        """
        self.validate_features(features)
        if not self.check_min_history(features):
            return self._flat_signal("insufficient_history")

        scores = self._compute_factor_scores(features, ticker)
        n_avail = len(scores.available_factors())

        if n_avail < self.min_factors:
            return self._flat_signal(f"insufficient_factors({n_avail}<{self.min_factors})")

        composite = self.combiner.combine(scores)
        scores.composite = composite

        direction  = self._signal_to_direction(composite)
        confidence = min(0.3 + 0.5 * abs(composite) + 0.2 * (n_avail / 5.0), 1.0)

        # 변동성 스케일링
        price_col    = "adj_close" if "adj_close" in features.columns else "close"
        returns      = features[price_col].pct_change().dropna() if price_col in features.columns else pd.Series()
        rv           = self._realised_vol(returns, 21) if len(returns) > 21 else pd.Series([0.15])
        rv_val       = float(rv.iloc[-1]) if not rv.empty else 0.15
        sized        = self.volatility_scaled_size(composite, max(rv_val, 0.005), self.vol_target)

        return Signal(
            signal=self._normalise_signal(sized),
            confidence=self._clip_confidence(confidence),
            direction=direction,
            metadata={
                **{f"factor_{k}": (round(v, 4) if v is not None else None)
                   for k, v in scores.to_dict().items()},
                "n_factors":   n_avail,
                "realised_vol": round(rv_val, 4),
            },
        )

    def generate_portfolio_signals(
        self,
        features:  pd.DataFrame,
        universe:  Optional[List[str]] = None,
        **kwargs:  Any,
    ) -> PortfolioSignal:
        """
        포트폴리오 수준 멀티팩터 신호

        kwargs:
            market_returns (pd.Series): BAB 팩터용 시장 수익률
            universe_mcap  (pd.Series): SMB 팩터용 유니버스 시가총액
        """
        tickers = universe or self.universe
        if not tickers:
            raise ValueError("universe가 비어있습니다.")

        # ── 리밸런싱 주기 체크 — rebalance_days마다만 신호 재계산 ──────────
        self._rebal_counter += 1
        if (self._rebal_counter % self.rebalance_days != 1) and self._cached_portfolio is not None:
            return self._cached_portfolio  # 캐시된 신호 반환 (수수료 절감)

        # 선택적 컨텍스트 주입
        self._market_returns = kwargs.get("market_returns", self._market_returns)
        self._universe_mcap  = kwargs.get("universe_mcap",  self._universe_mcap)

        # ── 데이터 준비 ──────────────────────
        features_dict = self._extract_ticker_features(features, tickers)

        # ── 팩터 스코어 계산 ─────────────────
        scores_dict: Dict[str, FactorScores] = {}
        for ticker in tickers:
            if ticker not in features_dict:
                continue
            scores_dict[ticker] = self._compute_factor_scores(features_dict[ticker], ticker)

        if not scores_dict:
            return PortfolioSignal(
                signals={t: self._flat_signal("no_features") for t in tickers},
                strategy_name=self.name,
            )

        # ── 크로스섹션 정규화 ────────────────
        scores_dict = self._cross_section_normalise(scores_dict)

        # ── 복합 스코어 결합 ─────────────────
        composite_scores: Dict[str, float] = {}
        for ticker, scores in scores_dict.items():
            n_avail = len(scores.available_factors())
            if n_avail < self.min_factors:
                continue
            composite = self.combiner.combine(scores)
            scores.composite = composite
            composite_scores[ticker] = composite

        if not composite_scores:
            return PortfolioSignal(
                signals={t: self._flat_signal("insufficient_factors") for t in tickers},
                strategy_name=self.name,
            )

        # ── 분위 기반 신호 생성 ──────────────
        comp_series   = pd.Series(composite_scores)
        long_thresh   = comp_series.quantile(1.0 - self.long_quantile)
        short_thresh  = comp_series.quantile(self.short_quantile)

        signals: Dict[str, Signal] = {}
        for ticker in tickers:
            if ticker not in composite_scores:
                signals[ticker] = self._flat_signal("no_composite_score")
                continue

            composite  = composite_scores[ticker]
            scores_obj = scores_dict[ticker]

            # 변동성 스케일링
            rv_val = 0.15
            if ticker in features_dict:
                price_col = "adj_close" if "adj_close" in features_dict[ticker].columns else "close"
                if price_col in features_dict[ticker].columns:
                    ret = features_dict[ticker][price_col].pct_change().dropna()
                    rv  = self._realised_vol(ret, 21)
                    if not rv.empty and not np.isnan(rv.iloc[-1]):
                        rv_val = float(rv.iloc[-1])

            if composite >= long_thresh:
                direction = Direction.LONG
                confidence = 0.5 + 0.5 * abs(composite)
            elif composite <= short_thresh:
                direction = Direction.SHORT
                confidence = 0.5 + 0.5 * abs(composite)
            else:
                signals[ticker] = Signal(
                    signal=0.0, confidence=0.2, direction=Direction.FLAT,
                    metadata={"composite": round(composite, 4), "zone": "middle",
                               **{f"factor_{k}": (round(v, 4) if v is not None else None)
                                  for k, v in scores_obj.to_dict().items()}},
                )
                continue

            sized = self.volatility_scaled_size(composite, max(rv_val, 0.005), self.vol_target)
            signals[ticker] = Signal(
                signal=self._normalise_signal(sized),
                confidence=self._clip_confidence(confidence),
                direction=direction,
                metadata={
                    "composite":    round(composite, 4),
                    "realised_vol": round(rv_val, 4),
                    **{f"factor_{k}": (round(v, 4) if v is not None else None)
                       for k, v in scores_obj.to_dict().items()},
                },
            )

        n_long  = sum(1 for s in signals.values() if s.direction == Direction.LONG)
        n_short = sum(1 for s in signals.values() if s.direction == Direction.SHORT)
        regime  = self._infer_regime(features)

        result = PortfolioSignal(
            signals=signals,
            regime=regime,
            strategy_name=self.name,
            metadata={
                "n_long":          n_long,
                "n_short":         n_short,
                "n_flat":          len(tickers) - n_long - n_short,
                "active_factors":  self.active_factors,
                "combine_method":  self.params["combine_method"],
                "long_threshold":  round(long_thresh, 4),
                "short_threshold": round(short_thresh, 4),
            },
        )
        # 계산된 신호를 캐시에 저장 (다음 rebalance_days-1 바 동안 재사용)
        self._cached_portfolio = result
        return result

    # ══════════════════════════════════════════
    # 분석 유틸리티
    # ══════════════════════════════════════════

    def compute_factor_matrix(
        self,
        features: pd.DataFrame,
        tickers:  List[str],
    ) -> pd.DataFrame:
        """
        유니버스 전체 팩터 스코어 행렬

        Returns
        -------
        DataFrame : index=ticker, columns=factor_names + composite
        """
        features_dict = self._extract_ticker_features(features, tickers)
        scores_dict   = {
            t: self._compute_factor_scores(features_dict[t], t)
            for t in tickers if t in features_dict
        }
        scores_dict = self._cross_section_normalise(scores_dict)

        rows = []
        for ticker, s in scores_dict.items():
            composite = self.combiner.combine(s)
            rows.append({
                "ticker": ticker, **s.to_dict(), "composite": round(composite, 4)
            })
        return pd.DataFrame(rows).set_index("ticker") if rows else pd.DataFrame()

    def factor_correlation(self, factor_matrix: pd.DataFrame) -> pd.DataFrame:
        """팩터 간 상관계수 행렬"""
        cols = [c for c in ["qmj", "hml", "smb", "mom", "bab"] if c in factor_matrix.columns]
        return factor_matrix[cols].corr()

    def get_ic_summary(self) -> pd.DataFrame:
        """팩터별 IC 통계"""
        return self.combiner.get_ic_summary()

    # ══════════════════════════════════════════
    # 내부 헬퍼
    # ══════════════════════════════════════════

    def _extract_ticker_features(
        self,
        features: pd.DataFrame,
        tickers:  List[str],
    ) -> Dict[str, pd.DataFrame]:
        """MultiIndex 또는 Wide-format에서 ticker별 feature DataFrame 추출"""
        result: Dict[str, pd.DataFrame] = {}

        if isinstance(features.index, pd.MultiIndex):
            idx_names    = features.index.names
            ticker_level = 0 if idx_names[0] != "date" else 1
            for ticker in tickers:
                try:
                    subset = features.xs(ticker, level=ticker_level)
                    result[ticker] = subset
                except KeyError:
                    continue  # ticker absent from MultiIndex; skip
            return result

        # Wide-format: 단일 ticker가 columns인 경우
        price_col = "adj_close" if "adj_close" in features.columns else "close"
        if price_col in features.columns:
            # 모든 종목이 동일 feature를 공유 (단일 종목용)
            for ticker in tickers:
                result[ticker] = features
        else:
            # 컬럼 = ticker인 경우 (가격 전용 wide)
            for ticker in tickers:
                if ticker in features.columns:
                    result[ticker] = features[[ticker]].rename(columns={ticker: "close"})

        return result

    def _infer_regime(self, features: pd.DataFrame) -> MarketRegime:
        price_col = "adj_close" if "adj_close" in features.columns else "close"
        if price_col not in features.columns:
            return MarketRegime.UNKNOWN
        returns = features[price_col].pct_change().dropna()
        return self.detect_regime(returns)


# ──────────────────────────────────────────────
# 동작 테스트
# ──────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    np.random.seed(42)

    dates   = pd.date_range("2020-01-01", periods=600, freq="B")
    n       = len(dates)
    tickers = ["AAPL", "MSFT", "GOOG", "AMZN", "META", "NVDA", "JPM", "BAC"]

    # 더미 feature 데이터 생성 (재무 지표 포함)
    all_frames = []
    for tk in tickers:
        price = np.cumprod(1 + np.random.randn(n) * 0.012 + 0.0003) * 100
        df = pd.DataFrame({
            "close":          price,
            "roe":            np.random.uniform(0.05, 0.25, n),
            "roa":            np.random.uniform(0.02, 0.15, n),
            "book_to_price":  np.random.uniform(0.1, 2.0, n),
            "pe_ratio":       np.random.uniform(10, 40, n),
            "market_cap":     np.random.uniform(1e9, 2e12, n),
            "debt_to_equity": np.random.uniform(0.1, 3.0, n),
            "earnings_yield": np.random.uniform(0.02, 0.10, n),
        }, index=dates)
        df.index = pd.MultiIndex.from_product([[tk], dates], names=["ticker", "date"])
        all_frames.append(df)

    features = pd.concat(all_frames)

    strat = MultiFactorStrategy(
        name="multi_factor_test",
        universe=tickers,
        params={
            "active_factors": ["qmj", "hml", "smb", "mom", "bab"],
            "long_quantile":  0.25,
            "short_quantile": 0.25,
        },
    )

    port = strat.generate_portfolio_signals(features, universe=tickers)
    df   = port.to_dataframe()

    print("\n" + "=" * 70)
    print("MultiFactorStrategy 테스트 결과")
    print("=" * 70)
    cols_to_show = ["signal", "confidence", "direction", "composite",
                    "factor_qmj", "factor_hml", "factor_mom"]
    available_cols = [c for c in cols_to_show if c in df.columns]
    print(df[available_cols].to_string())
    print(f"\nMetadata: {port.metadata}")

    # 팩터 행렬
    fm = strat.compute_factor_matrix(features, tickers)
    print(f"\n[팩터 행렬]\n{fm.to_string()}")
    print(f"\n[팩터 상관관계]\n{strat.factor_correlation(fm).to_string()}")
