"""
strategies/momentum/dual_momentum.py

Gary Antonacci 듀얼 모멘텀 전략
- Absolute Momentum (시계열 모멘텀): 자산의 과거 수익률 > 무위험수익률
- Relative Momentum (크로스섹셔널): 자산군 내 상대 수익률 비교
- 두 필터를 모두 통과해야 매수 신호 발생
"""


from __future__ import annotations
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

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
# VIX 기반 크래시 방어 모듈
# ──────────────────────────────────────────────

class VixCrashGuard:
    """
    VIX 수준에 따라 현금 비중을 자동 조정하는 모멘텀 크래시 방어

    구간별 현금 비중
    ----------------
    VIX >= extreme_threshold (기본 50) : cash_ratio_extreme (기본 80%)
    VIX >= elevated_threshold (기본 30) : cash_ratio_elevated (기본 40%)
                                          30~50 구간은 선형 보간
    VIX < 30                            : 현금 비중 0% (정상 운용)

    포지션 스케일링
    ---------------
    equity_ratio = 1 - cash_ratio
    모든 신호 × equity_ratio 적용
    """

    def __init__(
        self,
        extreme_threshold:  float = 50.0,
        elevated_threshold: float = 30.0,
        cash_ratio_extreme: float = 0.80,
        cash_ratio_elevated: float = 0.40,
    ) -> None:
        if elevated_threshold >= extreme_threshold:
            raise ValueError("elevated_threshold는 extreme_threshold보다 작아야 합니다.")
        if not (0.0 <= cash_ratio_elevated <= cash_ratio_extreme <= 1.0):
            raise ValueError("현금 비중은 0 ≤ elevated ≤ extreme ≤ 1 이어야 합니다.")

        self.extreme_threshold   = extreme_threshold
        self.elevated_threshold  = elevated_threshold
        self.cash_ratio_extreme  = cash_ratio_extreme
        self.cash_ratio_elevated = cash_ratio_elevated

    def cash_ratio(self, vix: float) -> float:
        """
        VIX 값 → 현금 비중 [0, 1]

        - VIX >= extreme  : cash_ratio_extreme
        - VIX >= elevated : 선형 보간 (elevated ~ extreme)
        - VIX < elevated  : 0.0
        """
        if vix >= self.extreme_threshold:
            return self.cash_ratio_extreme

        if vix >= self.elevated_threshold:
            # elevated ~ extreme 구간 선형 보간
            t = (vix - self.elevated_threshold) / (self.extreme_threshold - self.elevated_threshold)
            return self.cash_ratio_elevated + t * (self.cash_ratio_extreme - self.cash_ratio_elevated)

        return 0.0

    def equity_ratio(self, vix: float) -> float:
        """현금 비중의 보수 = 주식 편입 비율 [0.2, 1.0]"""
        return 1.0 - self.cash_ratio(vix)

    def describe(self, vix: float) -> Dict[str, Any]:
        """VIX 수준에 따른 방어 상태 정보"""
        cr = self.cash_ratio(vix)
        if vix >= self.extreme_threshold:
            level = "EXTREME"
        elif vix >= self.elevated_threshold:
            level = "ELEVATED"
        else:
            level = "NORMAL"
        return {
            "vix":          round(vix, 2),
            "vix_level":    level,
            "cash_ratio":   round(cr, 4),
            "equity_ratio": round(1.0 - cr, 4),
        }


class DualMomentumStrategy(BaseStrategy, SignalSmoothingMixin, PositionSizingMixin):
    """
    Gary Antonacci 듀얼 모멘텀 (Dual Momentum)

    원칙
    ----
    1. Relative Momentum : 유니버스 내에서 가장 높은 모멘텀 자산 선택
    2. Absolute Momentum : 선택된 자산의 모멘텀 > 무위험수익률(T-bill)이면 매수
                           그렇지 않으면 채권(안전자산)으로 이동

    입력 DataFrame 컬럼 (feature_engineering 출력 기준)
    -------------------------------------------------------
    필수: 'close' 또는 'adj_close'
    선택: 'risk_free_rate'  (없으면 params에서 상수 사용)
          'volume'          (유동성 필터)
    """

    STRATEGY_TYPE    = StrategyType.MOMENTUM
    REQUIRED_COLUMNS = ["close"]
    MIN_HISTORY      = 252   # 최소 1년 일별 데이터

    # 기본 하이퍼파라미터
    DEFAULT_PARAMS: Dict[str, Any] = {
        "lookback_months":     6,        # 모멘텀 측정 기간 (월) — 6개월이 포스트-베어마켓 반응성 우수
        "skip_months":         1,        # 최근 1개월 제외 (단기 반전 회피)
        "rebalance_freq":    "M",        # 리밸런싱 주기 ('M'=월, 'W'=주, 'D'=일)
        "risk_free_rate":   0.04,        # 연간 무위험수익률 (fallback)
        "safe_asset":       "BND",       # 절대모멘텀 실패 시 이동할 안전자산
        "top_n":               3,        # 상대모멘텀 상위 N개 선택 (분산 효과)
        "vol_target":        0.10,       # 변동성 타겟 (포지션 사이징)
        "smooth_span":         3,        # 신호 스무딩 EWM span (0이면 비활성)
        # ── VIX 크래시 방어 ───────────────────
        "vix_crash_defense":       True,   # VIX 기반 현금 자동 조정 활성화
        "vix_col":                 "vix",  # features DataFrame 내 VIX 컬럼명
        "vix_extreme_threshold":   50.0,   # VIX ≥ 50 → 현금 80% (극단 방어)
        "vix_elevated_threshold":  25.0,   # VIX ≥ 25 → 현금 40% 이상 (30→25: 조기 방어)
        "cash_ratio_extreme":      0.80,   # VIX 극단 구간 목표 현금 비중
        "cash_ratio_elevated":     0.40,   # VIX 상승 구간 목표 현금 비중
        # ── 200일 이동평균 추세 필터 ──────────────
        "ma_filter_enabled":       False,  # MA 필터 비활성화 (0.25/0.50 모두 Sharpe 악화 확인)
        "ma_window":               200,    # MA 계산 윈도우 (영업일)
        "ma_scale_below":          0.50,   # MA 하단 시 롱 신호 스케일 (필터 비활성화 시 미사용)
    }

    def __init__(
        self,
        name:     str                       = "dual_momentum",
        universe: Optional[List[str]]       = None,
        params:   Optional[Dict[str, Any]]  = None,
        **kwargs: Any,
    ) -> None:
        merged = {**self.DEFAULT_PARAMS, **(params or {})}
        super().__init__(name=name, universe=universe or [], params=merged, **kwargs)

        self.lookback_months  = self.params["lookback_months"]
        self.skip_months      = self.params["skip_months"]
        self.rebalance_freq   = self.params["rebalance_freq"]
        self.risk_free_rate   = self.params["risk_free_rate"]
        self.safe_asset       = self.params["safe_asset"]
        self.top_n            = self.params["top_n"]
        self.vol_target       = self.params["vol_target"]
        self.smooth_span      = self.params["smooth_span"]

        # 200일 MA 추세 필터 초기화
        self.ma_filter_enabled = self.params.get("ma_filter_enabled", True)
        self.ma_window         = self.params.get("ma_window", 200)
        self.ma_scale_below    = self.params.get("ma_scale_below", 0.50)

        # VIX 크래시 방어 모듈 초기화
        self.vix_crash_defense = self.params["vix_crash_defense"]
        self.vix_col           = self.params["vix_col"]
        self.vix_guard = VixCrashGuard(
            extreme_threshold   = self.params["vix_extreme_threshold"],
            elevated_threshold  = self.params["vix_elevated_threshold"],
            cash_ratio_extreme  = self.params["cash_ratio_extreme"],
            cash_ratio_elevated = self.params["cash_ratio_elevated"],
        )

        # 리밸런싱 날짜 캐시
        self._last_rebalance: Optional[pd.Timestamp] = None
        self._current_positions: Dict[str, float]    = {}

    # ══════════════════════════════════════════
    # 모멘텀 계산 핵심 로직
    # ══════════════════════════════════════════

    def _calc_momentum_score(
        self,
        price_series: pd.Series,
        as_of:        pd.Timestamp,
    ) -> float:
        """
        (lookback - skip) 개월 수익률로 모멘텀 스코어 계산

        Returns
        -------
        float : 모멘텀 수익률 (연환산)
        """
        # 기간 경계 계산
        end_offset   = pd.DateOffset(months=self.skip_months)
        start_offset = pd.DateOffset(months=self.lookback_months)

        end_date   = as_of - end_offset
        start_date = as_of - start_offset

        # 날짜 범위 내 가격 슬라이싱
        series_slice = price_series.loc[
            price_series.index <= end_date
        ]
        if series_slice.empty:
            return np.nan

        end_price   = series_slice.iloc[-1]
        start_slice = price_series.loc[
            (price_series.index >= start_date) &
            (price_series.index <= start_date + pd.DateOffset(days=10))
        ]
        if start_slice.empty:
            return np.nan

        start_price = start_slice.iloc[0]
        if start_price <= 0:
            return np.nan

        raw_return  = (end_price / start_price) - 1.0

        # 연환산
        months_held = (self.lookback_months - self.skip_months)
        ann_factor  = 12.0 / max(months_held, 1)
        return raw_return * ann_factor

    def _get_risk_free_rate(
        self,
        features: pd.DataFrame,
        as_of:    pd.Timestamp,
    ) -> float:
        """무위험수익률 취득 (feature에 있으면 사용, 없으면 상수)"""
        if "risk_free_rate" in features.columns:
            rf_slice = features.loc[features.index <= as_of, "risk_free_rate"]
            if not rf_slice.empty:
                return float(rf_slice.iloc[-1])
        return self.risk_free_rate

    # ── 절대 모멘텀 ──────────────────────────

    def absolute_momentum(
        self,
        price_series: pd.Series,
        risk_free:    float,
        as_of:        pd.Timestamp,
    ) -> bool:
        """
        절대 모멘텀 필터
        자산 모멘텀 > 무위험수익률 이면 True (매수 허용)
        """
        mom_score = self._calc_momentum_score(price_series, as_of)
        if np.isnan(mom_score):
            return False
        return mom_score > risk_free

    # ── 상대 모멘텀 ──────────────────────────

    def relative_momentum_rank(
        self,
        prices_dict: Dict[str, pd.Series],
        as_of:       pd.Timestamp,
    ) -> pd.Series:
        """
        유니버스 내 상대 모멘텀 랭킹

        Returns
        -------
        pd.Series : ticker → momentum_score, 내림차순 정렬
        """
        scores = {}
        for ticker, series in prices_dict.items():
            score = self._calc_momentum_score(series, as_of)
            scores[ticker] = score

        score_series = pd.Series(scores).dropna()
        return score_series.sort_values(ascending=False)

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
        단일 종목 듀얼 모멘텀 신호
        (포트폴리오 컨텍스트 없이 단독 사용 시)
        """
        self.validate_features(features)
        if not self.check_min_history(features):
            return self._flat_signal("insufficient_history")

        price_col = "adj_close" if "adj_close" in features.columns else "close"
        prices    = features[price_col].dropna()
        as_of     = prices.index[-1]
        rf        = self._get_risk_free_rate(features, as_of)

        mom_score   = self._calc_momentum_score(prices, as_of)
        abs_pass    = self.absolute_momentum(prices, rf, as_of)

        if np.isnan(mom_score):
            return self._flat_signal("momentum_score_nan")

        # 신호 산출
        if abs_pass:
            # 절대모멘텀 통과 → 모멘텀 크기를 신호로
            normalised = float(np.clip(mom_score / 0.30, -1.0, 1.0))  # 30% 기준 정규화
            direction  = Direction.LONG
            confidence = abs(normalised) * (1.0 if abs_pass else 0.3)
        else:
            # 절대모멘텀 실패 → 안전자산 이동 신호
            normalised = -0.5   # 약한 매도
            direction  = Direction.SHORT
            confidence = 0.4

        # ── 200일 MA 추세 필터 ───────────────────
        ma_below = False
        if self.ma_filter_enabled and direction == Direction.LONG and abs_pass:
            prices_clean = features[price_col].dropna()
            if len(prices_clean) >= self.ma_window:
                ma_val     = float(prices_clean.iloc[-self.ma_window:].mean())
                curr_price = float(prices_clean.iloc[-1])
                if curr_price < ma_val:
                    normalised = normalised * self.ma_scale_below
                    confidence = confidence * self.ma_scale_below
                    ma_below   = True
                    if abs(normalised) < 0.05:
                        direction = Direction.FLAT

        # ── VIX 크래시 방어 적용 ─────────────
        vix_meta: Dict[str, Any] = {}
        if self.vix_crash_defense:
            vix = self._get_vix(features, as_of)
            if vix is not None:
                guard_info = self.vix_guard.describe(vix)
                equity_ratio = guard_info["equity_ratio"]
                if equity_ratio < 1.0:
                    self.logger.info(
                        "[%s] VIX %.1f (%s) → 현금 %.0f%% / 주식 %.0f%%",
                        self.name, vix, guard_info["vix_level"],
                        guard_info["cash_ratio"] * 100,
                        equity_ratio * 100,
                    )
                    normalised = normalised * equity_ratio
                    confidence = confidence * equity_ratio
                    if abs(normalised) < 0.05:
                        direction = Direction.FLAT
                vix_meta = {f"vix_{k}": v for k, v in guard_info.items()}

        return Signal(
            signal=normalised,
            confidence=self._clip_confidence(confidence),
            direction=direction,
            metadata={
                "momentum_score":    round(mom_score, 4),
                "risk_free_rate":    round(rf, 4),
                "absolute_momentum": abs_pass,
                "lookback_months":   self.lookback_months,
                "ma_below_filter":   ma_below,
                **vix_meta,
            },
        )

    def generate_portfolio_signals(
        self,
        features:  pd.DataFrame,
        universe:  Optional[List[str]] = None,
        **kwargs:  Any,
    ) -> PortfolioSignal:
        """
        포트폴리오 수준 듀얼 모멘텀 신호

        Parameters
        ----------
        features : MultiIndex DataFrame (ticker, date) 또는
                   columns에 ticker별 가격이 있는 단일 DataFrame
        universe : 비교 유니버스 종목 리스트
        """
        tickers = universe or self.universe
        if not tickers:
            raise ValueError("universe가 비어있습니다.")

        # ── 데이터 준비 ──────────────────────
        prices_dict = self._extract_prices(features, tickers)
        if not prices_dict:
            return PortfolioSignal(
                signals={t: self._flat_signal("no_price_data") for t in tickers},
                strategy_name=self.name,
            )

        # 공통 as_of 날짜 결정
        as_of = max(s.index[-1] for s in prices_dict.values() if not s.empty)
        rf    = self._get_risk_free_rate(features, as_of)

        # ── 상대 모멘텀 랭킹 ─────────────────
        rel_rank = self.relative_momentum_rank(prices_dict, as_of)
        top_tickers = set(rel_rank.head(self.top_n).index.tolist())

        # ── 신호 생성 ────────────────────────
        signals: Dict[str, Signal] = {}
        regime  = self._infer_regime(prices_dict, as_of)

        for ticker in tickers:
            if ticker not in prices_dict:
                signals[ticker] = self._flat_signal("ticker_not_found")
                continue

            prices    = prices_dict[ticker]
            mom_score = self._calc_momentum_score(prices, as_of)
            abs_pass  = self.absolute_momentum(prices, rf, as_of)
            rel_pass  = ticker in top_tickers

            if np.isnan(mom_score):
                signals[ticker] = self._flat_signal("momentum_score_nan")
                continue

            # 듀얼 모멘텀 조건
            if rel_pass and abs_pass:
                # 상대 + 절대 모두 통과 → 강한 매수
                rel_score = rel_rank.get(ticker, 0.0)
                max_score = rel_rank.max() if not rel_rank.empty else 1.0
                normalised = float(np.clip(rel_score / max(abs(max_score), 0.01), 0.1, 1.0))
                signal_val = normalised
                confidence = 0.75 + 0.25 * abs(normalised)
                direction  = Direction.LONG

            elif rel_pass and not abs_pass:
                # 상대 통과, 절대 실패 → 안전자산으로
                signal_val = 0.0
                confidence = 0.5
                direction  = Direction.FLAT

            else:
                # 상대 모멘텀 탈락
                signal_val = 0.0
                confidence = 0.3
                direction  = Direction.FLAT

            # ── 200일 MA 추세 필터 ───────────────────
            ma_below = False
            if self.ma_filter_enabled and direction == Direction.LONG and signal_val > 0:
                if len(prices) >= self.ma_window:
                    ma_val     = float(prices.iloc[-self.ma_window:].mean())
                    curr_price = float(prices.iloc[-1])
                    if curr_price < ma_val:
                        # 가격이 200일 MA 아래 → 상승추세 아님 → 롱 신호 대폭 축소
                        signal_val = signal_val * self.ma_scale_below
                        confidence = confidence * self.ma_scale_below
                        ma_below   = True
                        if abs(signal_val) < 0.05:
                            direction = Direction.FLAT

            # 변동성 스케일링
            returns      = prices.pct_change().dropna()
            realised_vol = float(self._realised_vol(returns, window=21).iloc[-1]) if len(returns) > 21 else 0.15
            sized        = self.volatility_scaled_size(signal_val, max(realised_vol, 0.01), self.vol_target)

            signals[ticker] = Signal(
                signal=self._normalise_signal(sized),
                confidence=self._clip_confidence(confidence),
                direction=direction,
                metadata={
                    "momentum_score":    round(mom_score, 4),
                    "risk_free_rate":    round(rf, 4),
                    "absolute_momentum": abs_pass,
                    "relative_rank":     int(rel_rank.rank(ascending=False).get(ticker, len(tickers))),
                    "top_n_selected":    rel_pass,
                    "realised_vol":      round(realised_vol, 4),
                    "ma_below_filter":   ma_below,
                },
            )

        # ── VIX 크래시 방어 포트폴리오 전체 적용 ──
        vix_portfolio_meta: Dict[str, Any] = {}
        if self.vix_crash_defense:
            vix = self._get_vix(features, as_of)
            if vix is not None:
                signals, vix_portfolio_meta = self._apply_vix_guard(signals, vix)

        return PortfolioSignal(
            signals=signals,
            regime=regime,
            strategy_name=self.name,
            metadata={
                "as_of":           as_of.isoformat(),
                "top_tickers":     list(top_tickers),
                "safe_asset":      self.safe_asset,
                "lookback_months": self.lookback_months,
                **vix_portfolio_meta,
            },
        )

    # ══════════════════════════════════════════
    # 내부 헬퍼
    # ══════════════════════════════════════════

    def _get_vix(
        self,
        features: pd.DataFrame,
        as_of:    pd.Timestamp,
    ) -> Optional[float]:
        """
        feature DataFrame에서 현재 시점 VIX 값 추출

        지원 형식
        ---------
        - 단일 DatetimeIndex + vix_col 컬럼
        - MultiIndex (ticker/date) + vix_col 컬럼
        """
        if self.vix_col not in features.columns:
            return None

        if isinstance(features.index, pd.MultiIndex):
            # MultiIndex: date 레벨로 슬라이싱
            try:
                names = features.index.names
                date_level = names.index("date") if "date" in names else 1
                date_vals  = features.index.get_level_values(date_level)
                mask       = date_vals <= as_of
                vix_vals   = features.loc[mask, self.vix_col].dropna()
                if not vix_vals.empty:
                    return float(vix_vals.iloc[-1])
            except Exception:
                pass  # VIX column lookup failed; return None (treated as neutral)
            return None

        # 단일 DatetimeIndex
        vix_slice = features.loc[features.index <= as_of, self.vix_col].dropna()
        if vix_slice.empty:
            return None
        return float(vix_slice.iloc[-1])

    def _apply_vix_guard(
        self,
        signals: Dict[str, Signal],
        vix:     float,
    ) -> tuple:
        """
        포트폴리오 전체 신호에 VIX 크래시 방어 스케일링 적용

        VIX ≥ 50  → 모든 신호 × 0.20  (현금 80%)
        VIX ≥ 30  → 모든 신호 × 선형보간  (현금 40~80%)
        VIX < 30  → 변경 없음

        Returns
        -------
        (scaled_signals, meta_dict)
        """
        guard_info   = self.vix_guard.describe(vix)
        equity_ratio = guard_info["equity_ratio"]

        if equity_ratio >= 1.0:
            return signals, {f"vix_{k}": v for k, v in guard_info.items()}

        self.logger.info(
            "[%s] VIX %.1f (%s) → 현금 %.0f%% | 전체 포지션 %.0f%% 스케일다운",
            self.name, vix, guard_info["vix_level"],
            guard_info["cash_ratio"] * 100,
            equity_ratio * 100,
        )

        scaled: Dict[str, Signal] = {}
        for ticker, sig in signals.items():
            new_val  = sig.signal * equity_ratio
            new_conf = sig.confidence * equity_ratio
            new_dir  = Direction.FLAT if abs(new_val) < 0.05 else sig.direction
            scaled[ticker] = Signal(
                signal=self._normalise_signal(new_val),
                confidence=self._clip_confidence(new_conf),
                direction=new_dir,
                metadata={
                    **sig.metadata,
                    **{f"vix_{k}": v for k, v in guard_info.items()},
                },
            )

        meta = {
            f"vix_{k}": v for k, v in guard_info.items()
        }
        return scaled, meta

    def _extract_prices(
        self,
        features: pd.DataFrame,
        tickers:  List[str],
    ) -> Dict[str, pd.Series]:
        """
        feature DataFrame에서 ticker별 가격 Series 추출

        지원 형식
        ---------
        1. MultiIndex (ticker, date) index + 'close' 컬럼
        2. 단일 DatetimeIndex + ticker 이름 컬럼
        3. 단일 DatetimeIndex + 'close' 컬럼 (단일 종목)
        """
        prices_dict: Dict[str, pd.Series] = {}
        price_col = "adj_close" if "adj_close" in features.columns else "close"

        # 형식 1: MultiIndex
        if isinstance(features.index, pd.MultiIndex):
            for ticker in tickers:
                try:
                    subset = features.xs(ticker, level=0) if features.index.names[0] != "date" \
                             else features.xs(ticker, level=1)
                    if price_col in subset.columns:
                        prices_dict[ticker] = subset[price_col].dropna()
                except KeyError:
                    continue  # ticker absent from MultiIndex; skip
            return prices_dict

        # 형식 2: ticker 이름이 컬럼인 경우
        common = [t for t in tickers if t in features.columns]
        if common:
            for ticker in common:
                prices_dict[ticker] = features[ticker].dropna()
            return prices_dict

        # 형식 3: 단일 종목 (ticker 불문)
        if price_col in features.columns and len(tickers) == 1:
            prices_dict[tickers[0]] = features[price_col].dropna()

        return prices_dict

    def _infer_regime(
        self,
        prices_dict: Dict[str, pd.Series],
        as_of:       pd.Timestamp,
    ) -> MarketRegime:
        """가격 데이터에서 간단한 체제 감지"""
        # 첫 번째 자산으로 proxy 계산
        if not prices_dict:
            return MarketRegime.UNKNOWN
        proxy = next(iter(prices_dict.values()))
        returns = proxy.pct_change().dropna()
        return self.detect_regime(returns)


# ──────────────────────────────────────────────
# 단순 동작 테스트
# ──────────────────────────────────────────────
if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")

    np.random.seed(42)
    dates = pd.date_range("2022-01-01", periods=500, freq="B")

    price_a = pd.Series(np.cumprod(1 + np.random.randn(500) * 0.008 + 0.0003) * 100, index=dates)
    price_b = pd.Series(np.cumprod(1 + np.random.randn(500) * 0.010 - 0.0001) * 80,  index=dates)

    df_a = pd.DataFrame({"close": price_a})
    df_b = pd.DataFrame({"close": price_b})
    df_a.index = pd.MultiIndex.from_product([["AAPL"], dates], names=["ticker", "date"])
    df_b.index = pd.MultiIndex.from_product([["MSFT"], dates], names=["ticker", "date"])
    features = pd.concat([df_a, df_b])

    strat = DualMomentumStrategy(
        name="dual_mom_test",
        universe=["AAPL", "MSFT"],
        params={"lookback_months": 6, "top_n": 1},
    )

    port_signal = strat.generate_portfolio_signals(features, universe=["AAPL", "MSFT"])
    print("\n" + "=" * 55)
    print("DualMomentumStrategy 기본 테스트 결과")
    print("=" * 55)
    print(port_signal.to_dataframe()[["signal", "confidence", "direction"]])
    print(f"\nMetadata: {port_signal.metadata}")

    # ── VIX 크래시 방어 시나리오 테스트 ──────
    print("\n" + "=" * 55)
    print("VIX 크래시 방어 시나리오 테스트")
    print("=" * 55)

    # VIX 컬럼 추가 (단일 DatetimeIndex 버전으로 재테스트)
    df_single = pd.DataFrame({
        "close": price_a,
        "vix":   np.where(np.arange(500) < 480, 18.0, 55.0),  # 마지막 20일: VIX=55
    }, index=dates)

    strat_single = DualMomentumStrategy(
        name="dual_mom_vix_test",
        universe=["TEST"],
        params={"lookback_months": 6, "top_n": 1, "vix_crash_defense": True},
    )

    vix_guard = VixCrashGuard()
    print("\n[VIX 구간별 현금/주식 비중]")
    for vix_val in [15, 25, 30, 35, 40, 45, 50, 60, 80]:
        info = vix_guard.describe(float(vix_val))
        print(f"  VIX {vix_val:>3} → 현금 {info['cash_ratio']*100:>5.1f}%  주식 {info['equity_ratio']*100:>5.1f}%  [{info['vix_level']}]")

    sig_normal = strat_single.generate_signal(df_single.iloc[:480], "TEST")
    sig_crash  = strat_single.generate_signal(df_single, "TEST")
    print(f"\n[VIX=18  (정상)] signal={sig_normal.signal:+.4f}  confidence={sig_normal.confidence:.4f}  dir={sig_normal.direction.value}")
    print(f"[VIX=55  (극단)] signal={sig_crash.signal:+.4f}  confidence={sig_crash.confidence:.4f}  dir={sig_crash.direction.value}")
    vix_info = {k: v for k, v in sig_crash.metadata.items() if k.startswith("vix_")}
    print(f"  VIX 메타: {vix_info}")
