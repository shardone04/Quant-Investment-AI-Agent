"""
strategies/momentum/cross_sectional_momentum.py

12-1개월 크로스섹셔널 모멘텀 전략
- Jegadeesh & Titman (1993) 원형
- 12개월 수익률에서 최근 1개월 제외 (단기 반전 회피)
- 상위 분위 매수 / 하위 분위 매도 (롱-숏)
- 섹터 중립화 옵션 포함
"""


from __future__ import annotations
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import logging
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


class CrossSectionalMomentumStrategy(BaseStrategy, SignalSmoothingMixin, PositionSizingMixin):
    """
    크로스섹셔널 모멘텀 (Cross-Sectional Momentum)

    알고리즘
    --------
    1. 매 리밸런싱일에 유니버스 전체의 12-1개월 수익률 계산
    2. 수익률을 Z-score 또는 순위 정규화 → 모멘텀 스코어
    3. 섹터 중립화 (선택): 섹터 내 상대 순위로 조정
    4. 상위 Q% → signal > 0 (LONG), 하위 Q% → signal < 0 (SHORT)
    5. 중간 구간 → FLAT (포지션 없음)
    6. 변동성 스케일링으로 포지션 사이징

    입력 DataFrame 컬럼
    --------------------
    필수  : 'close' 또는 'adj_close'
    선택  : 'sector'        (섹터 중립화)
             'market_cap'   (시가총액 가중)
             'volume'       (유동성 필터)
    """

    STRATEGY_TYPE    = StrategyType.MOMENTUM
    REQUIRED_COLUMNS = ["close"]
    MIN_HISTORY      = 280   # 12개월 + 여유분

    DEFAULT_PARAMS: Dict[str, Any] = {
        "formation_months":  12,     # 수익률 측정 기간 (월)
        "skip_months":        1,     # 최근 제외 기간 (월)
        "holding_months":     1,     # 보유 기간 (월)
        "long_quantile":     0.30,   # 상위 30% 매수
        "short_quantile":    0.30,   # 하위 30% 매도
        "sector_neutral":   False,   # 섹터 중립화 여부
        "score_method":    "zscore", # 'zscore' | 'rank'
        "vol_target":        0.12,   # 변동성 타겟
        "min_stocks":         5,     # 유효 신호를 위한 최소 종목 수
        "liquidity_filter":  True,   # 유동성 필터 (거래량)
        "smooth_span":        2,     # 신호 스무딩
        "winsorise_pct":     0.05,   # 수익률 윈저라이즈 백분위
    }

    def __init__(
        self,
        name:     str                      = "cross_sectional_momentum",
        universe: Optional[List[str]]      = None,
        params:   Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        merged = {**self.DEFAULT_PARAMS, **(params or {})}
        super().__init__(name=name, universe=universe or [], params=merged, **kwargs)

        self.formation_months = self.params["formation_months"]
        self.skip_months      = self.params["skip_months"]
        self.holding_months   = self.params["holding_months"]
        self.long_quantile    = self.params["long_quantile"]
        self.short_quantile   = self.params["short_quantile"]
        self.sector_neutral   = self.params["sector_neutral"]
        self.score_method     = self.params["score_method"]
        self.vol_target       = self.params["vol_target"]
        self.min_stocks       = self.params["min_stocks"]
        self.liquidity_filter = self.params["liquidity_filter"]
        self.smooth_span      = self.params["smooth_span"]
        self.winsorise_pct    = self.params["winsorise_pct"]

    # ══════════════════════════════════════════
    # 모멘텀 스코어 계산
    # ══════════════════════════════════════════

    def _formation_return(
        self,
        prices: pd.Series,
        as_of:  pd.Timestamp,
    ) -> float:
        """(formation - skip)개월 구간 수익률"""
        end_date   = as_of - pd.DateOffset(months=self.skip_months)
        start_date = as_of - pd.DateOffset(months=self.formation_months)

        end_slice   = prices.loc[prices.index <= end_date]
        start_slice = prices.loc[
            (prices.index >= start_date) &
            (prices.index <= start_date + pd.DateOffset(days=15))
        ]

        if end_slice.empty or start_slice.empty:
            return np.nan

        end_p   = end_slice.iloc[-1]
        start_p = start_slice.iloc[0]

        if start_p <= 0:
            return np.nan

        return (end_p / start_p) - 1.0

    def _compute_momentum_scores(
        self,
        prices_dict: Dict[str, pd.Series],
        as_of:       pd.Timestamp,
    ) -> pd.Series:
        """
        전체 유니버스 모멘텀 스코어 계산 (정규화 포함)

        Returns
        -------
        pd.Series : ticker → normalised score [-1, 1]
        """
        raw_returns: Dict[str, float] = {}
        for ticker, prices in prices_dict.items():
            ret = self._formation_return(prices, as_of)
            if not np.isnan(ret):
                raw_returns[ticker] = ret

        if len(raw_returns) < self.min_stocks:
            self.logger.warning(
                "[%s] 유효 종목 수 부족: %d (최소 %d)",
                self.name, len(raw_returns), self.min_stocks,
            )
            return pd.Series(dtype=float)

        ret_series = pd.Series(raw_returns)

        # 윈저라이즈
        if self.winsorise_pct > 0:
            lo = ret_series.quantile(self.winsorise_pct)
            hi = ret_series.quantile(1.0 - self.winsorise_pct)
            ret_series = ret_series.clip(lo, hi)

        # 정규화
        if self.score_method == "zscore":
            mu, sd = ret_series.mean(), ret_series.std()
            if sd == 0:
                return pd.Series(0.0, index=ret_series.index)
            scores = ((ret_series - mu) / sd).clip(-3, 3) / 3.0
        else:  # rank
            scores = (ret_series.rank(pct=True) * 2 - 1).clip(-1, 1)

        return scores

    # ── 섹터 중립화 ──────────────────────────

    def _sector_neutralise(
        self,
        scores:      pd.Series,
        sector_map:  Dict[str, str],
    ) -> pd.Series:
        """
        섹터 내 Z-score 차감으로 섹터 편향 제거

        Parameters
        ----------
        scores     : ticker → raw_score
        sector_map : ticker → sector 이름
        """
        neutralised = scores.copy()
        sectors     = pd.Series(sector_map)

        for sector_name, group in sectors.groupby(sectors):
            group_tickers = [t for t in group.index if t in scores.index]
            if len(group_tickers) < 2:
                continue
            group_scores = scores[group_tickers]
            mu, sd = group_scores.mean(), group_scores.std()
            if sd == 0:
                neutralised[group_tickers] = 0.0
            else:
                neutralised[group_tickers] = ((group_scores - mu) / sd).clip(-3, 3) / 3.0

        return neutralised

    # ── 신호 → 포지션 매핑 ───────────────────

    def _scores_to_signals(
        self,
        scores:      pd.Series,
        prices_dict: Dict[str, pd.Series],
        as_of:       pd.Timestamp,
    ) -> Dict[str, Signal]:
        """
        정규화된 스코어를 개별 Signal 객체로 변환

        상위 long_quantile → LONG, 하위 short_quantile → SHORT
        """
        signals: Dict[str, Signal] = {}
        if scores.empty:
            return signals

        long_threshold  =  scores.quantile(1.0 - self.long_quantile)
        short_threshold =  scores.quantile(self.short_quantile)

        for ticker, score in scores.items():
            prices      = prices_dict.get(ticker)
            realised_vol = 0.15   # 기본값

            if prices is not None and len(prices) > 22:
                returns      = prices.pct_change().dropna()
                rv           = self._realised_vol(returns, window=21)
                if not rv.empty and not np.isnan(rv.iloc[-1]):
                    realised_vol = float(rv.iloc[-1])

            # 방향 결정
            if score >= long_threshold:
                direction = Direction.LONG
                raw_sig   = score          # 양수
                conf      = 0.5 + 0.5 * abs(score)
            elif score <= short_threshold:
                direction = Direction.SHORT
                raw_sig   = score          # 음수
                conf      = 0.5 + 0.5 * abs(score)
            else:
                signals[ticker] = Signal(
                    signal=0.0,
                    confidence=0.2,
                    direction=Direction.FLAT,
                    metadata={"score": round(score, 4), "zone": "middle"},
                )
                continue

            # 변동성 스케일링
            sized = self.volatility_scaled_size(raw_sig, max(realised_vol, 0.005), self.vol_target)

            signals[ticker] = Signal(
                signal=self._normalise_signal(sized),
                confidence=self._clip_confidence(conf),
                direction=direction,
                metadata={
                    "momentum_score":   round(score, 4),
                    "realised_vol":     round(realised_vol, 4),
                    "long_threshold":   round(long_threshold, 4),
                    "short_threshold":  round(short_threshold, 4),
                    "sector_neutral":   self.sector_neutral,
                },
            )

        return signals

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
        단일 종목 크로스섹셔널 신호
        참고: 크로스섹셔널 전략은 유니버스 전체 컨텍스트가 필요하므로
              단독 호출 시에는 절대 모멘텀만으로 대체
        """
        self.validate_features(features)
        if not self.check_min_history(features):
            return self._flat_signal("insufficient_history")

        price_col = "adj_close" if "adj_close" in features.columns else "close"
        prices    = features[price_col].dropna()
        as_of     = prices.index[-1]

        ret = self._formation_return(prices, as_of)
        if np.isnan(ret):
            return self._flat_signal("formation_return_nan")

        # 단독 호출: 절대 모멘텀 기준
        normalised = float(np.clip(ret / 0.25, -1.0, 1.0))
        direction  = self._signal_to_direction(normalised)
        confidence = abs(normalised) * 0.6   # 크로스섹션 컨텍스트 없으므로 신뢰도 낮춤

        return Signal(
            signal=normalised,
            confidence=self._clip_confidence(confidence),
            direction=direction,
            metadata={
                "formation_return":  round(ret, 4),
                "formation_months":  self.formation_months,
                "skip_months":       self.skip_months,
                "note":              "standalone_absolute_momentum",
            },
        )

    def generate_portfolio_signals(
        self,
        features:  pd.DataFrame,
        universe:  Optional[List[str]] = None,
        **kwargs:  Any,
    ) -> PortfolioSignal:
        """
        크로스섹셔널 포트폴리오 신호 생성

        Parameters
        ----------
        features : MultiIndex (ticker, date) 또는 Wide-format DataFrame
        universe : 종목 리스트
        kwargs   : sector_map (Dict[str,str]) — 섹터 중립화에 사용
        """
        tickers = universe or self.universe
        if not tickers:
            raise ValueError("universe가 비어있습니다.")

        prices_dict = self._extract_prices(features, tickers)
        if len(prices_dict) < self.min_stocks:
            return PortfolioSignal(
                signals={t: self._flat_signal("insufficient_universe") for t in tickers},
                strategy_name=self.name,
            )

        # 공통 as_of
        as_of  = max(s.index[-1] for s in prices_dict.values() if not s.empty)
        regime = self._infer_regime(prices_dict)

        # ── 모멘텀 스코어 계산 ───────────────
        scores = self._compute_momentum_scores(prices_dict, as_of)
        if scores.empty:
            return PortfolioSignal(
                signals={t: self._flat_signal("score_computation_failed") for t in tickers},
                strategy_name=self.name,
                regime=regime,
            )

        # ── 섹터 중립화 (선택) ───────────────
        sector_map: Optional[Dict[str, str]] = kwargs.get("sector_map")
        if self.sector_neutral and sector_map:
            scores = self._sector_neutralise(scores, sector_map)

        # ── 포지션 사이징 → Signal ───────────
        signals = self._scores_to_signals(scores, prices_dict, as_of)

        # 유니버스 중 스코어 없는 종목 FLAT 처리
        for ticker in tickers:
            if ticker not in signals:
                signals[ticker] = self._flat_signal("no_score")

        # ── 포트폴리오 통계 ──────────────────
        long_tickers  = [t for t, s in signals.items() if s.direction == Direction.LONG]
        short_tickers = [t for t, s in signals.items() if s.direction == Direction.SHORT]
        net_exposure  = sum(s.signal for s in signals.values())

        return PortfolioSignal(
            signals=signals,
            regime=regime,
            strategy_name=self.name,
            metadata={
                "as_of":           as_of.isoformat(),
                "n_long":          len(long_tickers),
                "n_short":         len(short_tickers),
                "n_flat":          len(tickers) - len(long_tickers) - len(short_tickers),
                "net_exposure":    round(net_exposure, 4),
                "long_tickers":    long_tickers[:10],   # 최대 10개
                "short_tickers":   short_tickers[:10],
                "score_method":    self.score_method,
                "sector_neutral":  self.sector_neutral,
                "formation_months": self.formation_months,
            },
        )

    # ══════════════════════════════════════════
    # 백테스트 유틸리티
    # ══════════════════════════════════════════

    def compute_momentum_matrix(
        self,
        features:  pd.DataFrame,
        tickers:   List[str],
        rebal_dates: Optional[pd.DatetimeIndex] = None,
    ) -> pd.DataFrame:
        """
        시간축에 따른 모멘텀 스코어 행렬 반환 (백테스트용)

        Returns
        -------
        DataFrame : index=rebal_dates, columns=tickers, values=momentum_score
        """
        prices_dict = self._extract_prices(features, tickers)

        # 리밸런싱 날짜 결정
        if rebal_dates is None:
            common_idx   = next(iter(prices_dict.values())).index
            rebal_dates  = pd.date_range(
                start=common_idx[0] + pd.DateOffset(months=self.formation_months + 1),
                end=common_idx[-1],
                freq="MS",    # 월초
            )

        records = []
        for as_of in rebal_dates:
            scores = self._compute_momentum_scores(prices_dict, as_of)
            records.append(scores.rename(as_of))

        return pd.DataFrame(records)

    def information_coefficient(
        self,
        momentum_scores: pd.DataFrame,
        forward_returns: pd.DataFrame,
        horizon:         int = 21,
    ) -> pd.Series:
        """
        IC(Information Coefficient) 계산
        Spearman 순위 상관계수 기반

        Parameters
        ----------
        momentum_scores : 날짜×종목 스코어 행렬
        forward_returns : 날짜×종목 수익률 행렬
        horizon         : 예측 대상 일수

        Returns
        -------
        pd.Series : 날짜별 IC
        """
        ics = []
        dates = momentum_scores.index

        for dt in dates:
            if dt not in forward_returns.index:
                ics.append(np.nan)
                continue
            scores   = momentum_scores.loc[dt].dropna()
            fwd_rets = forward_returns.loc[dt, scores.index].dropna()
            common   = scores.index.intersection(fwd_rets.index)
            if len(common) < 5:
                ics.append(np.nan)
                continue
            ic, _ = stats.spearmanr(scores[common], fwd_rets[common])
            ics.append(ic)

        return pd.Series(ics, index=dates, name="IC")

    # ══════════════════════════════════════════
    # 내부 헬퍼
    # ══════════════════════════════════════════

    def _extract_prices(
        self,
        features: pd.DataFrame,
        tickers:  List[str],
    ) -> Dict[str, pd.Series]:
        """feature DataFrame에서 ticker별 가격 Series 추출"""
        prices_dict: Dict[str, pd.Series] = {}
        price_col = "adj_close" if "adj_close" in features.columns else "close"

        if isinstance(features.index, pd.MultiIndex):
            idx_names = features.index.names
            ticker_level = 0 if idx_names[0] != "date" else 1
            for ticker in tickers:
                try:
                    subset = features.xs(ticker, level=ticker_level)
                    if price_col in subset.columns:
                        prices_dict[ticker] = subset[price_col].dropna()
                except KeyError:
                    continue  # ticker absent from MultiIndex; skip
            return prices_dict

        # Wide format
        for ticker in tickers:
            if ticker in features.columns:
                prices_dict[ticker] = features[ticker].dropna()

        # 단일 종목 fallback
        if not prices_dict and price_col in features.columns and len(tickers) == 1:
            prices_dict[tickers[0]] = features[price_col].dropna()

        return prices_dict

    def _infer_regime(
        self,
        prices_dict: Dict[str, pd.Series],
    ) -> MarketRegime:
        if not prices_dict:
            return MarketRegime.UNKNOWN
        proxy   = next(iter(prices_dict.values()))
        returns = proxy.pct_change().dropna()
        return self.detect_regime(returns)


# ──────────────────────────────────────────────
# 단순 동작 테스트
# ──────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    np.random.seed(0)

    dates   = pd.date_range("2021-01-01", periods=600, freq="B")
    tickers = ["AAPL", "MSFT", "GOOG", "AMZN", "META", "NVDA", "TSLA", "JPM"]

    # Wide-format 가격 DataFrame
    price_data = {}
    for tk in tickers:
        drift = np.random.uniform(-0.0002, 0.0005)
        price_data[tk] = np.cumprod(1 + np.random.randn(600) * 0.012 + drift) * 100

    features = pd.DataFrame(price_data, index=dates)
    # close 컬럼 추가 (단일 종목 테스트용)
    features["close"] = features["AAPL"]

    strat = CrossSectionalMomentumStrategy(
        name="cs_mom_test",
        universe=tickers,
        params={
            "formation_months": 6,
            "long_quantile":    0.25,
            "short_quantile":   0.25,
            "score_method":     "rank",
        },
    )

    port = strat.generate_portfolio_signals(features, universe=tickers)
    df   = port.to_dataframe()

    print("\n" + "=" * 60)
    print("CrossSectionalMomentumStrategy 테스트 결과")
    print("=" * 60)
    print(df[["signal", "confidence", "direction", "momentum_score"]].to_string())
    print(f"\nMetadata: {port.metadata}")
