"""
strategies/momentum/time_series_momentum.py

시계열 모멘텀 (Time-Series Momentum, TSMOM)
- Moskowitz, Ooi & Pedersen (2012) 원형
- 과거 수익률 부호(sign)와 변동성 스케일링 결합
- 모멘텀 크래시 방어: 시장 급락 시 노출도 자동 축소
"""


from __future__ import annotations
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import logging
from typing import Any, Dict, List, Optional, Tuple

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
# 모멘텀 크래시 방어 모듈 (독립 컴포넌트)
# ──────────────────────────────────────────────

class MomentumCrashDefense:
    """
    모멘텀 크래시 방어 메커니즘
    - 시장 급락 감지 시 모멘텀 신호 감쇠
    - 분산 증가 시 포지션 축소
    - Barroso & Santa-Clara (2015) 변동성 스케일링 차용
    """

    def __init__(
        self,
        vol_target:        float = 0.40,   # 연간 변동성 타겟
        drawdown_floor:    float = -0.20,  # 드로우다운 임계값 (이하면 감쇠)
        bear_market_ma:    int   = 200,    # 베어마켓 판단 MA 기간
        vol_lookback:      int   = 21,     # 변동성 측정 윈도우
        crash_scale:       float = 0.25,   # 크래시 감지 시 배율
    ) -> None:
        self.vol_target     = vol_target
        self.drawdown_floor = drawdown_floor
        self.bear_market_ma = bear_market_ma
        self.vol_lookback   = vol_lookback
        self.crash_scale    = crash_scale

    def compute_vol_scalar(
        self,
        returns:   pd.Series,
        as_of_idx: int = -1,
    ) -> float:
        """
        변동성 역수 스케일링 계수
        scalar = vol_target / realised_vol
        """
        window  = min(self.vol_lookback, len(returns) - 1)
        if window < 5:
            return 1.0

        rv = returns.iloc[max(0, as_of_idx - window): as_of_idx if as_of_idx != -1 else None]
        if rv.empty or rv.std() == 0:
            return 1.0

        ann_vol = rv.std() * (252 ** 0.5)
        return min(self.vol_target / ann_vol, 3.0)   # 최대 3배 레버리지

    def compute_drawdown(
        self,
        prices: pd.Series,
        window: int = 252,
    ) -> float:
        """최근 window 기간 내 최대 드로우다운"""
        recent = prices.iloc[-window:]
        peak   = recent.expanding().max()
        dd     = (recent - peak) / peak
        return float(dd.iloc[-1])

    def is_bear_market(
        self,
        prices: pd.Series,
    ) -> bool:
        """현재 가격이 200일 MA 아래이면 베어마켓"""
        if len(prices) < self.bear_market_ma:
            return False
        ma  = prices.rolling(self.bear_market_ma).mean().iloc[-1]
        cur = prices.iloc[-1]
        return cur < ma

    def crash_multiplier(
        self,
        returns:  pd.Series,
        prices:   pd.Series,
    ) -> Tuple[float, Dict[str, Any]]:
        """
        크래시 방어 배율 계산 [0, 1]
        - 정상: 1.0
        - 베어마켓 진입: 0.5
        - 드로우다운 초과: crash_scale
        - 변동성 급등: 변동성 역수

        Returns
        -------
        (multiplier, debug_info)
        """
        bear  = self.is_bear_market(prices)
        dd    = self.compute_drawdown(prices)
        vol_s = self.compute_vol_scalar(returns)

        # 드로우다운 심각 → 대폭 감쇠
        if dd < self.drawdown_floor:
            mult = self.crash_scale
            reason = f"drawdown_breach({dd:.1%})"
        elif bear:
            mult   = 0.5
            reason = "bear_market"
        else:
            mult   = min(vol_s, 1.5)   # 변동성 스케일링 (최대 150%)
            reason = f"vol_scaled({vol_s:.2f})"

        debug = {
            "is_bear_market":  bear,
            "drawdown":        round(dd, 4),
            "vol_scalar":      round(vol_s, 4),
            "crash_multiplier": round(mult, 4),
            "reason":          reason,
        }
        return float(np.clip(mult, 0.0, 3.0)), debug


# ──────────────────────────────────────────────
# 메인 전략 클래스
# ──────────────────────────────────────────────

class TimeSeriesMomentumStrategy(BaseStrategy, SignalSmoothingMixin, PositionSizingMixin):
    """
    시계열 모멘텀 (TSMOM) + 모멘텀 크래시 방어

    핵심 공식 (Moskowitz et al.)
    ----------------------------
        position_t = sign(r_{t-L:t}) × (vol_target / σ_t)

    확장
    ----
    - 멀티 룩백 앙상블 (1M, 3M, 6M, 12M)
    - 크래시 방어 배율 적용
    - 신호 스무딩 (EWM)

    입력 DataFrame 컬럼
    --------------------
    필수 : 'close' 또는 'adj_close'
    선택 : 'volume', 'market_cap'
    """

    STRATEGY_TYPE    = StrategyType.MOMENTUM
    REQUIRED_COLUMNS = ["close"]
    MIN_HISTORY      = 260

    DEFAULT_PARAMS: Dict[str, Any] = {
        # 룩백 기간 (월): 단일 값 또는 리스트
        "lookback_months":     [1, 3, 6, 12],
        # 각 룩백 가중치 (None이면 균등)
        "lookback_weights":    None,
        # 변동성 타겟 (연간) — 0.40은 과도한 레버리지 유발, 0.20으로 조정
        "vol_target":          0.20,
        # 변동성 측정 윈도우 (거래일)
        "vol_window":          21,
        # 모멘텀 크래시 방어 활성화
        "crash_defense":       True,
        # 크래시 방어 파라미터 — 더 빠른 방어 진입
        "crash_defense_params": {
            "vol_target":     0.20,
            "drawdown_floor": -0.15,  # 기존 -0.20 → 더 빠른 방어 진입
            "bear_market_ma": 200,
            "vol_lookback":   21,
            "crash_scale":    0.20,   # 크래시 시 포지션 더 공격적 축소
        },
        # 신호 스무딩 강화
        "smooth_span":         5,
        # 최대 단일 자산 포지션 배율 — 레버리지 한도 감소
        "max_leverage":        1.5,
        # 신호 부호만 사용 여부 (True: ±1, False: 연속값)
        "sign_only":           False,
    }

    def __init__(
        self,
        name:     str                      = "tsmom",
        universe: Optional[List[str]]      = None,
        params:   Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        merged = {**self.DEFAULT_PARAMS, **(params or {})}
        super().__init__(name=name, universe=universe or [], params=merged, **kwargs)

        # 룩백 기간 정규화
        lb = self.params["lookback_months"]
        self.lookback_months: List[int] = lb if isinstance(lb, list) else [lb]

        # 가중치 정규화
        w = self.params["lookback_weights"]
        if w is None:
            n = len(self.lookback_months)
            self.lookback_weights = [1.0 / n] * n
        else:
            total = sum(w)
            self.lookback_weights = [x / total for x in w]

        self.vol_target   = self.params["vol_target"]
        self.vol_window   = self.params["vol_window"]
        self.smooth_span  = self.params["smooth_span"]
        self.max_leverage = self.params["max_leverage"]
        self.sign_only    = self.params["sign_only"]

        # 크래시 방어 모듈
        self.crash_defense_enabled = self.params["crash_defense"]
        self.crash_defense = MomentumCrashDefense(
            **self.params.get("crash_defense_params", {})
        )

    # ══════════════════════════════════════════
    # 핵심 신호 계산
    # ══════════════════════════════════════════

    def _lookback_return(
        self,
        prices:         pd.Series,
        months:         int,
        as_of:          pd.Timestamp,
        skip_days:      int = 0,
    ) -> float:
        """특정 룩백 기간 총 수익률"""
        end_idx   = prices.index.searchsorted(as_of) if as_of in prices.index \
                    else prices.index.searchsorted(as_of, side="right") - 1
        if end_idx < 0 or end_idx >= len(prices):
            return np.nan

        # skip_days 적용
        end_idx  = max(0, end_idx - skip_days)
        end_p    = prices.iloc[end_idx]

        # months 전 날짜
        start_dt  = prices.index[end_idx] - pd.DateOffset(months=months)
        start_idx = prices.index.searchsorted(start_dt)
        if start_idx >= end_idx:
            return np.nan

        start_p = prices.iloc[start_idx]
        if not np.isfinite(start_p) or start_p <= 0:
            return np.nan

        return (end_p / start_p) - 1.0

    def _multi_lookback_signal(
        self,
        prices: pd.Series,
        as_of:  pd.Timestamp,
    ) -> Tuple[float, Dict[str, float]]:
        """
        멀티 룩백 앙상블 신호

        Returns
        -------
        (combined_signal [-1,1], {lookback_month: return})
        """
        lb_returns: Dict[str, float] = {}
        weighted_sum = 0.0
        weight_sum   = 0.0

        for lb, w in zip(self.lookback_months, self.lookback_weights):
            ret = self._lookback_return(prices, lb, as_of)
            if np.isnan(ret):
                continue
            lb_returns[f"r_{lb}m"] = round(ret, 4)

            if self.sign_only:
                contribution = np.sign(ret) * w
            else:
                # 연속값: 수익률을 30% 기준으로 정규화
                normalised   = float(np.clip(ret / 0.30, -1.0, 1.0))
                contribution = normalised * w

            weighted_sum += contribution
            weight_sum   += w

        if weight_sum == 0:
            return np.nan, lb_returns

        combined = weighted_sum / weight_sum
        return float(np.clip(combined, -1.0, 1.0)), lb_returns

    def _volatility_scale(
        self,
        returns: pd.Series,
    ) -> float:
        """변동성 스케일 팩터 계산"""
        if len(returns) < self.vol_window // 2:
            return 1.0
        rv = self._realised_vol(returns, window=self.vol_window)
        if rv.empty or rv.iloc[-1] == 0 or np.isnan(rv.iloc[-1]):
            return 1.0
        return min(self.vol_target / rv.iloc[-1], self.max_leverage)

    # ══════════════════════════════════════════
    # BaseStrategy 구현
    # ══════════════════════════════════════════

    def generate_signal(
        self,
        features: pd.DataFrame,
        ticker:   str,
        **kwargs: Any,
    ) -> Signal:
        """단일 종목 TSMOM 신호"""
        self.validate_features(features)
        if not self.check_min_history(features):
            return self._flat_signal("insufficient_history")

        price_col = "adj_close" if "adj_close" in features.columns else "close"
        prices    = features[price_col].dropna()
        returns   = prices.pct_change().dropna()
        as_of     = prices.index[-1]

        # ── 멀티 룩백 신호 ────────────────────
        raw_signal, lb_returns = self._multi_lookback_signal(prices, as_of)
        if np.isnan(raw_signal):
            return self._flat_signal("lookback_return_nan")

        # ── 변동성 스케일링 ───────────────────
        vol_scalar = self._volatility_scale(returns)
        scaled     = float(np.clip(raw_signal * vol_scalar, -self.max_leverage, self.max_leverage))

        # ── 크래시 방어 ───────────────────────
        crash_mult   = 1.0
        crash_debug  = {}
        if self.crash_defense_enabled and len(prices) > 50:
            crash_mult, crash_debug = self.crash_defense.crash_multiplier(returns, prices)
            scaled *= crash_mult

        final_signal = self._normalise_signal(scaled)
        direction    = self._signal_to_direction(final_signal)

        # ── 신뢰도 계산 ───────────────────────
        # 멀티 룩백 일관성 → 신뢰도 부스트
        sign_consistency = self._signal_consistency(lb_returns)
        confidence       = 0.4 + 0.4 * abs(raw_signal) + 0.2 * sign_consistency

        return Signal(
            signal=final_signal,
            confidence=self._clip_confidence(confidence),
            direction=direction,
            metadata={
                **lb_returns,
                "raw_signal":       round(raw_signal, 4),
                "vol_scalar":       round(vol_scalar, 4),
                "crash_mult":       round(crash_mult, 4),
                "sign_consistency": round(sign_consistency, 4),
                **crash_debug,
            },
        )

    def generate_portfolio_signals(
        self,
        features:  pd.DataFrame,
        universe:  Optional[List[str]] = None,
        **kwargs:  Any,
    ) -> PortfolioSignal:
        """포트폴리오 수준 TSMOM 신호"""
        tickers = universe or self.universe
        if not tickers:
            raise ValueError("universe가 비어있습니다.")

        prices_dict = self._extract_prices(features, tickers)
        signals: Dict[str, Signal] = {}
        regime  = MarketRegime.UNKNOWN

        for ticker in tickers:
            if ticker not in prices_dict:
                signals[ticker] = self._flat_signal("price_data_missing")
                continue

            prices  = prices_dict[ticker]
            # 단일 종목용 임시 DataFrame 구성
            ticker_df = prices.to_frame(name="close")

            try:
                sig = self.generate_signal(ticker_df, ticker)
            except Exception as e:
                self.logger.error("[%s] 신호 생성 실패: %s", ticker, e)
                sig = self._flat_signal(str(e))

            signals[ticker] = sig

        # 체제 감지 (첫 번째 자산 proxy)
        if prices_dict:
            proxy   = next(iter(prices_dict.values()))
            returns = proxy.pct_change().dropna()
            regime  = self.detect_regime(returns)

        # 포트폴리오 집계 통계
        all_signals  = [s.signal for s in signals.values()]
        avg_signal   = float(np.mean(all_signals)) if all_signals else 0.0
        net_exposure = float(np.sum(all_signals))

        return PortfolioSignal(
            signals=signals,
            regime=regime,
            strategy_name=self.name,
            metadata={
                "avg_signal":           round(avg_signal, 4),
                "net_exposure":         round(net_exposure, 4),
                "lookback_months":      self.lookback_months,
                "lookback_weights":     [round(w, 3) for w in self.lookback_weights],
                "crash_defense":        self.crash_defense_enabled,
                "vol_target":           self.vol_target,
                "n_long":  sum(1 for s in signals.values() if s.direction == Direction.LONG),
                "n_short": sum(1 for s in signals.values() if s.direction == Direction.SHORT),
            },
        )

    # ══════════════════════════════════════════
    # 분석 유틸리티
    # ══════════════════════════════════════════

    def compute_tsmom_series(
        self,
        prices:   pd.Series,
        rebal_freq: str = "M",
    ) -> pd.DataFrame:
        """
        시계열 전체 TSMOM 신호 이력 계산 (백테스트용)

        Returns
        -------
        DataFrame : columns = [raw_signal, vol_scalar, crash_mult, final_signal]
        """
        rebal_dates = pd.date_range(
            start=prices.index[0] + pd.DateOffset(months=max(self.lookback_months) + 1),
            end=prices.index[-1],
            freq=rebal_freq,
        )

        records = []
        returns = prices.pct_change().dropna()

        for dt in rebal_dates:
            prices_to_dt = prices.loc[prices.index <= dt]
            returns_to_dt = returns.loc[returns.index <= dt]

            raw, lb_rets = self._multi_lookback_signal(prices_to_dt, dt)
            if np.isnan(raw):
                continue

            vol_s = self._volatility_scale(returns_to_dt)

            crash_m = 1.0
            if self.crash_defense_enabled and len(prices_to_dt) > 50:
                crash_m, _ = self.crash_defense.crash_multiplier(returns_to_dt, prices_to_dt)

            final = float(np.clip(raw * vol_s * crash_m, -1, 1))
            records.append({
                "date":         dt,
                "raw_signal":   raw,
                "vol_scalar":   vol_s,
                "crash_mult":   crash_m,
                "final_signal": final,
                **lb_rets,
            })

        return pd.DataFrame(records).set_index("date")

    def signal_decay_analysis(
        self,
        prices:          pd.Series,
        max_hold_days:   int = 126,
    ) -> pd.Series:
        """
        신호 감쇠 분석: 보유 기간별 자기상관계수

        Returns
        -------
        pd.Series : lag(일) → autocorrelation
        """
        signal_ts = self.compute_tsmom_series(prices, rebal_freq="B")
        if "final_signal" not in signal_ts.columns:
            return pd.Series(dtype=float)

        sigs  = signal_ts["final_signal"]
        lags  = range(1, min(max_hold_days, len(sigs) - 1))
        acf   = {lag: sigs.autocorr(lag=lag) for lag in lags}
        return pd.Series(acf, name="signal_autocorr")

    # ══════════════════════════════════════════
    # 내부 헬퍼
    # ══════════════════════════════════════════

    def _signal_consistency(self, lb_returns: Dict[str, float]) -> float:
        """
        멀티 룩백 신호 방향 일관성 [0, 1]
        모든 룩백이 같은 방향이면 1.0
        """
        signs = [np.sign(v) for v in lb_returns.values() if v != 0]
        if not signs:
            return 0.0
        return abs(sum(signs)) / len(signs)

    def _extract_prices(
        self,
        features: pd.DataFrame,
        tickers:  List[str],
    ) -> Dict[str, pd.Series]:
        prices_dict: Dict[str, pd.Series] = {}
        price_col = "adj_close" if "adj_close" in features.columns else "close"

        if isinstance(features.index, pd.MultiIndex):
            idx_names    = features.index.names
            ticker_level = 0 if idx_names[0] != "date" else 1
            for ticker in tickers:
                try:
                    subset = features.xs(ticker, level=ticker_level)
                    if price_col in subset.columns:
                        prices_dict[ticker] = subset[price_col].dropna()
                except KeyError:
                    continue  # ticker absent from MultiIndex; skip
            return prices_dict

        for ticker in tickers:
            if ticker in features.columns:
                prices_dict[ticker] = features[ticker].dropna()

        if not prices_dict and price_col in features.columns and len(tickers) == 1:
            prices_dict[tickers[0]] = features[price_col].dropna()

        return prices_dict


# ──────────────────────────────────────────────
# 단순 동작 테스트
# ──────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    np.random.seed(7)

    dates   = pd.date_range("2020-01-01", periods=750, freq="B")
    tickers = ["SPY", "QQQ", "IWM", "EFA", "EEM"]

    price_data = {}
    for tk in tickers:
        drift = np.random.uniform(-0.0003, 0.0006)
        price_data[tk] = np.cumprod(1 + np.random.randn(750) * 0.013 + drift) * 100

    features = pd.DataFrame(price_data, index=dates)
    features["close"] = features["SPY"]

    strat = TimeSeriesMomentumStrategy(
        name="tsmom_test",
        universe=tickers,
        params={
            "lookback_months": [1, 3, 6, 12],
            "lookback_weights": [0.1, 0.2, 0.3, 0.4],
            "crash_defense":   True,
            "sign_only":       False,
        },
    )

    port = strat.generate_portfolio_signals(features, universe=tickers)
    df   = port.to_dataframe()

    print("\n" + "=" * 65)
    print("TimeSeriesMomentumStrategy (TSMOM) 테스트 결과")
    print("=" * 65)
    print(df[["signal", "confidence", "direction", "vol_scalar", "crash_mult"]].to_string())
    print(f"\nPortfolio Metadata:")
    for k, v in port.metadata.items():
        print(f"  {k}: {v}")

    # 신호 이력 계산
    spy_prices = features["SPY"]
    spy_series = strat.compute_tsmom_series(spy_prices, rebal_freq="M")
    print(f"\nSPY TSMOM 이력 (마지막 6행):\n{spy_series.tail(6).to_string()}")
