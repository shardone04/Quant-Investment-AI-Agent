"""
strategies/base_strategy.py

추상 기반 클래스 - 모든 전략의 표준 인터페이스 정의
Feature Engineering 모듈의 출력 DataFrame을 입력으로 받아 신호를 생성
"""


from __future__ import annotations
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# 열거형 / 상수
# ──────────────────────────────────────────────

class Direction(str, Enum):
    LONG   = "long"
    SHORT  = "short"
    FLAT   = "flat"


class StrategyRegime(str, Enum):
    """전략 내부 시장 체제 — core.market_regime.MarketRegime(거시)과 구분.
    strategy_combiner 및 factor_timing에서 공유."""
    BULL_TREND   = "bull_trend"
    BEAR_TREND   = "bear_trend"
    HIGH_VOL     = "high_vol"
    LOW_VOL      = "low_vol"
    RISK_OFF     = "risk_off"
    RISK_ON      = "risk_on"
    UNKNOWN      = "unknown"

# 하위 호환성을 위한 alias (기존 코드가 MarketRegime을 참조하는 경우)
MarketRegime = StrategyRegime


class StrategyType(str, Enum):
    MOMENTUM       = "momentum"
    MEAN_REVERSION = "mean_reversion"
    FACTOR         = "factor"
    ML_BASED       = "ml_based"
    ENSEMBLE       = "ensemble"


# ──────────────────────────────────────────────
# 핵심 데이터 구조
# ──────────────────────────────────────────────

@dataclass
class Signal:
    """
    단일 자산에 대한 전략 신호

    Attributes
    ----------
    signal     : float [-1, 1]  음수=매도, 0=중립, 양수=매수
    confidence : float [0, 1]   신호 신뢰도 (0 = 무신뢰, 1 = 최고 신뢰)
    direction  : Direction      LONG / SHORT / FLAT
    timestamp  : datetime       신호 생성 시각
    metadata   : dict           전략별 추가 정보 (이유, 중간값 등)
    """
    signal:     float
    confidence: float
    direction:  Direction
    timestamp:  datetime          = field(default_factory=datetime.utcnow)
    metadata:   Dict[str, Any]    = field(default_factory=dict)

    # ── 후처리 검증 ──
    def __post_init__(self) -> None:
        self.signal     = float(np.clip(self.signal,     -1.0, 1.0))
        self.confidence = float(np.clip(self.confidence,  0.0, 1.0))

        # direction이 문자열로 전달된 경우 자동 변환
        if isinstance(self.direction, str):
            self.direction = Direction(self.direction.lower())

    # ── 편의 프로퍼티 ──
    @property
    def is_actionable(self) -> bool:
        """confidence 임계값 이상이고 FLAT이 아닌 경우 True"""
        return self.direction != Direction.FLAT and self.confidence > 0.0

    @property
    def signed_confidence(self) -> float:
        """방향을 반영한 부호 있는 신뢰도 (= signal × confidence)"""
        return self.signal * self.confidence

    def to_dict(self) -> Dict[str, Any]:
        return {
            "signal":           self.signal,
            "confidence":       self.confidence,
            "direction":        self.direction.value,
            "timestamp":        self.timestamp.isoformat(),
            **self.metadata,
        }

    def __repr__(self) -> str:
        return (
            f"Signal(signal={self.signal:+.3f}, "
            f"confidence={self.confidence:.3f}, "
            f"direction={self.direction.value})"
        )


@dataclass
class PortfolioSignal:
    """
    여러 자산에 대한 포트폴리오 수준 신호 (strategy_combiner 출력)
    """
    signals:        Dict[str, Signal]          # ticker → Signal
    regime:         MarketRegime               = MarketRegime.UNKNOWN
    strategy_name:  str                        = ""
    timestamp:      datetime                   = field(default_factory=datetime.utcnow)
    metadata:       Dict[str, Any]             = field(default_factory=dict)

    def to_dataframe(self) -> pd.DataFrame:
        rows = []
        for ticker, sig in self.signals.items():
            row = {"ticker": ticker, **sig.to_dict()}
            rows.append(row)
        return pd.DataFrame(rows).set_index("ticker")


# ──────────────────────────────────────────────
# 추상 기반 클래스
# ──────────────────────────────────────────────

class BaseStrategy(ABC):
    """
    모든 전략의 추상 기반 클래스

    하위 클래스가 반드시 구현해야 할 메서드
    ─────────────────────────────────────────
    - generate_signal(features, ticker, **kwargs) → Signal
    - generate_portfolio_signals(features, universe, **kwargs) → PortfolioSignal

    선택적 오버라이드
    ─────────────────────────────────────────
    - fit(features, **kwargs)          : 모델 학습 (ML 전략 등)
    - update(new_features, **kwargs)   : 증분 업데이트
    - validate_features(features)      : 필요한 컬럼 검증
    """

    # 하위 클래스에서 설정
    STRATEGY_TYPE:    StrategyType = StrategyType.MOMENTUM
    REQUIRED_COLUMNS: List[str]    = []       # feature 필수 컬럼 목록
    MIN_HISTORY:      int          = 252      # 최소 필요 행(거래일) 수

    def __init__(
        self,
        name:              str,
        universe:          Optional[List[str]] = None,
        confidence_floor:  float               = 0.0,
        confidence_ceil:   float               = 1.0,
        signal_threshold:  float               = 0.0,
        params:            Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Parameters
        ----------
        name              : 전략 고유 이름
        universe          : 거래 대상 종목 리스트 (None이면 동적으로 결정)
        confidence_floor  : 신뢰도 하한 클리핑
        confidence_ceil   : 신뢰도 상한 클리핑
        signal_threshold  : 이 절댓값 미만 신호는 FLAT 처리
        params            : 전략별 하이퍼파라미터 딕셔너리
        """
        self.name             = name
        self.universe         = universe or []
        self.confidence_floor = confidence_floor
        self.confidence_ceil  = confidence_ceil
        self.signal_threshold = signal_threshold
        self.params           = params or {}
        self._is_fitted       = False

        self._setup_logger()
        self.logger.info("Strategy '%s' initialised (type=%s)", self.name, self.STRATEGY_TYPE.value)

    # ── 로거 설정 ──────────────────────────────
    def _setup_logger(self) -> None:
        self.logger = logging.getLogger(f"{__name__}.{self.name}")

    # ══════════════════════════════════════════
    # 추상 메서드 (반드시 구현)
    # ══════════════════════════════════════════

    @abstractmethod
    def generate_signal(
        self,
        features: pd.DataFrame,
        ticker:   str,
        **kwargs: Any,
    ) -> Signal:
        """
        단일 종목에 대한 신호 생성

        Parameters
        ----------
        features : feature_engineering 모듈 출력 DataFrame
                   index = DatetimeIndex, columns = feature 이름
        ticker   : 종목 코드
        **kwargs : 전략별 추가 인자

        Returns
        -------
        Signal
        """
        ...

    @abstractmethod
    def generate_portfolio_signals(
        self,
        features:  pd.DataFrame,
        universe:  Optional[List[str]] = None,
        **kwargs:  Any,
    ) -> PortfolioSignal:
        """
        포트폴리오 전체에 대한 신호 생성

        Parameters
        ----------
        features : feature_engineering 모듈 출력 DataFrame
                   MultiIndex (ticker, date) 또는 단일 인덱스
        universe : 이번 호출에서 사용할 종목 리스트 (None이면 self.universe)
        **kwargs : 전략별 추가 인자

        Returns
        -------
        PortfolioSignal
        """
        ...

    # ══════════════════════════════════════════
    # 선택적 오버라이드
    # ══════════════════════════════════════════

    def fit(self, features: pd.DataFrame, **kwargs: Any) -> "BaseStrategy":
        """
        모델 학습 (ML 기반 전략에서 주로 사용)
        기본 구현은 _is_fitted 플래그만 설정
        """
        self._is_fitted = True
        self.logger.info("Strategy '%s' fitted.", self.name)
        return self

    def update(self, new_features: pd.DataFrame, **kwargs: Any) -> "BaseStrategy":
        """
        증분 업데이트 (온라인 학습 등)
        기본 구현은 재학습(fit) 위임
        """
        return self.fit(new_features, **kwargs)

    # ══════════════════════════════════════════
    # 공통 유틸리티 (하위 클래스에서 활용)
    # ══════════════════════════════════════════

    def validate_features(self, features: pd.DataFrame) -> bool:
        """
        REQUIRED_COLUMNS가 모두 있는지 검증
        누락된 컬럼이 있으면 ValueError 발생
        """
        if not self.REQUIRED_COLUMNS:
            return True

        missing = [c for c in self.REQUIRED_COLUMNS if c not in features.columns]
        if missing:
            raise ValueError(
                f"[{self.name}] 필수 컬럼 누락: {missing}\n"
                f"사용 가능한 컬럼: {list(features.columns)}"
            )
        return True

    def check_min_history(self, features: pd.DataFrame) -> bool:
        """최소 필요 행 수 충족 여부 확인"""
        if len(features) < self.MIN_HISTORY:
            self.logger.warning(
                "[%s] 데이터 부족: %d행 (최소 %d행 필요)",
                self.name, len(features), self.MIN_HISTORY,
            )
            return False
        return True

    # ── 신호 정규화 헬퍼 ──────────────────────

    def _normalise_signal(self, raw: float) -> float:
        """원시 신호를 [-1, 1]로 정규화"""
        return float(np.clip(raw, -1.0, 1.0))

    def _rank_normalise(self, series: pd.Series) -> pd.Series:
        """시계열 / 크로스섹션을 [-1, 1] 랭크 정규화"""
        ranked = series.rank(pct=True)       # [0, 1]
        return (ranked * 2 - 1).clip(-1, 1)  # [-1, 1]

    def _zscore_normalise(
        self,
        series:  pd.Series,
        window:  int = 252,
        clip_at: float = 3.0,
    ) -> pd.Series:
        """롤링 Z-score 정규화 후 clip_at으로 클리핑"""
        mu  = series.rolling(window, min_periods=window // 4).mean()
        std = series.rolling(window, min_periods=window // 4).std()
        z   = (series - mu) / std.replace(0, np.nan)
        return z.clip(-clip_at, clip_at) / clip_at  # [-1, 1]로 스케일

    # ── 방향 결정 헬퍼 ────────────────────────

    def _signal_to_direction(self, signal: float) -> Direction:
        """신호 값을 Direction 열거형으로 변환"""
        if abs(signal) <= self.signal_threshold:
            return Direction.FLAT
        return Direction.LONG if signal > 0 else Direction.SHORT

    # ── 신뢰도 클리핑 헬퍼 ───────────────────

    def _clip_confidence(self, confidence: float) -> float:
        return float(np.clip(confidence, self.confidence_floor, self.confidence_ceil))

    # ── FLAT 신호 팩토리 ─────────────────────

    def _flat_signal(self, reason: str = "") -> Signal:
        """데이터 부족 / 조건 미충족 시 반환할 FLAT 신호"""
        return Signal(
            signal=0.0,
            confidence=0.0,
            direction=Direction.FLAT,
            metadata={"reason": reason or "insufficient_data"},
        )

    # ── 변동성 추정 헬퍼 ─────────────────────

    @staticmethod
    def _realised_vol(
        returns: pd.Series,
        window:  int  = 21,
        annualise: bool = True,
    ) -> pd.Series:
        """
        롤링 실현 변동성 계산

        Parameters
        ----------
        returns   : 일별 수익률 Series
        window    : 롤링 윈도우 (거래일)
        annualise : True이면 √252 스케일

        Returns
        -------
        pd.Series
        """
        vol = returns.rolling(window, min_periods=window // 2).std()
        return vol * (252 ** 0.5) if annualise else vol

    # ── 공적분 / 상관관계 헬퍼 ───────────────

    @staticmethod
    def _rolling_corr(
        s1: pd.Series,
        s2: pd.Series,
        window: int = 63,
    ) -> pd.Series:
        return s1.rolling(window).corr(s2)

    # ── 시장 체제 감지 (기본 구현) ───────────

    @staticmethod
    def detect_regime(
        market_returns: pd.Series,
        vol_window:     int   = 21,
        trend_window:   int   = 200,
        vol_threshold:  float = 0.20,
    ) -> StrategyRegime:
        """
        간단한 규칙 기반 시장 체제 감지

        하위 클래스나 strategy_combiner에서 오버라이드 가능
        """
        if market_returns.empty or len(market_returns) < trend_window:
            return StrategyRegime.UNKNOWN

        current_price  = market_returns.iloc[-1]
        ma200          = market_returns.rolling(trend_window).mean().iloc[-1]
        realised_vol   = market_returns.rolling(vol_window).std().iloc[-1] * (252 ** 0.5)

        if realised_vol > vol_threshold:
            return StrategyRegime.HIGH_VOL

        if current_price > ma200:
            return StrategyRegime.BULL_TREND

        return StrategyRegime.BEAR_TREND

    # ══════════════════════════════════════════
    # 매직 메서드
    # ══════════════════════════════════════════

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"name='{self.name}', "
            f"type={self.STRATEGY_TYPE.value}, "
            f"fitted={self._is_fitted})"
        )

    def __str__(self) -> str:
        return self.name


# ──────────────────────────────────────────────
# 믹스인: 공통 기능 선택적 상속
# ──────────────────────────────────────────────

class SignalSmoothingMixin:
    """신호 스무딩 기능 믹스인"""

    def smooth_signal(
        self,
        signal_series: pd.Series,
        method:        str = "ewm",
        span:          int = 5,
    ) -> pd.Series:
        """
        신호 시계열을 스무딩

        Parameters
        ----------
        signal_series : 날짜 인덱스 신호 시계열
        method        : 'ewm' | 'sma' | 'median'
        span          : 스무딩 윈도우
        """
        if method == "ewm":
            return signal_series.ewm(span=span, adjust=False).mean()
        elif method == "sma":
            return signal_series.rolling(span, min_periods=1).mean()
        elif method == "median":
            return signal_series.rolling(span, min_periods=1).median()
        else:
            raise ValueError(f"알 수 없는 스무딩 방법: {method}")


class PositionSizingMixin:
    """포지션 사이징 기능 믹스인"""

    def volatility_scaled_size(
        self,
        signal:         float,
        realised_vol:   float,
        target_vol:     float = 0.15,
        max_leverage:   float = 2.0,
    ) -> float:
        """
        변동성 타겟팅 기반 포지션 크기 계산

        size = signal × (target_vol / realised_vol), |size| ≤ max_leverage
        """
        if realised_vol <= 0:
            return 0.0
        raw_size = signal * (target_vol / realised_vol)
        return float(np.clip(raw_size, -max_leverage, max_leverage))

    def kelly_fraction(
        self,
        win_rate:       float,
        avg_win:        float,
        avg_loss:       float,
        fraction:       float = 0.25,   # 풀 켈리의 몇 분의 1
    ) -> float:
        """
        켈리 기준 포지션 크기 (fractional Kelly)

        f* = (p × b - q) / b
        """
        if avg_loss == 0:
            return 0.0
        b  = avg_win / abs(avg_loss)
        q  = 1 - win_rate
        f_star = (win_rate * b - q) / b
        return float(np.clip(f_star * fraction, 0.0, 1.0))


# ──────────────────────────────────────────────
# 간단한 동작 테스트 (직접 실행 시)
# ──────────────────────────────────────────────

if __name__ == "__main__":
    import textwrap

    logging.basicConfig(level=logging.DEBUG, format="%(levelname)s | %(name)s | %(message)s")

    # ── 최소 구현 예시 ──
    class _DummyStrategy(BaseStrategy):
        STRATEGY_TYPE    = StrategyType.MOMENTUM
        REQUIRED_COLUMNS = ["close", "returns"]
        MIN_HISTORY      = 5

        def generate_signal(self, features, ticker, **kwargs):
            self.validate_features(features)
            ret = features["returns"].iloc[-1]
            sig = float(np.clip(ret * 10, -1, 1))
            conf = abs(sig)
            return Signal(
                signal=sig,
                confidence=self._clip_confidence(conf),
                direction=self._signal_to_direction(sig),
                metadata={"last_return": ret},
            )

        def generate_portfolio_signals(self, features, universe=None, **kwargs):
            universe = universe or self.universe or ["TEST"]
            signals  = {}
            for tkr in universe:
                try:
                    signals[tkr] = self.generate_signal(features, tkr)
                except Exception as e:
                    self.logger.error("신호 생성 실패 [%s]: %s", tkr, e)
                    signals[tkr] = self._flat_signal(str(e))
            return PortfolioSignal(signals=signals, strategy_name=self.name)

    # 더미 데이터
    dates = pd.date_range("2024-01-01", periods=20, freq="B")
    df    = pd.DataFrame({
        "close":   np.cumprod(1 + np.random.randn(20) * 0.01) * 100,
        "returns": np.random.randn(20) * 0.01,
    }, index=dates)

    strat  = _DummyStrategy(name="dummy_test", signal_threshold=0.05)
    signal = strat.generate_signal(df, "AAPL")

    print("\n" + "=" * 50)
    print("BaseStrategy 동작 테스트")
    print("=" * 50)
    print(f"전략     : {strat}")
    print(f"신호     : {signal}")
    print(f"실행가능 : {signal.is_actionable}")
    print(f"딕셔너리 : {signal.to_dict()}")

    port = strat.generate_portfolio_signals(df, universe=["AAPL", "MSFT"])
    print("\n포트폴리오 신호:")
    print(port.to_dataframe())
