from __future__ import annotations
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))

import json
import logging
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Enums & DataClasses
# ─────────────────────────────────────────────

class MarketRegime(str, Enum):
    BULL      = "bull"
    BEAR      = "bear"
    SIDEWAYS  = "sideways"
    CRISIS    = "crisis"
    RECOVERY  = "recovery"


@dataclass
class RegimeState:
    regime: MarketRegime
    confidence: float                        # 0.0 ~ 1.0
    probabilities: dict[str, float]          # 각 체제 확률
    indicators: dict[str, float]             # 사용된 지표 스냅샷
    transition_probability: float            # 체제 전환 가능성
    detected_at: datetime = field(default_factory=datetime.utcnow)

    def to_dict(self) -> dict:
        return {
            "regime": self.regime.value,
            "confidence": round(self.confidence, 4),
            "probabilities": {k: round(v, 4) for k, v in self.probabilities.items()},
            "indicators": {k: round(float(v), 4) if v is not None else None
                           for k, v in self.indicators.items()},
            "transition_probability": round(self.transition_probability, 4),
            "detected_at": self.detected_at.isoformat(),
        }


# ─────────────────────────────────────────────
# NumpyEncoder (공통 모듈에서 재export)
# ─────────────────────────────────────────────
import sys as _sys, os as _os
_sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))

from utils.common import NumpyEncoder  # noqa: F401  (re-exported for backward compat)


# ─────────────────────────────────────────────
# Simple HMM (Gaussian Emission, Baum-Welch)
# ─────────────────────────────────────────────

class GaussianHMM:
    """
    5-state Gaussian HMM (Bull/Bear/Sideways/Crisis/Recovery).
    hmmlearn 없이 순수 NumPy 구현 — 운영 의존성 최소화.
    """

    N_STATES = 5
    MAX_ITER  = 100
    TOL       = 1e-4

    def __init__(self, n_features: int = 4):
        self.n_features = n_features
        rng = np.random.default_rng(42)

        # 전이 행렬 (대각선에 높은 확률 → 체제 지속성)
        self.A = np.full((self.N_STATES, self.N_STATES), 0.05)
        np.fill_diagonal(self.A, 0.80)
        self.A /= self.A.sum(axis=1, keepdims=True)

        # 초기 확률
        self.pi = np.ones(self.N_STATES) / self.N_STATES

        # Gaussian 파라미터 — 체제별 사전 지식 반영
        # feature order: [return, volatility, vix_norm, yield_curve]
        self.means = np.array([
            [ 0.08,  0.12,  0.30,  0.15],   # 0: Bull
            [-0.15,  0.25,  0.60, -0.05],   # 1: Bear
            [ 0.02,  0.10,  0.20,  0.05],   # 2: Sideways
            [-0.35,  0.45,  0.90, -0.20],   # 3: Crisis
            [ 0.12,  0.20,  0.50,  0.00],   # 4: Recovery
        ], dtype=float)

        self.covars = np.array([
            np.diag([0.04, 0.02, 0.05, 0.02]),
            np.diag([0.06, 0.04, 0.08, 0.03]),
            np.diag([0.02, 0.01, 0.03, 0.01]),
            np.diag([0.10, 0.08, 0.10, 0.05]),
            np.diag([0.05, 0.04, 0.07, 0.03]),
        ], dtype=float)

        self.fitted = False

    # ── Gaussian log-likelihood ──────────────────
    def _log_emission(self, X: np.ndarray) -> np.ndarray:
        """X: (T, D)  →  log_b: (T, N)"""
        T = X.shape[0]
        log_b = np.zeros((T, self.N_STATES))
        for k in range(self.N_STATES):
            diff = X - self.means[k]
            cov  = self.covars[k]
            inv  = np.linalg.inv(cov + np.eye(self.n_features) * 1e-6)
            det  = max(np.linalg.det(cov), 1e-12)
            maha = np.einsum("ti,ij,tj->t", diff, inv, diff)
            log_b[:, k] = -0.5 * (maha + np.log(det)
                                   + self.n_features * np.log(2 * np.pi))
        return log_b

    # ── Scaled Forward-Backward (수치 안정) ─────────
    def _forward_scaled(self, log_b: np.ndarray):
        """스케일 인수를 사용한 수치 안정적 Forward pass.
        Returns alpha_scaled (T, N), log_scale (T,)"""
        T = log_b.shape[0]
        # log_b 안전 클리핑
        log_b = np.clip(log_b, -500, 0)

        alpha = np.zeros((T, self.N_STATES))
        scales = np.zeros(T)

        # 초기
        a0 = self.pi * np.exp(log_b[0] - log_b[0].max())
        a0 = np.maximum(a0, 1e-300)
        scales[0] = a0.sum()
        alpha[0] = a0 / scales[0]

        for t in range(1, T):
            b_t = np.exp(log_b[t] - log_b[t].max())
            a_t = (alpha[t-1] @ self.A) * b_t
            a_t = np.maximum(a_t, 1e-300)
            scales[t] = a_t.sum()
            alpha[t] = a_t / max(scales[t], 1e-300)

        return alpha, scales

    def _backward_scaled(self, log_b: np.ndarray, scales: np.ndarray):
        T = log_b.shape[0]
        log_b = np.clip(log_b, -500, 0)
        beta = np.zeros((T, self.N_STATES))
        beta[-1] = 1.0

        for t in range(T - 2, -1, -1):
            b_next = np.exp(log_b[t+1] - log_b[t+1].max())
            b_t = self.A * b_next[None, :] * beta[t+1][None, :]
            beta[t] = b_t.sum(axis=1) / max(scales[t+1], 1e-300)
            beta[t] = np.maximum(beta[t], 1e-300)

        return beta

    # ── Viterbi ─────────────────────────────────
    def _viterbi(self, log_b: np.ndarray) -> np.ndarray:
        T = log_b.shape[0]
        log_b = np.clip(log_b, -500, 0)
        log_A = np.log(self.A + 1e-300)

        delta = np.zeros((T, self.N_STATES))
        psi   = np.zeros((T, self.N_STATES), dtype=int)

        delta[0] = np.log(self.pi + 1e-300) + log_b[0]
        for t in range(1, T):
            scores = delta[t-1][:, None] + log_A          # (N, N)
            psi[t]   = scores.argmax(axis=0)
            delta[t] = scores.max(axis=0) + log_b[t]

        path = np.zeros(T, dtype=int)
        path[-1] = np.argmax(delta[-1])
        for t in range(T - 2, -1, -1):
            path[t] = psi[t+1, path[t+1]]
        return path

    # ── Baum-Welch ──────────────────────────────
    def fit(self, X: np.ndarray) -> "GaussianHMM":
        T = X.shape[0]
        prev_ll = -np.inf

        for iteration in range(self.MAX_ITER):
            log_b = self._log_emission(X)
            alpha, scales = self._forward_scaled(log_b)
            beta          = self._backward_scaled(log_b, scales)

            # gamma: (T, N)
            gamma = alpha * beta
            row_sum = gamma.sum(axis=1, keepdims=True)
            row_sum = np.maximum(row_sum, 1e-300)
            gamma /= row_sum

            # xi: (T-1, N, N)
            log_b_clip = np.clip(log_b, -500, 0)
            b_mat = np.exp(log_b_clip)
            xi = np.zeros((T - 1, self.N_STATES, self.N_STATES))
            for t in range(T - 1):
                xi_t = (alpha[t][:, None]
                        * self.A
                        * b_mat[t+1][None, :]
                        * beta[t+1][None, :])
                xi_denom = max(xi_t.sum(), 1e-300)
                xi[t] = xi_t / xi_denom

            # log-likelihood via scales
            ll = np.sum(np.log(np.maximum(scales, 1e-300)))
            if abs(ll - prev_ll) < self.TOL:
                break
            prev_ll = ll

            # M-step: pi, A
            self.pi = np.maximum(gamma[0], 1e-300)
            self.pi /= self.pi.sum()

            A_num = xi.sum(axis=0)                  # (N, N)
            A_den = np.maximum(A_num.sum(axis=1, keepdims=True), 1e-300)
            self.A = np.maximum(A_num / A_den, 1e-300)
            self.A /= self.A.sum(axis=1, keepdims=True)

            # M-step: means & covars
            for k in range(self.N_STATES):
                w = np.maximum(gamma[:, k], 1e-300)
                w_sum = w.sum()
                self.means[k] = (w[:, None] * X).sum(0) / w_sum
                diff = X - self.means[k]
                cov = (w[:, None, None] * np.einsum("ti,tj->tij", diff, diff)).sum(0) / w_sum
                self.covars[k] = cov + np.eye(self.n_features) * 1e-4

        self.fitted = True
        logger.info("HMM fitted: %d iterations, log-likelihood=%.4f", iteration + 1, ll)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """마지막 타임스텝의 상태 사후 확률 (N_STATES,)"""
        log_b = self._log_emission(X)
        alpha, _ = self._forward_scaled(log_b)
        last = np.maximum(alpha[-1], 1e-300)
        return last / last.sum()

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._viterbi(self._log_emission(X))


# ─────────────────────────────────────────────
# Feature Builder
# ─────────────────────────────────────────────

def _safe_scalar(series: pd.Series, default: float = 0.0) -> float:
    if series is None or len(series) == 0:
        return default
    val = series.iloc[-1]
    return float(val) if pd.notna(val) else default


def build_regime_features(
    prices: pd.Series,
    vix: Optional[pd.Series] = None,
    yield_curve: Optional[pd.Series] = None,
    credit_spread: Optional[pd.Series] = None,
    lookback: int = 252,
) -> tuple[np.ndarray, dict[str, float]]:
    """
    4-feature matrix 생성:
      [annualized_return, realized_vol, vix_norm, yield_curve]

    Returns
    -------
    X      : (T, 4) float array
    latest : 최신 지표 스냅샷 dict
    """
    prices = prices.dropna().sort_index()
    ret    = prices.pct_change().dropna()

    # 롤링 창 수익률 (annualized)
    window = min(lookback, len(ret))
    roll_ret = ret.rolling(window).mean() * 252
    roll_vol = ret.rolling(window).std() * np.sqrt(252)

    # VIX 정규화 (20 = 평균, 80 = 극단)
    if vix is not None and len(vix) > 0:
        vix_aligned = vix.reindex(ret.index, method="ffill").fillna(20.0)
        vix_norm    = (vix_aligned - 10) / 70          # 0~1 범위 근사
    else:
        # 변동성으로 proxy
        vix_norm = (roll_vol / 0.40).clip(0, 1)

    # 수익률 곡선 (10Y - 2Y), 없으면 0
    if yield_curve is not None and len(yield_curve) > 0:
        yc = yield_curve.reindex(ret.index, method="ffill").fillna(0.0)
    else:
        yc = pd.Series(0.0, index=ret.index)

    # 크레딧 스프레드 (정규화), 없으면 0
    if credit_spread is not None and len(credit_spread) > 0:
        cs = credit_spread.reindex(ret.index, method="ffill").fillna(0.0)
        cs_norm = (cs / 10.0).clip(0, 1)
    else:
        cs_norm = pd.Series(0.0, index=ret.index)

    df = pd.DataFrame({
        "ret":     roll_ret,
        "vol":     roll_vol,
        "vix":     vix_norm,
        "yc":      yc,
        "cs":      cs_norm,
    }).dropna()

    if len(df) < 20:
        raise ValueError(f"데이터 부족: {len(df)} rows (최소 20 필요)")

    # 4 features: ret, vol, vix, (yc - cs) → 경기 건전성
    X = np.column_stack([
        df["ret"].values,
        df["vol"].values,
        df["vix"].values,
        (df["yc"] - df["cs"]).values,
    ])

    latest = {
        "annualized_return":  float(df["ret"].iloc[-1]),
        "realized_volatility": float(df["vol"].iloc[-1]),
        "vix_normalized":     float(df["vix"].iloc[-1]),
        "yield_curve":        float(df["yc"].iloc[-1]),
        "credit_spread_norm": float(df["cs"].iloc[-1]),
        "momentum_1m":        float(ret.iloc[-21:].sum()) if len(ret) >= 21 else 0.0,
        "momentum_3m":        float(ret.iloc[-63:].sum()) if len(ret) >= 63 else 0.0,
        "momentum_12m":       float(ret.iloc[-252:].sum()) if len(ret) >= 252 else 0.0,
    }
    return X, latest


# ─────────────────────────────────────────────
# Regime Detector
# ─────────────────────────────────────────────

_STATE_MAP: dict[int, MarketRegime] = {
    0: MarketRegime.BULL,
    1: MarketRegime.BEAR,
    2: MarketRegime.SIDEWAYS,
    3: MarketRegime.CRISIS,
    4: MarketRegime.RECOVERY,
}


class MarketRegimeDetector:
    """
    HMM 기반 시장 체제 감지기.

    Parameters
    ----------
    lookback        : 학습에 사용할 최대 일수 (default 756 = ~3년)
    retrain_days    : 마지막 학습 이후 재학습 주기 (default 21)
    min_confidence  : 이 값 미만이면 SIDEWAYS 로 fallback
    """

    def __init__(
        self,
        lookback: int = 756,
        retrain_days: int = 21,
        min_confidence: float = 0.40,
    ):
        self.lookback        = lookback
        self.retrain_days    = retrain_days
        self.min_confidence  = min_confidence
        self.hmm             = GaussianHMM(n_features=4)
        self._last_trained: Optional[datetime] = None
        self._history: list[RegimeState] = []

    # ── Rule-based override (극단 체제 보강) ──────
    @staticmethod
    def _rule_override(
        indicators: dict[str, float],
        proba: np.ndarray,
    ) -> Optional[MarketRegime]:
        vol  = indicators.get("realized_volatility", 0.0)
        ret  = indicators.get("annualized_return", 0.0)
        vix  = indicators.get("vix_normalized", 0.0)
        mom1 = indicators.get("momentum_1m", 0.0)

        # Crisis: 변동성 급등 + 급락
        if vol > 0.35 and vix > 0.70 and ret < -0.20:
            return MarketRegime.CRISIS

        # Strong Bull
        if ret > 0.20 and vol < 0.18 and mom1 > 0.03:
            return MarketRegime.BULL

        # Strong Bear
        if ret < -0.15 and mom1 < -0.03:
            return MarketRegime.BEAR

        return None

    # ── 전환 확률 계산 ────────────────────────────
    def _transition_prob(self, current_state: int) -> float:
        """현재 체제에서 이탈할 확률 (1 - 자기전이확률)"""
        return float(1.0 - self.hmm.A[current_state, current_state])

    # ── 체제 감지 (메인 API) ──────────────────────
    def detect(
        self,
        prices: pd.Series,
        vix: Optional[pd.Series] = None,
        yield_curve: Optional[pd.Series] = None,
        credit_spread: Optional[pd.Series] = None,
    ) -> RegimeState:
        """
        시장 체제 감지.

        Parameters
        ----------
        prices        : 주가 or 지수 시계열 (일별)
        vix           : VIX 시계열
        yield_curve   : 10Y-2Y 스프레드 시계열
        credit_spread : IG/HY 크레딧 스프레드 시계열

        Returns
        -------
        RegimeState
        """
        # Feature 추출
        X, indicators = build_regime_features(
            prices=prices.iloc[-self.lookback:],
            vix=vix,
            yield_curve=yield_curve,
            credit_spread=credit_spread,
        )

        # 재학습 필요 여부
        need_retrain = (
            not self.hmm.fitted
            or self._last_trained is None
            or (datetime.utcnow() - self._last_trained).days >= self.retrain_days
        )
        if need_retrain:
            logger.info("HMM 재학습 시작 (데이터: %d rows)", len(X))
            self.hmm.fit(X)
            self._last_trained = datetime.utcnow()

        # 상태 확률
        proba      = self.hmm.predict_proba(X)                # (5,)
        state_idx  = int(np.argmax(proba))
        confidence = float(proba[state_idx])

        # Rule-based override
        override = self._rule_override(indicators, proba)
        if override is not None:
            state_idx  = list(_STATE_MAP.keys())[
                list(_STATE_MAP.values()).index(override)
            ]
            # override시 신뢰도 boost
            confidence = max(confidence, 0.65)

        # 낮은 신뢰도 → SIDEWAYS fallback
        if confidence < self.min_confidence:
            regime     = MarketRegime.SIDEWAYS
            confidence = self.min_confidence
        else:
            regime = _STATE_MAP[state_idx]

        prob_dict = {r.value: float(p) for r, p in zip(_STATE_MAP.values(), proba)}
        trans_p   = self._transition_prob(state_idx)

        state = RegimeState(
            regime=regime,
            confidence=confidence,
            probabilities=prob_dict,
            indicators=indicators,
            transition_probability=trans_p,
        )
        self._history.append(state)
        logger.info(
            "체제 감지: %s (confidence=%.2f, transition_prob=%.2f)",
            regime.value, confidence, trans_p,
        )
        return state

    # ── 체제 히스토리 ────────────────────────────
    def history(self, n: int = 10) -> list[dict]:
        return [s.to_dict() for s in self._history[-n:]]

    # ── 현재 체제 요약 (Claude 프롬프트용) ─────────
    def summary(self, state: RegimeState) -> str:
        lines = [
            f"## 현재 시장 체제: {state.regime.value.upper()}",
            f"- 신뢰도: {state.confidence:.1%}",
            f"- 체제 전환 가능성: {state.transition_probability:.1%}",
            "",
            "### 체제별 확률",
        ]
        for r, p in sorted(state.probabilities.items(), key=lambda x: -x[1]):
            lines.append(f"  {r:12s}: {p:.1%}")
        lines += [
            "",
            "### 주요 지표",
            f"  연환산 수익률 : {state.indicators.get('annualized_return', 0):.1%}",
            f"  실현 변동성   : {state.indicators.get('realized_volatility', 0):.1%}",
            f"  VIX(정규화)   : {state.indicators.get('vix_normalized', 0):.2f}",
            f"  수익률곡선    : {state.indicators.get('yield_curve', 0):.3f}",
            f"  1M 모멘텀     : {state.indicators.get('momentum_1m', 0):.2%}",
            f"  3M 모멘텀     : {state.indicators.get('momentum_3m', 0):.2%}",
            f"  12M 모멘텀    : {state.indicators.get('momentum_12m', 0):.2%}",
        ]
        return "\n".join(lines)

    def to_json(self, state: RegimeState) -> str:
        return json.dumps(state.to_dict(), cls=NumpyEncoder, ensure_ascii=False, indent=2)


# ─────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────

def create_detector(
    lookback: int = 756,
    retrain_days: int = 21,
    min_confidence: float = 0.40,
) -> MarketRegimeDetector:
    return MarketRegimeDetector(
        lookback=lookback,
        retrain_days=retrain_days,
        min_confidence=min_confidence,
    )


# ─────────────────────────────────────────────
# CLI / Quick Test
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(description="Market Regime Detector")
    parser.add_argument("--ticker",  default="SPY",  help="Yahoo Finance ticker")
    parser.add_argument("--period",  default="5y",   help="데이터 기간 (e.g. 5y)")
    parser.add_argument("--json",    action="store_true", help="JSON 출력")
    args = parser.parse_args()

    try:
        import yfinance as yf
    except ImportError:
        print("yfinance 필요: pip install yfinance")
        sys.exit(1)

    print(f"[{args.ticker}] 데이터 다운로드 중...")
    data = yf.download(args.ticker, period=args.period, auto_adjust=True, progress=False)

    if data.empty:
        print("데이터 없음")
        sys.exit(1)

    prices = data["Close"].squeeze()

    # VIX 다운로드 시도
    try:
        vix_data = yf.download("^VIX", period=args.period, auto_adjust=True, progress=False)
        vix = vix_data["Close"].squeeze() if not vix_data.empty else None
    except Exception:
        vix = None

    detector = create_detector()
    state    = detector.detect(prices=prices, vix=vix)

    if args.json:
        print(detector.to_json(state))
    else:
        print(detector.summary(state))
