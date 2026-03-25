#!/usr/bin/env bash
# =============================================================
# create_phase5_files.sh
# Phase 5: Claude AI Orchestrator — 파일 자동 생성 스크립트
# 포함 파일:
#   core/market_regime.py
#   core/strategy_selector.py
#   core/portfolio_constructor.py
#   core/orchestrator.py
#   core/prompts.py
# =============================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

set -euo pipefail

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo " Phase 5: Claude AI Orchestrator 파일 생성 시작"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# core 디렉토리 생성
mkdir -p "core"

# ── core/market_regime.py ──────────────────────────────────
echo "  생성 중: core/market_regime.py"
cat > "core/market_regime.py" << 'PYEOF'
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
# NumpyEncoder
# ─────────────────────────────────────────────

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, pd.Timestamp):
            return obj.isoformat()
        if isinstance(obj, datetime):
            return obj.isoformat()
        return super().default(obj)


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
PYEOF

# ── core/strategy_selector.py ──────────────────────────────
echo "  생성 중: core/strategy_selector.py"
cat > "core/strategy_selector.py" << 'PYEOF'
from __future__ import annotations
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

try:
    import anthropic
    _ANTHROPIC_AVAILABLE = True
except ImportError:
    anthropic = None  # type: ignore
    _ANTHROPIC_AVAILABLE = False
import numpy as np
import pandas as pd

from core.market_regime import MarketRegime, RegimeState, NumpyEncoder

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────

MODEL             = "claude-sonnet-4-20250514"
MAX_TOKENS        = 2048
MAX_RETRIES       = 3
RETRY_DELAY       = 2.0          # seconds

AVAILABLE_STRATEGIES = [
    "momentum",
    "mean_reversion",
    "factor",
    "ml_ensemble",
    "ensemble",
]

# 체제별 사전 기대 가중치 (Claude 응답 실패 시 fallback)
REGIME_DEFAULT_WEIGHTS: dict[str, dict[str, float]] = {
    MarketRegime.BULL.value: {
        "momentum": 0.40, "factor": 0.25, "ml_ensemble": 0.20,
        "ensemble": 0.10, "mean_reversion": 0.05,
    },
    MarketRegime.BEAR.value: {
        "mean_reversion": 0.30, "factor": 0.25, "ml_ensemble": 0.20,
        "ensemble": 0.15, "momentum": 0.10,
    },
    MarketRegime.SIDEWAYS.value: {
        "mean_reversion": 0.35, "factor": 0.25, "ensemble": 0.20,
        "ml_ensemble": 0.15, "momentum": 0.05,
    },
    MarketRegime.CRISIS.value: {
        "mean_reversion": 0.10, "factor": 0.20, "ml_ensemble": 0.15,
        "ensemble": 0.15, "momentum": 0.00,
        # crisis: 현금/방어 비중을 risk manager 가 별도 처리
    },
    MarketRegime.RECOVERY.value: {
        "momentum": 0.30, "ml_ensemble": 0.25, "factor": 0.20,
        "ensemble": 0.15, "mean_reversion": 0.10,
    },
}


# ─────────────────────────────────────────────
# DataClasses
# ─────────────────────────────────────────────

@dataclass
class StrategyPerformance:
    """각 전략의 최근 성과 지표"""
    name: str
    sharpe_ratio:   float = 0.0
    total_return:   float = 0.0        # 최근 N일 누적 수익률
    max_drawdown:   float = 0.0
    win_rate:       float = 0.0
    avg_daily_pnl:  float = 0.0
    volatility:     float = 0.0
    calmar_ratio:   float = 0.0
    period_days:    int   = 30

    def to_dict(self) -> dict:
        return {
            "name":           self.name,
            "sharpe_ratio":   round(self.sharpe_ratio, 3),
            "total_return":   f"{self.total_return:.2%}",
            "max_drawdown":   f"{self.max_drawdown:.2%}",
            "win_rate":       f"{self.win_rate:.1%}",
            "avg_daily_pnl":  f"{self.avg_daily_pnl:.4%}",
            "volatility":     f"{self.volatility:.2%}",
            "calmar_ratio":   round(self.calmar_ratio, 3),
            "period_days":    self.period_days,
        }

    @classmethod
    def from_returns(
        cls,
        name: str,
        returns: pd.Series,
        period_days: int = 30,
    ) -> "StrategyPerformance":
        r = returns.dropna()
        if len(r) == 0:
            return cls(name=name, period_days=period_days)

        total      = float((1 + r).prod() - 1)
        vol        = float(r.std() * np.sqrt(252)) if len(r) > 1 else 0.0
        ann_ret    = float(r.mean() * 252)
        sharpe     = ann_ret / vol if vol > 1e-8 else 0.0
        cum        = (1 + r).cumprod()
        roll_max   = cum.cummax()
        dd         = ((cum - roll_max) / roll_max).min()
        mdd        = float(dd)
        calmar     = ann_ret / abs(mdd) if abs(mdd) > 1e-8 else 0.0
        win_rate   = float((r > 0).mean())
        avg_daily  = float(r.mean())

        return cls(
            name=name,
            sharpe_ratio=sharpe,
            total_return=total,
            max_drawdown=mdd,
            win_rate=win_rate,
            avg_daily_pnl=avg_daily,
            volatility=vol,
            calmar_ratio=calmar,
            period_days=period_days,
        )


@dataclass
class SelectionResult:
    """Claude 전략 선택 결과"""
    weights:           dict[str, float]       # 전략명 → 가중치
    rationale:         str                    # Claude 선택 근거
    risk_level:        str                    # low / medium / high / extreme
    max_gross_exposure: float                 # 최대 총 익스포저 배율
    rebalance_freq:    str                    # daily / weekly / monthly
    special_instructions: list[str]           # 추가 지시사항
    source:            str                    # "claude" or "fallback"
    selected_at:       datetime = field(default_factory=datetime.utcnow)
    raw_response:      str = ""

    def to_dict(self) -> dict:
        return {
            "weights":              {k: round(v, 4) for k, v in self.weights.items()},
            "rationale":            self.rationale,
            "risk_level":           self.risk_level,
            "max_gross_exposure":   round(self.max_gross_exposure, 2),
            "rebalance_freq":       self.rebalance_freq,
            "special_instructions": self.special_instructions,
            "source":               self.source,
            "selected_at":          self.selected_at.isoformat(),
        }


# ─────────────────────────────────────────────
# Prompt Builder
# ─────────────────────────────────────────────

def _build_selection_prompt(
    regime_state: RegimeState,
    performances: list[StrategyPerformance],
    portfolio_value: float,
    additional_context: str = "",
) -> str:
    perf_json = json.dumps(
        [p.to_dict() for p in performances],
        cls=NumpyEncoder, ensure_ascii=False, indent=2,
    )
    regime_dict = json.dumps(
        regime_state.to_dict(),
        cls=NumpyEncoder, ensure_ascii=False, indent=2,
    )

    return f"""당신은 세계 최고 수준의 퀀트 헤지펀드 포트폴리오 매니저(PM)입니다.
운용 철학: 리스크 조정 수익률 극대화, 꼬리 위험 통제, 체제 적응형 전략 배분.

## 현재 시장 체제
```json
{regime_dict}
```

## 전략별 최근 성과 (최근 {performances[0].period_days if performances else 30}일)
```json
{perf_json}
```

## 포트폴리오 현황
- 운용 자산(AUM): ${portfolio_value:,.0f}
{f"- 추가 컨텍스트: {additional_context}" if additional_context else ""}

## 선택 가능한 전략 목록
{json.dumps(AVAILABLE_STRATEGIES, ensure_ascii=False)}

## 당신의 임무
위 정보를 바탕으로 **현 시장 체제에 최적화된 전략 가중치**를 결정하십시오.

판단 기준:
1. 체제 적합성: 현 체제에서 역사적으로 어떤 전략이 우월한가?
2. 최근 모멘텀: 성과가 좋은 전략에 더 높은 가중치
3. 리스크 관리: 체제 전환 확률이 높으면 방어적 배분
4. 분산: 특정 전략에 60% 이상 쏠리는 것은 위험

## 반드시 아래 JSON 형식으로만 응답하십시오 (다른 텍스트 없이)
```json
{{
  "weights": {{
    "momentum": 0.00,
    "mean_reversion": 0.00,
    "factor": 0.00,
    "ml_ensemble": 0.00,
    "ensemble": 0.00
  }},
  "rationale": "한국어로 200자 이내 선택 근거",
  "risk_level": "low|medium|high|extreme 중 하나",
  "max_gross_exposure": 1.0,
  "rebalance_freq": "daily|weekly|monthly 중 하나",
  "special_instructions": ["추가 지시사항 리스트 (없으면 빈 배열)"]
}}
```

제약조건:
- weights 합계 = 1.0 (소수점 4자리)
- max_gross_exposure 범위: 0.5 ~ 2.0
- crisis 체제에서는 max_gross_exposure ≤ 0.8"""


# ─────────────────────────────────────────────
# Response Parser & Validator
# ─────────────────────────────────────────────

def _extract_json(text: str) -> str:
    """응답 텍스트에서 JSON 블록 추출"""
    # ```json ... ``` 블록 우선
    import re
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m:
        return m.group(1)
    # 첫 번째 { } 블록
    start = text.find("{")
    end   = text.rfind("}")
    if start != -1 and end != -1:
        return text[start:end+1]
    return text


def _parse_and_validate(raw: str) -> SelectionResult:
    """Claude 응답 파싱 및 유효성 검증"""
    cleaned = _extract_json(raw)
    data    = json.loads(cleaned)

    # weights 검증
    weights_raw = data.get("weights", {})
    if not weights_raw:
        raise ValueError("weights 필드 없음")

    # 알 수 없는 전략 제거
    weights = {k: float(v) for k, v in weights_raw.items()
               if k in AVAILABLE_STRATEGIES}

    # 음수 → 0
    weights = {k: max(v, 0.0) for k, v in weights.items()}

    # 합계 정규화
    total = sum(weights.values())
    if total < 1e-8:
        raise ValueError("weights 합계가 0에 가까움")
    weights = {k: v / total for k, v in weights.items()}

    # 없는 전략은 0으로 채우기
    for s in AVAILABLE_STRATEGIES:
        weights.setdefault(s, 0.0)

    # 기타 필드
    risk_level   = str(data.get("risk_level", "medium")).lower()
    if risk_level not in ("low", "medium", "high", "extreme"):
        risk_level = "medium"

    max_exp = float(data.get("max_gross_exposure", 1.0))
    max_exp = float(np.clip(max_exp, 0.5, 2.0))

    rebal = str(data.get("rebalance_freq", "daily")).lower()
    if rebal not in ("daily", "weekly", "monthly"):
        rebal = "daily"

    instructions = data.get("special_instructions", [])
    if not isinstance(instructions, list):
        instructions = [str(instructions)]

    return SelectionResult(
        weights=weights,
        rationale=str(data.get("rationale", "")),
        risk_level=risk_level,
        max_gross_exposure=max_exp,
        rebalance_freq=rebal,
        special_instructions=instructions,
        source="claude",
        raw_response=raw,
    )


def _fallback_result(regime: MarketRegime) -> SelectionResult:
    """Claude 실패 시 사전 기대 가중치로 fallback"""
    weights_raw = REGIME_DEFAULT_WEIGHTS.get(regime.value, REGIME_DEFAULT_WEIGHTS["sideways"])
    weights = dict(weights_raw)
    # 합계 정규화 (crisis 등 합이 1이 아닐 경우 대비)
    total = sum(weights.values())
    if total > 1e-8:
        weights = {k: v / total for k, v in weights.items()}
    # crisis 조정
    max_exp = 0.6 if regime == MarketRegime.CRISIS else 1.0
    return SelectionResult(
        weights=weights,
        rationale=f"[Fallback] Claude API 불가 — 체제({regime.value}) 기반 기본 가중치 적용",
        risk_level="extreme" if regime == MarketRegime.CRISIS else "medium",
        max_gross_exposure=max_exp,
        rebalance_freq="daily",
        special_instructions=["⚠️ fallback 가중치 사용 중 — Claude API 상태 확인 필요"],
        source="fallback",
    )


# ─────────────────────────────────────────────
# Strategy Selector
# ─────────────────────────────────────────────

class StrategySelector:
    """
    Claude API를 사용하여 현재 시장 체제와 전략 성과를 기반으로
    최적 전략 가중치를 결정하는 선택기.

    Parameters
    ----------
    api_key         : Anthropic API 키 (None이면 환경변수 ANTHROPIC_API_KEY 사용)
    model           : Claude 모델명
    performance_window : 성과 평가 기간 (영업일)
    weight_smoothing   : EMA 스무딩 계수 (0=스무딩 없음, 1=완전 이전 가중치 유지)
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = MODEL,
        performance_window: int = 30,
        weight_smoothing: float = 0.3,
    ):
        self.model              = model
        self.performance_window = performance_window
        self.weight_smoothing   = weight_smoothing
        if not _ANTHROPIC_AVAILABLE:
            self._client = None
        elif api_key:
            self._client = anthropic.Anthropic(api_key=api_key)
        else:
            self._client = anthropic.Anthropic()
        self._prev_weights: Optional[dict[str, float]] = None
        self._selection_history: list[SelectionResult] = []

    # ── 전략 성과 계산 ────────────────────────────
    def compute_performances(
        self,
        strategy_returns: dict[str, pd.Series],
    ) -> list[StrategyPerformance]:
        """
        Parameters
        ----------
        strategy_returns : 전략명 → 일별 수익률 시리즈

        Returns
        -------
        StrategyPerformance 리스트
        """
        perfs = []
        for name in AVAILABLE_STRATEGIES:
            ret = strategy_returns.get(name, pd.Series(dtype=float))
            # 최근 N일만 사용
            if len(ret) > self.performance_window:
                ret = ret.iloc[-self.performance_window:]
            perf = StrategyPerformance.from_returns(
                name=name, returns=ret, period_days=self.performance_window,
            )
            perfs.append(perf)
        return perfs

    # ── Claude API 호출 ───────────────────────────
    def _call_claude(self, prompt: str) -> str:
        if not _ANTHROPIC_AVAILABLE or self._client is None:
            raise RuntimeError("anthropic 패키지 미설치 또는 클라이언트 초기화 실패")
        system = (
            "당신은 퀀트 헤지펀드의 수석 포트폴리오 매니저입니다. "
            "시장 체제와 전략 성과를 분석하여 최적 전략 배분을 결정합니다. "
            "반드시 지정된 JSON 형식으로만 응답하십시오."
        )
        rate_err = getattr(anthropic, 'RateLimitError', Exception)
        api_err  = getattr(anthropic, 'APIError', Exception)
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = self._client.messages.create(
                    model=self.model,
                    max_tokens=MAX_TOKENS,
                    system=system,
                    messages=[{"role": "user", "content": prompt}],
                )
                return response.content[0].text
            except rate_err:
                wait = RETRY_DELAY * attempt
                logger.warning("Rate limit — %ds 후 재시도 (%d/%d)", wait, attempt, MAX_RETRIES)
                time.sleep(wait)
            except api_err as e:
                logger.error("Claude API 오류: %s (시도 %d/%d)", e, attempt, MAX_RETRIES)
                if attempt < MAX_RETRIES:
                    time.sleep(RETRY_DELAY)
        raise RuntimeError("Claude API 호출 실패")

    # ── 가중치 스무딩 ────────────────────────────
    def _smooth_weights(self, new_weights: dict[str, float]) -> dict[str, float]:
        if self._prev_weights is None or self.weight_smoothing <= 0.0:
            return new_weights
        α = self.weight_smoothing
        smoothed = {
            s: α * self._prev_weights.get(s, 0.0) + (1 - α) * new_weights.get(s, 0.0)
            for s in AVAILABLE_STRATEGIES
        }
        total = sum(smoothed.values())
        return {k: v / total for k, v in smoothed.items()}

    # ── 메인 선택 API ─────────────────────────────
    def select(
        self,
        regime_state: RegimeState,
        strategy_returns: dict[str, pd.Series],
        portfolio_value: float = 1_000_000.0,
        additional_context: str = "",
        force_fallback: bool = False,
    ) -> SelectionResult:
        """
        Claude 기반 전략 선택 실행.

        Parameters
        ----------
        regime_state       : MarketRegimeDetector.detect() 결과
        strategy_returns   : 전략명 → 일별 수익률 시리즈 dict
        portfolio_value    : 현재 포트폴리오 가치 (USD)
        additional_context : 추가 컨텍스트 (뉴스 요약, 이벤트 등)
        force_fallback     : True면 Claude 호출 없이 fallback

        Returns
        -------
        SelectionResult
        """
        performances = self.compute_performances(strategy_returns)

        if force_fallback:
            result = _fallback_result(regime_state.regime)
        else:
            prompt = _build_selection_prompt(
                regime_state=regime_state,
                performances=performances,
                portfolio_value=portfolio_value,
                additional_context=additional_context,
            )
            try:
                raw    = self._call_claude(prompt)
                result = _parse_and_validate(raw)
                logger.info(
                    "전략 선택 완료 (Claude): risk=%s, rebal=%s",
                    result.risk_level, result.rebalance_freq,
                )
            except Exception as e:
                logger.error("전략 선택 실패 → fallback: %s", e)
                result = _fallback_result(regime_state.regime)

        # Crisis 체제 강제 조정
        if regime_state.regime == MarketRegime.CRISIS:
            result.max_gross_exposure = min(result.max_gross_exposure, 0.8)
            if "momentum" in result.weights:
                excess = result.weights["momentum"] * 0.5
                result.weights["momentum"]     -= excess
                result.weights["mean_reversion"] = result.weights.get("mean_reversion", 0) + excess
            # 재정규화
            total = sum(result.weights.values())
            if total > 0:
                result.weights = {k: v / total for k, v in result.weights.items()}

        # EMA 스무딩
        result.weights = self._smooth_weights(result.weights)
        self._prev_weights = dict(result.weights)

        self._selection_history.append(result)
        return result

    # ── 성과 피드백 반영 ─────────────────────────
    def apply_performance_feedback(
        self,
        strategy_returns: dict[str, pd.Series],
        decay: float = 0.05,
    ) -> dict[str, float]:
        """
        최근 성과가 나쁜 전략의 가중치를 자동으로 감소.

        Parameters
        ----------
        strategy_returns : 전략별 최근 수익률
        decay            : 음수 샤프 전략에 적용할 감소율 (0~1)

        Returns
        -------
        조정된 가중치 dict
        """
        if self._prev_weights is None:
            return {}

        perfs = self.compute_performances(strategy_returns)
        perf_map = {p.name: p for p in perfs}

        adjusted = dict(self._prev_weights)
        for name, w in adjusted.items():
            p = perf_map.get(name)
            if p and p.sharpe_ratio < 0:
                penalty = decay * abs(p.sharpe_ratio)
                adjusted[name] = max(w * (1 - penalty), 0.0)

        total = sum(adjusted.values())
        if total > 1e-8:
            adjusted = {k: v / total for k, v in adjusted.items()}
        self._prev_weights = adjusted
        logger.info("성과 피드백 반영: %s", {k: f"{v:.2%}" for k, v in adjusted.items()})
        return adjusted

    # ── 선택 히스토리 ────────────────────────────
    def history(self, n: int = 5) -> list[dict]:
        return [r.to_dict() for r in self._selection_history[-n:]]

    def latest(self) -> Optional[SelectionResult]:
        return self._selection_history[-1] if self._selection_history else None

    def summary(self, result: SelectionResult) -> str:
        lines = [
            f"## 전략 선택 결과 [{result.source.upper()}]",
            f"- 리스크 레벨   : {result.risk_level}",
            f"- 최대 익스포저 : {result.max_gross_exposure:.1f}x",
            f"- 리밸런싱 주기 : {result.rebalance_freq}",
            "",
            "### 전략 가중치",
        ]
        for name, w in sorted(result.weights.items(), key=lambda x: -x[1]):
            bar = "█" * int(w * 40)
            lines.append(f"  {name:15s}: {w:5.1%}  {bar}")
        lines += [
            "",
            f"### 선택 근거",
            f"  {result.rationale}",
        ]
        if result.special_instructions:
            lines += ["", "### 특별 지시사항"]
            for inst in result.special_instructions:
                lines.append(f"  ⚠️  {inst}")
        return "\n".join(lines)

    def to_json(self, result: SelectionResult) -> str:
        return json.dumps(result.to_dict(), cls=NumpyEncoder, ensure_ascii=False, indent=2)


# ─────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────

def create_selector(
    api_key: Optional[str] = None,
    performance_window: int = 30,
    weight_smoothing: float = 0.3,
) -> StrategySelector:
    return StrategySelector(
        api_key=api_key,
        performance_window=performance_window,
        weight_smoothing=weight_smoothing,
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

    parser = argparse.ArgumentParser(description="Strategy Selector (Claude)")
    parser.add_argument("--regime",  default="bull",
                        choices=[r.value for r in MarketRegime],
                        help="테스트용 체제")
    parser.add_argument("--fallback", action="store_true",
                        help="Claude 호출 없이 fallback 테스트")
    parser.add_argument("--json",    action="store_true", help="JSON 출력")
    args = parser.parse_args()

    from core.market_regime import MarketRegime as MR

    # 더미 RegimeState 생성
    regime = MR(args.regime)
    state  = RegimeState(
        regime=regime,
        confidence=0.82,
        probabilities={r.value: (0.82 if r == regime else 0.045)
                       for r in MR},
        indicators={
            "annualized_return":   0.12 if regime == MR.BULL else -0.15,
            "realized_volatility": 0.14,
            "vix_normalized":      0.25,
            "yield_curve":         0.01,
            "momentum_1m":         0.02,
            "momentum_3m":         0.06,
            "momentum_12m":        0.15,
        },
        transition_probability=0.08,
    )

    # 더미 수익률
    np.random.seed(42)
    strategy_returns = {
        s: pd.Series(np.random.normal(0.0003, 0.01, 30))
        for s in AVAILABLE_STRATEGIES
    }
    # momentum 성과 더 좋게 (Bull 체제 테스트)
    strategy_returns["momentum"] = pd.Series(np.random.normal(0.0008, 0.008, 30))

    selector = create_selector()
    result   = selector.select(
        regime_state=state,
        strategy_returns=strategy_returns,
        portfolio_value=5_000_000,
        force_fallback=args.fallback,
    )

    if args.json:
        print(selector.to_json(result))
    else:
        print(selector.summary(result))
PYEOF

# ── core/portfolio_constructor.py ──────────────────────────
echo "  생성 중: core/portfolio_constructor.py"
cat > "core/portfolio_constructor.py" << 'PYEOF'
from __future__ import annotations
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

from core.market_regime import MarketRegime, RegimeState, NumpyEncoder
from core.strategy_selector import SelectionResult

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────

MIN_WEIGHT          = 0.005      # 종목 최소 비중 (0.5%)
MAX_WEIGHT          = 0.15       # 종목 최대 비중 (15%)
MAX_TURNOVER        = 0.30       # 1회 최대 턴오버 (30%)
TRANSACTION_COST    = 0.001      # 편도 거래비용 (10 bps)
MAX_SECTOR_WEIGHT   = 0.35       # 섹터 최대 비중
RISK_FREE_RATE      = 0.05       # 무위험 수익률 (연)
MIN_ASSETS          = 5          # 최소 편입 자산 수
REBALANCE_THRESHOLD = 0.02       # 재조정 임계값 (드리프트 2% 이상 시)


# ─────────────────────────────────────────────
# DataClasses
# ─────────────────────────────────────────────

@dataclass
class Signal:
    """전략에서 올라오는 종목별 신호"""
    ticker:   str
    value:    float          # -1.0 ~ +1.0 (음수=숏, 양수=롱)
    strategy: str
    confidence: float = 1.0  # 0~1

    def __post_init__(self) -> None:
        self.value = float(np.clip(self.value, -1.0, 1.0))
        self.confidence = float(np.clip(self.confidence, 0.0, 1.0))


@dataclass
class PortfolioWeight:
    """종목별 목표 비중"""
    ticker:          str
    target_weight:   float        # 목표 비중 (음수=숏)
    current_weight:  float = 0.0  # 현재 비중
    trade_weight:    float = 0.0  # 매매 비중 (target - current)
    risk_budget:     float = 0.0  # 할당된 리스크 예산
    strategy_source: str   = ""   # 어떤 전략에서 왔는지

    @property
    def abs_trade(self) -> float:
        return abs(self.trade_weight)

    def to_dict(self) -> dict:
        return {
            "ticker":         self.ticker,
            "target_weight":  round(self.target_weight, 6),
            "current_weight": round(self.current_weight, 6),
            "trade_weight":   round(self.trade_weight, 6),
            "risk_budget":    round(self.risk_budget, 6),
            "strategy_source": self.strategy_source,
        }


@dataclass
class PortfolioConstruction:
    """포트폴리오 구성 결과"""
    weights:           dict[str, PortfolioWeight]   # ticker → PortfolioWeight
    total_long:        float
    total_short:       float
    gross_exposure:    float
    net_exposure:      float
    expected_turnover: float
    estimated_cost:    float           # 거래비용 추정 (비중 기준)
    n_long:            int
    n_short:           int
    risk_budget_used:  dict[str, float]   # 전략별 리스크 예산 소비
    constructed_at:    datetime = field(default_factory=datetime.utcnow)
    notes:             list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "weights":           {t: w.to_dict() for t, w in self.weights.items()},
            "total_long":        round(self.total_long, 6),
            "total_short":       round(self.total_short, 6),
            "gross_exposure":    round(self.gross_exposure, 6),
            "net_exposure":      round(self.net_exposure, 6),
            "expected_turnover": round(self.expected_turnover, 6),
            "estimated_cost":    round(self.estimated_cost, 6),
            "n_long":            self.n_long,
            "n_short":           self.n_short,
            "risk_budget_used":  {k: round(v, 6) for k, v in self.risk_budget_used.items()},
            "constructed_at":    self.constructed_at.isoformat(),
            "notes":             self.notes,
        }

    def summary(self) -> str:
        lines = [
            "## 포트폴리오 구성 결과",
            f"  롱  포지션: {self.n_long:3d}개  ({self.total_long:.1%})",
            f"  숏  포지션: {self.n_short:3d}개  ({self.total_short:.1%})",
            f"  그로스 익스포저: {self.gross_exposure:.2f}x",
            f"  넷   익스포저: {self.net_exposure:+.2f}x",
            f"  예상 턴오버:  {self.expected_turnover:.1%}",
            f"  예상 거래비용: {self.estimated_cost:.3%}",
            "",
            "### 상위 10 포지션",
        ]
        top10 = sorted(
            self.weights.values(),
            key=lambda w: abs(w.target_weight),
            reverse=True,
        )[:10]
        for w in top10:
            direction = "▲" if w.target_weight > 0 else "▼"
            bar = "█" * int(abs(w.target_weight) * 200)
            lines.append(
                f"  {direction} {w.ticker:8s}: {w.target_weight:+.2%}  {bar}"
            )
        if self.notes:
            lines += ["", "### 주의사항"]
            for n in self.notes:
                lines.append(f"  ⚠ {n}")
        return "\n".join(lines)


# ─────────────────────────────────────────────
# Covariance Estimator
# ─────────────────────────────────────────────

def _ledoit_wolf_cov(returns: pd.DataFrame, shrinkage: float = 0.1) -> np.ndarray:
    """
    Ledoit-Wolf 방식 공분산 추정 (간소화).
    shrinkage : 0=sample cov, 1=diagonal target
    """
    R   = returns.fillna(0).values
    T, N = R.shape
    if T < 2:
        return np.eye(N) * 0.0001

    sample_cov = np.cov(R.T) if N > 1 else np.array([[float(np.var(R))]])
    if sample_cov.ndim == 0:
        sample_cov = np.array([[float(sample_cov)]])

    # Target: scaled identity
    mu_cov = np.trace(sample_cov) / N
    target = mu_cov * np.eye(N)

    cov = (1 - shrinkage) * sample_cov + shrinkage * target

    # 양정치 보장
    eigvals = np.linalg.eigvalsh(cov)
    if eigvals.min() < 1e-8:
        cov += (abs(eigvals.min()) + 1e-6) * np.eye(N)

    return cov


# ─────────────────────────────────────────────
# Signal Aggregator
# ─────────────────────────────────────────────

def _aggregate_signals(
    signals: list[Signal],
    strategy_weights: dict[str, float],
) -> dict[str, float]:
    """
    전략별 신호 → 종목별 가중 평균 신호 통합.

    반환: {ticker: aggregated_signal (-1~+1)}
    """
    # ticker → {strategy: [signal_value * confidence, ...]}
    agg: dict[str, list[float]] = {}

    for sig in signals:
        w_strat = strategy_weights.get(sig.strategy, 0.0)
        if w_strat <= 0:
            continue
        effective = sig.value * sig.confidence * w_strat
        agg.setdefault(sig.ticker, []).append(effective)

    return {ticker: float(np.sum(vals)) for ticker, vals in agg.items()}


# ─────────────────────────────────────────────
# Risk Budget Allocator
# ─────────────────────────────────────────────

def _risk_budget_weights(
    tickers: list[str],
    cov: np.ndarray,
    budget: np.ndarray,       # (N,) 정규화된 리스크 예산
    max_iter: int = 200,
    tol: float = 1e-8,
) -> np.ndarray:
    """
    Risk Budgeting (Equal/Custom Risk Contribution).
    Newton-Raphson 방식으로 w 계산.

    반환: (N,) 양수 비중 (합=1)
    """
    N = len(tickers)
    budget = np.maximum(budget, 1e-8)
    budget = budget / budget.sum()

    w = np.ones(N) / N
    for _ in range(max_iter):
        sigma_p = np.sqrt(w @ cov @ w + 1e-12)
        mrc     = cov @ w / sigma_p          # Marginal Risk Contribution
        rc      = w * mrc                    # Risk Contribution
        rc_sum  = rc.sum()
        if rc_sum < 1e-12:
            break
        rc_norm = rc / rc_sum

        grad = rc_norm - budget
        if np.max(np.abs(grad)) < tol:
            break

        # 업데이트: 예산보다 많은 자산은 줄이고 적은 자산은 늘림
        w = w * (budget / np.maximum(rc_norm, 1e-12)) ** 0.5
        w = np.maximum(w, 1e-12)
        w = w / w.sum()

    return w


# ─────────────────────────────────────────────
# Turnover Minimizer
# ─────────────────────────────────────────────

def _minimize_turnover(
    target: dict[str, float],
    current: dict[str, float],
    max_turnover: float = MAX_TURNOVER,
    threshold: float = REBALANCE_THRESHOLD,
) -> dict[str, float]:
    """
    거래비용과 턴오버를 최소화하면서 목표 비중에 근접.
    - 드리프트가 threshold 미만인 종목은 조정하지 않음
    - 총 조정 비중이 max_turnover 초과 시 우선순위에 따라 제한
    """
    all_tickers = set(target.keys()) | set(current.keys())
    adjusted    = dict(current)

    # 드리프트 계산
    drifts = {
        t: abs(target.get(t, 0.0) - current.get(t, 0.0))
        for t in all_tickers
    }

    # 임계값 이상 종목만 우선순위 조정
    candidates = sorted(
        [(t, d) for t, d in drifts.items() if d >= threshold],
        key=lambda x: -x[1],    # 드리프트 큰 순
    )

    total_trade = 0.0
    for ticker, drift in candidates:
        remaining = max_turnover - total_trade
        if remaining <= 0:
            break

        tgt = target.get(ticker, 0.0)
        cur = adjusted.get(ticker, 0.0)
        delta = tgt - cur

        # 턴오버 제한 적용
        if abs(delta) > remaining:
            delta = np.sign(delta) * remaining

        adjusted[ticker] = cur + delta
        total_trade += abs(delta)

    # 제외 종목(목표=0 이고 현재도 0) 제거
    adjusted = {t: w for t, w in adjusted.items() if abs(w) > 1e-8}
    return adjusted


# ─────────────────────────────────────────────
# Portfolio Constructor
# ─────────────────────────────────────────────

class PortfolioConstructor:
    """
    전략 신호 통합 → 종목별 목표 비중 계산 → 리스크 예산 배분.

    Parameters
    ----------
    max_weight        : 종목 최대 비중
    min_weight        : 종목 최소 비중 (이하 제거)
    max_gross_exposure: 최대 그로스 익스포저 배율
    max_turnover      : 1회 최대 턴오버
    transaction_cost  : 편도 거래비용
    max_sector_weight : 섹터 최대 비중
    lookback_vol      : 변동성 추정 기간 (일)
    """

    def __init__(
        self,
        max_weight:         float = MAX_WEIGHT,
        min_weight:         float = MIN_WEIGHT,
        max_gross_exposure: float = 1.0,
        max_turnover:       float = MAX_TURNOVER,
        transaction_cost:   float = TRANSACTION_COST,
        max_sector_weight:  float = MAX_SECTOR_WEIGHT,
        lookback_vol:       int   = 60,
    ):
        self.max_weight         = max_weight
        self.min_weight         = min_weight
        self.max_gross_exposure = max_gross_exposure
        self.max_turnover       = max_turnover
        self.transaction_cost   = transaction_cost
        self.max_sector_weight  = max_sector_weight
        self.lookback_vol       = lookback_vol

        self._prev_weights: dict[str, float] = {}
        self._construction_history: list[PortfolioConstruction] = []

    # ── 비중 스케일링 (그로스 한도 적용) ───────────
    def _scale_to_gross(self, weights: dict[str, float]) -> dict[str, float]:
        gross = sum(abs(v) for v in weights.values())
        if gross < 1e-8:
            return weights
        limit = self.max_gross_exposure
        if gross > limit:
            factor = limit / gross
            weights = {k: v * factor for k, v in weights.items()}
        return weights

    # ── 종목 비중 클리핑 ───────────────────────────
    def _clip_weights(self, weights: dict[str, float]) -> dict[str, float]:
        clipped = {}
        for ticker, w in weights.items():
            if abs(w) < self.min_weight:
                continue
            clipped[ticker] = float(np.clip(w, -self.max_weight, self.max_weight))
        return clipped

    # ── 섹터 제약 ──────────────────────────────────
    def _apply_sector_constraint(
        self,
        weights: dict[str, float],
        sector_map: dict[str, str],
    ) -> dict[str, float]:
        if not sector_map:
            return weights

        sector_totals: dict[str, float] = {}
        for ticker, w in weights.items():
            sector = sector_map.get(ticker, "Unknown")
            sector_totals[sector] = sector_totals.get(sector, 0.0) + abs(w)

        adjusted = dict(weights)
        for sector, total in sector_totals.items():
            if total > self.max_sector_weight:
                scale = self.max_sector_weight / total
                for ticker, w in adjusted.items():
                    if sector_map.get(ticker) == sector:
                        adjusted[ticker] = w * scale

        return adjusted

    # ── 리스크 예산 기반 비중 계산 ─────────────────
    def _risk_budget_allocation(
        self,
        signal_weights: dict[str, float],
        returns: pd.DataFrame,
        strategy_weights: dict[str, float],
    ) -> dict[str, float]:
        """
        신호 기반 방향 유지 + Risk Budgeting으로 크기 결정.
        """
        tickers = [t for t in signal_weights if abs(signal_weights[t]) > 1e-6]
        if not tickers:
            return {}

        N = len(tickers)
        # 리스크 예산: 신호 강도에 비례
        sig_vals  = np.array([abs(signal_weights[t]) for t in tickers])
        budget    = sig_vals / sig_vals.sum() if sig_vals.sum() > 1e-8 else np.ones(N) / N

        # 공분산 추정
        if returns is not None and len(returns) >= 10:
            ret_sub = returns.reindex(columns=tickers).fillna(0).iloc[-self.lookback_vol:]
            cov     = _ledoit_wolf_cov(ret_sub) * 252
        else:
            cov = np.eye(N) * 0.04    # 기본 20% 변동성

        rb_w = _risk_budget_weights(tickers, cov, budget)

        # 방향 복원 (신호 부호 적용)
        result: dict[str, float] = {}
        for i, ticker in enumerate(tickers):
            direction = np.sign(signal_weights[ticker])
            result[ticker] = float(direction * rb_w[i])

        return result

    # ── 메인 구성 API ─────────────────────────────
    def construct(
        self,
        signals:           list[Signal],
        selection_result:  SelectionResult,
        returns:           Optional[pd.DataFrame] = None,
        current_weights:   Optional[dict[str, float]] = None,
        sector_map:        Optional[dict[str, str]] = None,
        regime:            Optional[MarketRegime] = None,
    ) -> PortfolioConstruction:
        """
        포트폴리오 구성 메인 함수.

        Parameters
        ----------
        signals           : 전략들이 반환한 Signal 리스트
        selection_result  : Claude 전략 선택 결과 (가중치 포함)
        returns           : 종목별 일별 수익률 DataFrame (공분산 추정용)
        current_weights   : 현재 보유 비중 dict (턴오버 제어용)
        sector_map        : {ticker: sector} 섹터 분류 (제약 조건용)
        regime            : 현재 시장 체제 (체제별 조정용)

        Returns
        -------
        PortfolioConstruction
        """
        notes: list[str] = []
        current = current_weights or self._prev_weights or {}

        # ── STEP 1: 신호 통합 ──────────────────────
        agg_signals = _aggregate_signals(signals, selection_result.weights)

        if not agg_signals:
            logger.warning("집계된 신호 없음 → 빈 포트폴리오 반환")
            return self._empty_construction()

        # ── STEP 2: 체제별 신호 강도 조정 ────────────
        max_gross = min(
            self.max_gross_exposure,
            selection_result.max_gross_exposure,
        )
        if regime == MarketRegime.CRISIS:
            # Crisis: 신호 강도 절반으로
            agg_signals = {t: v * 0.5 for t, v in agg_signals.items()}
            notes.append("Crisis 체제 — 신호 강도 50% 감소")
        elif regime == MarketRegime.BEAR:
            # Bear: 롱 신호 감소, 숏 신호 유지
            agg_signals = {
                t: v * 0.7 if v > 0 else v
                for t, v in agg_signals.items()
            }
            notes.append("Bear 체제 — 롱 신호 30% 감소")

        # ── STEP 3: 리스크 예산 배분 ─────────────────
        raw_weights = self._risk_budget_allocation(
            signal_weights=agg_signals,
            returns=returns if returns is not None else pd.DataFrame(),
            strategy_weights=selection_result.weights,
        )

        if not raw_weights:
            return self._empty_construction()

        # ── STEP 4: 제약 조건 적용 ────────────────────
        # 4a. 그로스 익스포저 스케일링
        raw_weights = {
            t: w * max_gross for t, w in raw_weights.items()
        }
        raw_weights = self._scale_to_gross(raw_weights)

        # 4b. 섹터 제약
        if sector_map:
            raw_weights = self._apply_sector_constraint(raw_weights, sector_map)

        # 4c. 종목 비중 클리핑
        raw_weights = self._clip_weights(raw_weights)

        if len(raw_weights) < MIN_ASSETS:
            notes.append(f"편입 종목 수 부족 ({len(raw_weights)} < {MIN_ASSETS})")

        # ── STEP 5: 턴오버 최소화 ─────────────────────
        adjusted = _minimize_turnover(
            target=raw_weights,
            current=current,
            max_turnover=self.max_turnover,
            threshold=REBALANCE_THRESHOLD,
        )

        # ── STEP 6: 매매 비중 & 비용 계산 ────────────
        pw_dict: dict[str, PortfolioWeight] = {}
        for ticker, tgt in adjusted.items():
            cur_w    = current.get(ticker, 0.0)
            trade_w  = tgt - cur_w

            # 리스크 예산 = 목표비중² / gross² (근사)
            gross_sq = sum(v ** 2 for v in adjusted.values()) or 1.0
            rb       = tgt ** 2 / gross_sq

            # 어떤 전략이 가장 많이 기여했는지
            contributing = max(
                selection_result.weights.items(),
                key=lambda x: x[1],
            )[0]

            pw_dict[ticker] = PortfolioWeight(
                ticker=ticker,
                target_weight=tgt,
                current_weight=cur_w,
                trade_weight=trade_w,
                risk_budget=rb,
                strategy_source=contributing,
            )

        # ── STEP 7: 포트폴리오 통계 ───────────────────
        long_w  = {t: w for t, w in adjusted.items() if w > 0}
        short_w = {t: w for t, w in adjusted.items() if w < 0}

        total_long  = sum(long_w.values())
        total_short = sum(abs(v) for v in short_w.values())
        gross_exp   = total_long + total_short
        net_exp     = total_long - total_short

        turnover = sum(
            abs(adjusted.get(t, 0.0) - current.get(t, 0.0))
            for t in set(adjusted) | set(current)
        )
        est_cost = turnover * self.transaction_cost

        # 전략별 리스크 예산 소비
        rb_used: dict[str, float] = {s: 0.0 for s in selection_result.weights}
        for pw in pw_dict.values():
            rb_used[pw.strategy_source] = (
                rb_used.get(pw.strategy_source, 0.0) + pw.risk_budget
            )

        construction = PortfolioConstruction(
            weights=pw_dict,
            total_long=total_long,
            total_short=total_short,
            gross_exposure=gross_exp,
            net_exposure=net_exp,
            expected_turnover=turnover,
            estimated_cost=est_cost,
            n_long=len(long_w),
            n_short=len(short_w),
            risk_budget_used=rb_used,
            notes=notes,
        )

        self._prev_weights = adjusted
        self._construction_history.append(construction)

        logger.info(
            "포트폴리오 구성 완료: 롱=%d 숏=%d gross=%.2fx turnover=%.1f%%",
            len(long_w), len(short_w), gross_exp, turnover * 100,
        )
        return construction

    # ── 빈 포트폴리오 ────────────────────────────
    def _empty_construction(self) -> PortfolioConstruction:
        return PortfolioConstruction(
            weights={}, total_long=0, total_short=0,
            gross_exposure=0, net_exposure=0,
            expected_turnover=0, estimated_cost=0,
            n_long=0, n_short=0,
            risk_budget_used={},
            notes=["신호 없음 — 빈 포트폴리오"],
        )

    # ── 재조정 필요 여부 판단 ─────────────────────
    def needs_rebalance(
        self,
        current_weights: dict[str, float],
        target_weights: dict[str, float],
    ) -> bool:
        all_tickers = set(current_weights) | set(target_weights)
        max_drift = max(
            abs(target_weights.get(t, 0.0) - current_weights.get(t, 0.0))
            for t in all_tickers
        ) if all_tickers else 0.0
        return max_drift >= REBALANCE_THRESHOLD

    # ── 비용 예측 ────────────────────────────────
    def estimate_cost(
        self,
        current_weights: dict[str, float],
        target_weights:  dict[str, float],
    ) -> float:
        all_tickers = set(current_weights) | set(target_weights)
        turnover = sum(
            abs(target_weights.get(t, 0.0) - current_weights.get(t, 0.0))
            for t in all_tickers
        )
        return turnover * self.transaction_cost

    # ── 히스토리 ─────────────────────────────────
    def history(self, n: int = 5) -> list[dict]:
        return [c.to_dict() for c in self._construction_history[-n:]]

    def latest(self) -> Optional[PortfolioConstruction]:
        return self._construction_history[-1] if self._construction_history else None

    def to_json(self, construction: PortfolioConstruction) -> str:
        return json.dumps(
            construction.to_dict(), cls=NumpyEncoder,
            ensure_ascii=False, indent=2,
        )


# ─────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────

def create_constructor(
    max_weight:         float = MAX_WEIGHT,
    min_weight:         float = MIN_WEIGHT,
    max_gross_exposure: float = 1.0,
    max_turnover:       float = MAX_TURNOVER,
    transaction_cost:   float = TRANSACTION_COST,
) -> PortfolioConstructor:
    return PortfolioConstructor(
        max_weight=max_weight,
        min_weight=min_weight,
        max_gross_exposure=max_gross_exposure,
        max_turnover=max_turnover,
        transaction_cost=transaction_cost,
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

    parser = argparse.ArgumentParser(description="Portfolio Constructor")
    parser.add_argument("--regime", default="bull",
                        choices=[r.value for r in MarketRegime])
    parser.add_argument("--n-assets", type=int, default=20)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    from core.strategy_selector import SelectionResult, AVAILABLE_STRATEGIES

    np.random.seed(42)
    tickers = [f"STOCK{i:02d}" for i in range(args.n_assets)]

    # 더미 신호
    signals = []
    for strat in AVAILABLE_STRATEGIES:
        for ticker in tickers:
            signals.append(Signal(
                ticker=ticker,
                value=float(np.random.uniform(-0.8, 0.8)),
                strategy=strat,
                confidence=float(np.random.uniform(0.5, 1.0)),
            ))

    # 더미 선택 결과
    sel = SelectionResult(
        weights={"momentum": 0.4, "factor": 0.25, "ml_ensemble": 0.2,
                 "ensemble": 0.1, "mean_reversion": 0.05},
        rationale="테스트용",
        risk_level="medium",
        max_gross_exposure=1.0,
        rebalance_freq="daily",
        special_instructions=[],
        source="fallback",
    )

    # 더미 수익률
    dates   = pd.date_range("2023-01-01", periods=120, freq="B")
    returns = pd.DataFrame(
        np.random.normal(0.0003, 0.015, (120, args.n_assets)),
        index=dates, columns=tickers,
    )

    regime = MarketRegime(args.regime)
    constructor = create_constructor(max_gross_exposure=sel.max_gross_exposure)
    construction = constructor.construct(
        signals=signals,
        selection_result=sel,
        returns=returns,
        regime=regime,
    )

    if args.json:
        print(constructor.to_json(construction))
    else:
        print(construction.summary())
PYEOF

# ── core/orchestrator.py ───────────────────────────────────
echo "  생성 중: core/orchestrator.py"
cat > "core/orchestrator.py" << 'PYEOF'
from __future__ import annotations
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))

import argparse
import json
import logging
import os
import signal
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Callable, Optional

import numpy as np
import pandas as pd

from core.market_regime import (
    MarketRegime, MarketRegimeDetector, RegimeState,
    NumpyEncoder, create_detector,
)
from core.strategy_selector import (
    SelectionResult, StrategySelector, StrategyPerformance,
    AVAILABLE_STRATEGIES, create_selector,
)
from core.portfolio_constructor import (
    Signal, PortfolioConstruction, PortfolioConstructor,
    create_constructor,
)
from core.prompts import (
    market_analysis_prompt, risk_assessment_prompt,
    performance_review_prompt, anomaly_detection_prompt,
    extract_and_validate_json,
)

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────

VERSION               = "1.0.0"
DEFAULT_PORTFOLIO_VAL = 10_000_000.0     # $10M
MARKET_OPEN_HOUR      = 9                # 09:30 ET (단순화: 9시)
MARKET_CLOSE_HOUR     = 16               # 16:00 ET
PRE_MARKET_HOUR       = 8               # 장 시작 전 분석
POST_MARKET_HOUR      = 17              # 장 마감 후 리뷰
INTRADAY_INTERVAL     = 30              # 장 중 모니터링 간격 (분)
MAX_CLAUDE_CALLS_DAY  = 50              # 일일 Claude API 호출 한도
FEEDBACK_DECAY        = 0.05            # 성과 피드백 감쇠율
ANOMALY_VOL_THRESHOLD = 3.0             # 이상 변동성 기준 (Z-score)


# ─────────────────────────────────────────────
# Enums & DataClasses
# ─────────────────────────────────────────────

class OrchestratorState(str, Enum):
    IDLE       = "idle"
    PRE_MARKET = "pre_market"
    INTRADAY   = "intraday"
    POST_MARKET = "post_market"
    EMERGENCY  = "emergency"
    STOPPED    = "stopped"


@dataclass
class OrchestratorConfig:
    portfolio_value:      float = DEFAULT_PORTFOLIO_VAL
    max_gross_exposure:   float = 1.0
    max_turnover:         float = 0.30
    transaction_cost:     float = 0.001
    max_weight:           float = 0.15
    min_weight:           float = 0.005
    lookback_vol:         int   = 60
    performance_window:   int   = 30
    weight_smoothing:     float = 0.3
    retrain_days:         int   = 21
    min_confidence:       float = 0.40
    intraday_interval:    int   = INTRADAY_INTERVAL
    max_claude_calls_day: int   = MAX_CLAUDE_CALLS_DAY
    feedback_decay:       float = FEEDBACK_DECAY
    use_claude:           bool  = True     # False → 항상 fallback
    log_level:            str   = "INFO"


@dataclass
class PipelineResult:
    """단일 파이프라인 실행 결과"""
    run_id:          str
    timestamp:       datetime
    regime_state:    Optional[RegimeState]
    selection:       Optional[SelectionResult]
    construction:    Optional[PortfolioConstruction]
    market_analysis: Optional[dict]
    risk_assessment: Optional[dict]
    elapsed_sec:     float
    errors:          list[str] = field(default_factory=list)
    claude_calls:    int = 0

    def to_dict(self) -> dict:
        return {
            "run_id":       self.run_id,
            "timestamp":    self.timestamp.isoformat(),
            "regime":       self.regime_state.regime.value if self.regime_state else None,
            "confidence":   self.regime_state.confidence if self.regime_state else None,
            "risk_level":   self.selection.risk_level if self.selection else None,
            "weights":      self.selection.weights if self.selection else None,
            "gross_exp":    self.construction.gross_exposure if self.construction else None,
            "n_positions":  len(self.construction.weights) if self.construction else 0,
            "outlook":      self.market_analysis.get("outlook") if self.market_analysis else None,
            "risk_flag":    self.risk_assessment.get("overall_risk_level") if self.risk_assessment else None,
            "elapsed_sec":  round(self.elapsed_sec, 2),
            "errors":       self.errors,
            "claude_calls": self.claude_calls,
        }


# ─────────────────────────────────────────────
# Claude API wrapper (Orchestrator 전용)
# ─────────────────────────────────────────────

class _ClaudeClient:
    """Orchestrator 전용 Claude 호출 + 호출 카운터"""

    MODEL      = "claude-sonnet-4-20250514"
    MAX_TOKENS = 2048
    RETRIES    = 3

    def __init__(self, api_key: Optional[str] = None):
        try:
            import anthropic
            self._client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
            self._available = True
        except ImportError:
            self._client = None
            self._available = False
            logger.warning("anthropic 패키지 없음 — Claude 호출 비활성화")

        self.calls_today: int = 0
        self._reset_date: datetime = datetime.utcnow().date()

    def _reset_if_new_day(self) -> None:
        today = datetime.utcnow().date()
        if today != self._reset_date:
            self.calls_today = 0
            self._reset_date = today

    def call(
        self,
        prompt: str,
        system: str = "당신은 퀀트 헤지펀드의 수석 포트폴리오 매니저입니다. 반드시 JSON으로만 응답하십시오.",
        max_daily: int = MAX_CLAUDE_CALLS_DAY,
    ) -> Optional[str]:
        self._reset_if_new_day()
        if self.calls_today >= max_daily:
            logger.warning("일일 Claude 호출 한도 도달 (%d)", max_daily)
            return None
        if not self._available or self._client is None:
            return None

        try:
            import anthropic
            for attempt in range(1, self.RETRIES + 1):
                try:
                    resp = self._client.messages.create(
                        model=self.MODEL,
                        max_tokens=self.MAX_TOKENS,
                        system=system,
                        messages=[{"role": "user", "content": prompt}],
                    )
                    self.calls_today += 1
                    return resp.content[0].text
                except anthropic.RateLimitError:
                    time.sleep(2.0 * attempt)
                except anthropic.APIError as e:
                    logger.error("Claude API 오류: %s (%d/%d)", e, attempt, self.RETRIES)
                    if attempt < self.RETRIES:
                        time.sleep(2.0)
        except Exception as e:
            logger.error("Claude 호출 예외: %s", e)
        return None


# ─────────────────────────────────────────────
# Scheduler
# ─────────────────────────────────────────────

class _Scheduler:
    """간단한 주기 스케줄러 (threading 기반)"""

    def __init__(self) -> None:
        self._jobs: list[dict] = []
        self._threads: list[threading.Thread] = []
        self._stop_event = threading.Event()

    def every(self, interval_sec: int, fn: Callable, name: str = "") -> None:
        self._jobs.append({"interval": interval_sec, "fn": fn, "name": name or fn.__name__})

    def start(self) -> None:
        self._stop_event.clear()
        for job in self._jobs:
            t = threading.Thread(
                target=self._run_loop,
                args=(job,),
                daemon=True,
                name=f"sched-{job['name']}",
            )
            t.start()
            self._threads.append(t)

    def _run_loop(self, job: dict) -> None:
        while not self._stop_event.is_set():
            try:
                job["fn"]()
            except Exception as e:
                logger.error("스케줄 작업 오류 [%s]: %s", job["name"], e)
            self._stop_event.wait(job["interval"])

    def stop(self) -> None:
        self._stop_event.set()


# ─────────────────────────────────────────────
# Anomaly Detector (내부 모듈)
# ─────────────────────────────────────────────

class _AnomalyDetector:
    """간단한 통계적 이상 감지"""

    def __init__(self, window: int = 20) -> None:
        self.window = window
        self._return_buffer: list[float] = []

    def update(self, daily_return: float) -> Optional[dict]:
        self._return_buffer.append(daily_return)
        if len(self._return_buffer) > self.window * 3:
            self._return_buffer.pop(0)
        if len(self._return_buffer) < self.window:
            return None

        arr  = np.array(self._return_buffer)
        mu   = arr[-self.window:].mean()
        std  = max(arr[-self.window:].std(), 0.005)   # 최소 0.5% std 보장
        z    = (daily_return - mu) / std

        if abs(z) >= ANOMALY_VOL_THRESHOLD:
            return {
                "type":         "fat_tail_return",
                "z_score":      round(float(z), 3),
                "daily_return": round(daily_return, 6),
                "threshold":    ANOMALY_VOL_THRESHOLD,
            }
        return None

    def check_correlation_breakdown(
        self, returns: pd.DataFrame, threshold: float = 0.9
    ) -> Optional[dict]:
        if len(returns) < 10:
            return None
        corr = returns.corr().values.copy()
        np.fill_diagonal(corr, 0)
        max_corr = float(np.abs(corr).max())
        if max_corr >= threshold:
            return {"type": "correlation_breakdown", "max_correlation": round(max_corr, 3)}
        return None


# ─────────────────────────────────────────────
# Main Orchestrator
# ─────────────────────────────────────────────

class QuantOrchestrator:
    """
    퀀트 AI 에이전트 메인 오케스트레이터.

    전체 파이프라인을 지휘하고 Claude API로 주기적 분석을 수행합니다.

    Parameters
    ----------
    config      : OrchestratorConfig
    api_key     : Anthropic API 키 (없으면 환경변수 ANTHROPIC_API_KEY)
    data_fn     : () → (prices: pd.Series, vix: pd.Series | None)  데이터 공급 콜백
    signal_fn   : (regime: MarketRegime) → list[Signal]             신호 공급 콜백
    returns_fn  : () → pd.DataFrame                                  수익률 공급 콜백
    """

    def __init__(
        self,
        config:     OrchestratorConfig = OrchestratorConfig(),
        api_key:    Optional[str]      = None,
        data_fn:    Optional[Callable] = None,
        signal_fn:  Optional[Callable] = None,
        returns_fn: Optional[Callable] = None,
    ) -> None:
        self.config    = config
        self.state     = OrchestratorState.IDLE
        self._run_id   = 0

        # 서브모듈 초기화
        self.regime_detector = create_detector(
            retrain_days=config.retrain_days,
            min_confidence=config.min_confidence,
        )
        self.strategy_selector = create_selector(
            api_key=api_key,
            performance_window=config.performance_window,
            weight_smoothing=config.weight_smoothing,
        )
        self.portfolio_constructor = create_constructor(
            max_weight=config.max_weight,
            min_weight=config.min_weight,
            max_gross_exposure=config.max_gross_exposure,
            max_turnover=config.max_turnover,
            transaction_cost=config.transaction_cost,
        )
        self._claude = _ClaudeClient(api_key=api_key)
        self._anomaly = _AnomalyDetector()
        self._scheduler = _Scheduler()

        # 데이터 공급 콜백
        self._data_fn    = data_fn
        self._signal_fn  = signal_fn
        self._returns_fn = returns_fn

        # 상태 캐시
        self._latest_regime:    Optional[RegimeState]         = None
        self._latest_selection: Optional[SelectionResult]     = None
        self._latest_construction: Optional[PortfolioConstruction] = None
        self._strategy_returns: dict[str, pd.Series]          = {}
        self._pipeline_history: list[PipelineResult]          = []
        self._daily_pnl:        list[float]                   = []

        logger.info("QuantOrchestrator v%s 초기화 완료", VERSION)

    # ─────────────────────────────────────────
    # 데이터 수집 헬퍼
    # ─────────────────────────────────────────

    def _get_market_data(self) -> tuple[Optional[pd.Series], Optional[pd.Series]]:
        if self._data_fn:
            try:
                return self._data_fn()
            except Exception as e:
                logger.error("data_fn 오류: %s", e)
        return None, None

    def _get_signals(self, regime: MarketRegime) -> list[Signal]:
        if self._signal_fn:
            try:
                return self._signal_fn(regime)
            except Exception as e:
                logger.error("signal_fn 오류: %s", e)
        return []

    def _get_returns(self) -> pd.DataFrame:
        if self._returns_fn:
            try:
                return self._returns_fn()
            except Exception as e:
                logger.error("returns_fn 오류: %s", e)
        return pd.DataFrame()

    # ─────────────────────────────────────────
    # STEP 1: 체제 감지
    # ─────────────────────────────────────────

    def detect_regime(
        self,
        prices: Optional[pd.Series] = None,
        vix:    Optional[pd.Series] = None,
    ) -> Optional[RegimeState]:
        if prices is None:
            prices, vix = self._get_market_data()
        if prices is None or len(prices) < 30:
            logger.warning("가격 데이터 부족 — 체제 감지 스킵")
            return self._latest_regime

        try:
            state = self.regime_detector.detect(prices=prices, vix=vix)
            self._latest_regime = state
            return state
        except Exception as e:
            logger.error("체제 감지 오류: %s", e)
            return self._latest_regime

    # ─────────────────────────────────────────
    # STEP 2: 전략 선택
    # ─────────────────────────────────────────

    def select_strategy(
        self,
        regime_state: RegimeState,
        additional_context: str = "",
    ) -> SelectionResult:
        force_fallback = not self.config.use_claude
        try:
            result = self.strategy_selector.select(
                regime_state=regime_state,
                strategy_returns=self._strategy_returns,
                portfolio_value=self.config.portfolio_value,
                additional_context=additional_context,
                force_fallback=force_fallback,
            )
            self._latest_selection = result
            return result
        except Exception as e:
            logger.error("전략 선택 오류: %s", e)
            from core.strategy_selector import _fallback_result
            return _fallback_result(regime_state.regime)

    # ─────────────────────────────────────────
    # STEP 3: 포트폴리오 구성
    # ─────────────────────────────────────────

    def construct_portfolio(
        self,
        selection: SelectionResult,
        regime:    MarketRegime,
        returns:   Optional[pd.DataFrame] = None,
    ) -> PortfolioConstruction:
        signals = self._get_signals(regime)
        if not signals:
            logger.warning("신호 없음 — 빈 포지션")
            signals = []

        if returns is None:
            returns = self._get_returns()

        current = {}
        if self._latest_construction:
            current = {t: w.target_weight
                       for t, w in self._latest_construction.weights.items()}

        try:
            construction = self.portfolio_constructor.construct(
                signals=signals,
                selection_result=selection,
                returns=returns,
                current_weights=current,
                regime=regime,
            )
            self._latest_construction = construction
            return construction
        except Exception as e:
            logger.error("포트폴리오 구성 오류: %s", e)
            return self.portfolio_constructor._empty_construction()

    # ─────────────────────────────────────────
    # STEP 4: Claude 시장 분석
    # ─────────────────────────────────────────

    def run_market_analysis(
        self,
        regime_state: RegimeState,
        macro_snapshot: Optional[dict] = None,
        recent_news: Optional[list[str]] = None,
    ) -> Optional[dict]:
        if not self.config.use_claude:
            return None

        macro   = macro_snapshot or {}
        news    = recent_news or []
        port_summary = {}
        if self._latest_construction:
            c = self._latest_construction
            port_summary = {
                "gross_exposure": round(c.gross_exposure, 3),
                "n_positions":    len(c.weights),
                "n_long":         c.n_long,
                "n_short":        c.n_short,
            }

        prompt = market_analysis_prompt(
            regime_state_dict=regime_state.to_dict(),
            macro_snapshot=macro,
            recent_news=news,
            portfolio_summary=port_summary,
        )
        raw = self._claude.call(prompt, max_daily=self.config.max_claude_calls_day)
        if not raw:
            return None
        try:
            return extract_and_validate_json(
                raw, ["outlook", "market_summary", "key_risks",
                      "confidence", "recommended_action"]
            )
        except Exception as e:
            logger.error("시장 분석 파싱 오류: %s", e)
            return None

    # ─────────────────────────────────────────
    # STEP 5: 리스크 평가
    # ─────────────────────────────────────────

    def run_risk_assessment(
        self,
        regime_state: RegimeState,
        risk_metrics: Optional[dict] = None,
    ) -> Optional[dict]:
        if not self.config.use_claude:
            return None

        metrics = risk_metrics or self._compute_portfolio_risk()
        positions = []
        if self._latest_construction:
            for t, w in list(self._latest_construction.weights.items())[:20]:
                positions.append({"ticker": t, "weight": round(w.target_weight, 4)})

        limits = {
            "max_gross_exposure": self.config.max_gross_exposure,
            "max_single_weight":  self.config.max_weight,
            "max_turnover":       self.config.max_turnover,
        }
        prompt = risk_assessment_prompt(
            portfolio_risk_metrics=metrics,
            regime_state_dict=regime_state.to_dict(),
            position_details=positions,
            risk_limits=limits,
        )
        raw = self._claude.call(prompt, max_daily=self.config.max_claude_calls_day)
        if not raw:
            return None
        try:
            result = extract_and_validate_json(
                raw, ["overall_risk_level", "breaches", "immediate_actions", "commentary"]
            )
            # red 경보 시 자동 경고
            if result.get("overall_risk_level") in ("orange", "red"):
                logger.warning("⚠ 리스크 경보: %s — %s",
                               result["overall_risk_level"], result.get("commentary", ""))
            return result
        except Exception as e:
            logger.error("리스크 평가 파싱 오류: %s", e)
            return None

    # ─────────────────────────────────────────
    # STEP 6: 성과 피드백 루프
    # ─────────────────────────────────────────

    def apply_feedback(self, daily_pnl: Optional[float] = None) -> None:
        """성과가 나쁜 전략 비중 자동 감소"""
        if daily_pnl is not None:
            self._daily_pnl.append(daily_pnl)

        if not self._strategy_returns:
            return

        adjusted = self.strategy_selector.apply_performance_feedback(
            strategy_returns=self._strategy_returns,
            decay=self.config.feedback_decay,
        )
        if adjusted:
            logger.info(
                "성과 피드백 반영: %s",
                {k: f"{v:.1%}" for k, v in adjusted.items()},
            )

    # ─────────────────────────────────────────
    # STEP 7: 이상 감지 + Claude 대응
    # ─────────────────────────────────────────

    def check_anomalies(
        self,
        daily_return: Optional[float] = None,
        returns_df:   Optional[pd.DataFrame] = None,
    ) -> Optional[dict]:
        anomalies: list[dict] = []

        if daily_return is not None:
            a = self._anomaly.update(daily_return)
            if a:
                anomalies.append(a)

        if returns_df is not None and len(returns_df) >= 10:
            a = self._anomaly.check_correlation_breakdown(returns_df.iloc[-20:])
            if a:
                anomalies.append(a)

        if not anomalies:
            return None

        logger.warning("이상 감지: %s", anomalies)

        if not self.config.use_claude:
            return {"anomalies": anomalies, "source": "rule_based"}

        market_ctx = {}
        if self._latest_regime:
            market_ctx = {"regime": self._latest_regime.regime.value,
                          "vix": self._latest_regime.indicators.get("vix_normalized")}
        port_ctx = {}
        if self._latest_construction:
            port_ctx = {"gross_exposure": self._latest_construction.gross_exposure,
                        "n_positions": len(self._latest_construction.weights)}

        prompt = anomaly_detection_prompt(
            anomalies=anomalies,
            market_context=market_ctx,
            portfolio_context=port_ctx,
        )
        raw = self._claude.call(prompt, max_daily=self.config.max_claude_calls_day)
        if not raw:
            return {"anomalies": anomalies, "source": "rule_based"}
        try:
            return extract_and_validate_json(
                raw, ["severity", "recommended_response", "specific_actions", "urgency_minutes"]
            )
        except Exception as e:
            logger.error("이상 감지 파싱 오류: %s", e)
            return {"anomalies": anomalies, "source": "rule_based"}

    # ─────────────────────────────────────────
    # 전체 파이프라인 실행
    # ─────────────────────────────────────────

    def run_pipeline(
        self,
        prices:         Optional[pd.Series]    = None,
        vix:            Optional[pd.Series]    = None,
        returns:        Optional[pd.DataFrame] = None,
        macro_snapshot: Optional[dict]         = None,
        recent_news:    Optional[list[str]]    = None,
        run_analysis:   bool                   = True,
        run_risk:       bool                   = True,
    ) -> PipelineResult:
        """
        데이터 → 피처 → 체제 → 전략 → 포트폴리오 → 리스크 전체 파이프라인.

        Parameters
        ----------
        prices         : 시장 가격 시계열
        vix            : VIX 시계열
        returns        : 종목별 수익률 DataFrame
        macro_snapshot : 거시 경제 지표 dict
        recent_news    : 최근 뉴스 리스트
        run_analysis   : True이면 Claude 시장 분석 실행
        run_risk       : True이면 Claude 리스크 평가 실행
        """
        t0 = time.time()
        self._run_id += 1
        run_id = f"run-{self._run_id:05d}-{datetime.utcnow().strftime('%H%M%S')}"
        errors: list[str] = []
        claude_calls_before = self._claude.calls_today

        logger.info("═" * 60)
        logger.info("파이프라인 시작: %s", run_id)

        # ── 1. 체제 감지 ──────────────────────────
        regime_state = None
        try:
            regime_state = self.detect_regime(prices=prices, vix=vix)
            if regime_state:
                logger.info("체제: %s (%.1f%%)", regime_state.regime.value,
                            regime_state.confidence * 100)
        except Exception as e:
            errors.append(f"regime: {e}")
            logger.error("체제 감지 실패: %s", e)

        if regime_state is None:
            regime_state = self._latest_regime
        if regime_state is None:
            errors.append("regime_state 없음 — 파이프라인 중단")
            return PipelineResult(
                run_id=run_id, timestamp=datetime.utcnow(),
                regime_state=None, selection=None, construction=None,
                market_analysis=None, risk_assessment=None,
                elapsed_sec=time.time() - t0, errors=errors,
            )

        # ── 2. 전략 선택 ──────────────────────────
        selection = None
        try:
            ctx = ""
            if macro_snapshot:
                ctx = f"Fed Rate={macro_snapshot.get('fed_rate','?')}, CPI={macro_snapshot.get('cpi_yoy','?')}"
            selection = self.select_strategy(regime_state, additional_context=ctx)
            logger.info("전략 가중치: %s",
                        {k: f"{v:.0%}" for k, v in selection.weights.items() if v > 0.01})
        except Exception as e:
            errors.append(f"strategy: {e}")
            logger.error("전략 선택 실패: %s", e)

        # ── 3. 포트폴리오 구성 ────────────────────
        construction = None
        if selection:
            try:
                construction = self.construct_portfolio(
                    selection=selection,
                    regime=regime_state.regime,
                    returns=returns,
                )
                logger.info(
                    "포트폴리오: 롱=%d 숏=%d gross=%.2fx 턴오버=%.1f%%",
                    construction.n_long, construction.n_short,
                    construction.gross_exposure,
                    construction.expected_turnover * 100,
                )
            except Exception as e:
                errors.append(f"construction: {e}")
                logger.error("포트폴리오 구성 실패: %s", e)

        # ── 4. Claude 시장 분석 ───────────────────
        market_analysis = None
        if run_analysis and regime_state:
            try:
                market_analysis = self.run_market_analysis(
                    regime_state=regime_state,
                    macro_snapshot=macro_snapshot,
                    recent_news=recent_news,
                )
                if market_analysis:
                    logger.info("시장 분석: outlook=%s, action=%s",
                                market_analysis.get("outlook"),
                                market_analysis.get("recommended_action"))
            except Exception as e:
                errors.append(f"market_analysis: {e}")
                logger.error("시장 분석 실패: %s", e)

        # ── 5. 리스크 평가 ────────────────────────
        risk_assessment = None
        if run_risk and regime_state:
            try:
                risk_assessment = self.run_risk_assessment(regime_state=regime_state)
                if risk_assessment:
                    logger.info("리스크 레벨: %s", risk_assessment.get("overall_risk_level"))
            except Exception as e:
                errors.append(f"risk_assessment: {e}")
                logger.error("리스크 평가 실패: %s", e)

        elapsed = time.time() - t0
        result = PipelineResult(
            run_id=run_id,
            timestamp=datetime.utcnow(),
            regime_state=regime_state,
            selection=selection,
            construction=construction,
            market_analysis=market_analysis,
            risk_assessment=risk_assessment,
            elapsed_sec=elapsed,
            errors=errors,
            claude_calls=self._claude.calls_today - claude_calls_before,
        )
        self._pipeline_history.append(result)
        logger.info("파이프라인 완료: %.2fs | Claude호출=%d | 오류=%d",
                    elapsed, result.claude_calls, len(errors))
        logger.info("═" * 60)
        return result

    # ─────────────────────────────────────────
    # 장 마감 후 성과 리뷰
    # ─────────────────────────────────────────

    def run_performance_review(
        self,
        period: str = "daily",
        benchmark_return: float = 0.0,
    ) -> Optional[dict]:
        if not self.config.use_claude:
            return None

        port_perf = self._compute_portfolio_performance()
        strat_contributions = {
            s: round(float(r.mean()) if len(r) > 0 else 0.0, 6)
            for s, r in self._strategy_returns.items()
        }
        benchmark_perf = {"return": benchmark_return, "ticker": "SPY"}
        regime_hist = self.regime_detector.history(n=5)
        attribution = {"factor": 0.0, "timing": 0.0, "selection": 0.0}

        prompt = performance_review_prompt(
            period=period,
            portfolio_performance=port_perf,
            strategy_contributions=strat_contributions,
            benchmark_performance=benchmark_perf,
            regime_history=regime_hist,
            attribution=attribution,
        )
        raw = self._claude.call(prompt, max_daily=self.config.max_claude_calls_day)
        if not raw:
            return None
        try:
            result = extract_and_validate_json(
                raw, ["period_summary", "vs_benchmark",
                      "strategy_adjustments", "next_period_outlook"]
            )
            # 전략 조정 반영
            adjustments = result.get("strategy_adjustments", [])
            if adjustments and self._latest_selection:
                for adj in adjustments:
                    name = adj.get("strategy")
                    new_w = adj.get("suggested_weight", None)
                    if name and new_w is not None:
                        logger.info("전략 가중치 조정 제안: %s → %.1f%%", name, new_w * 100)
            return result
        except Exception as e:
            logger.error("성과 리뷰 파싱 오류: %s", e)
            return None

    # ─────────────────────────────────────────
    # 보조 계산 메서드
    # ─────────────────────────────────────────

    def _compute_portfolio_risk(self) -> dict:
        pnl = self._daily_pnl[-60:] if self._daily_pnl else []
        if not pnl:
            return {"var_95": 0.0, "cvar_95": 0.0, "volatility": 0.0}
        arr = np.array(pnl)
        vol = float(arr.std() * np.sqrt(252))
        var = float(np.percentile(arr, 5))
        cvar = float(arr[arr <= var].mean()) if (arr <= var).any() else var
        return {
            "annualized_volatility": round(vol, 4),
            "var_95_daily":          round(var, 6),
            "cvar_95_daily":         round(cvar, 6),
            "gross_exposure":        round(
                self._latest_construction.gross_exposure
                if self._latest_construction else 0.0, 3
            ),
        }

    def _compute_portfolio_performance(self) -> dict:
        pnl = self._daily_pnl[-self.config.performance_window:] if self._daily_pnl else []
        if not pnl:
            return {"total_return": 0.0, "sharpe": 0.0, "max_drawdown": 0.0}
        arr   = np.array(pnl)
        total = float((1 + arr).prod() - 1)
        vol   = float(arr.std() * np.sqrt(252)) + 1e-8
        sharpe = float(arr.mean() * 252 / vol)
        cum   = np.cumprod(1 + arr)
        mdd   = float(((cum - np.maximum.accumulate(cum)) / np.maximum.accumulate(cum)).min())
        return {
            "total_return": round(total, 6),
            "sharpe_ratio": round(sharpe, 3),
            "max_drawdown": round(mdd, 6),
            "period_days":  len(pnl),
        }

    # ─────────────────────────────────────────
    # 스케줄러 기반 자동 실행
    # ─────────────────────────────────────────

    def _pre_market_job(self) -> None:
        """장 시작 전: 체제 분석 + 전략 선택"""
        logger.info("[ PRE-MARKET ] 장 시작 전 분석 실행")
        self.state = OrchestratorState.PRE_MARKET
        self.run_pipeline(run_analysis=True, run_risk=False)
        self.state = OrchestratorState.IDLE

    def _intraday_job(self) -> None:
        """장 중: 경량 파이프라인 (분석·리뷰 생략)"""
        logger.info("[ INTRADAY ] 장 중 모니터링")
        self.state = OrchestratorState.INTRADAY
        self.run_pipeline(run_analysis=False, run_risk=True)
        self.state = OrchestratorState.IDLE

    def _post_market_job(self) -> None:
        """장 마감 후: 성과 리뷰 + 피드백"""
        logger.info("[ POST-MARKET ] 장 마감 후 리뷰")
        self.state = OrchestratorState.POST_MARKET
        self.apply_feedback()
        self.run_performance_review(period="daily")
        self.state = OrchestratorState.IDLE

    def start_scheduler(self) -> None:
        """스케줄러 시작 (데몬 스레드)"""
        interval_sec = self.config.intraday_interval * 60

        self._scheduler.every(
            interval_sec=interval_sec,
            fn=self._intraday_job,
            name="intraday",
        )
        # 매일 1회 pre/post 는 외부에서 cron 등으로 트리거하거나
        # 간단히 24h 주기로 등록
        self._scheduler.every(
            interval_sec=86400,
            fn=self._pre_market_job,
            name="pre_market",
        )
        self._scheduler.every(
            interval_sec=86400,
            fn=self._post_market_job,
            name="post_market",
        )
        self._scheduler.start()
        logger.info("스케줄러 시작: 장 중 모니터링 %d분 간격", self.config.intraday_interval)

    def stop_scheduler(self) -> None:
        self._scheduler.stop()
        self.state = OrchestratorState.STOPPED
        logger.info("스케줄러 중지")

    # ─────────────────────────────────────────
    # 상태 조회
    # ─────────────────────────────────────────

    def status(self) -> dict:
        return {
            "version":           VERSION,
            "state":             self.state.value,
            "pipeline_runs":     self._run_id,
            "claude_calls_today": self._claude.calls_today,
            "latest_regime":     self._latest_regime.regime.value
                                 if self._latest_regime else None,
            "latest_risk_level": self._latest_selection.risk_level
                                 if self._latest_selection else None,
            "n_positions":       len(self._latest_construction.weights)
                                 if self._latest_construction else 0,
            "portfolio_value":   self.config.portfolio_value,
        }

    def history(self, n: int = 10) -> list[dict]:
        return [r.to_dict() for r in self._pipeline_history[-n:]]

    def to_json(self, result: PipelineResult) -> str:
        return json.dumps(result.to_dict(), cls=NumpyEncoder, ensure_ascii=False, indent=2)


# ─────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────

def create_orchestrator(
    api_key:    Optional[str]        = None,
    config:     Optional[OrchestratorConfig] = None,
    data_fn:    Optional[Callable]   = None,
    signal_fn:  Optional[Callable]   = None,
    returns_fn: Optional[Callable]   = None,
) -> QuantOrchestrator:
    cfg = config or OrchestratorConfig()
    key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    return QuantOrchestrator(
        config=cfg,
        api_key=key,
        data_fn=data_fn,
        signal_fn=signal_fn,
        returns_fn=returns_fn,
    )


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=f"QuantOrchestrator v{VERSION} — 퀀트 AI 에이전트 CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
예시:
  # 1회 파이프라인 실행 (fallback, 더미 데이터)
  python core/orchestrator.py run --no-claude

  # 스케줄러 데몬 시작
  python core/orchestrator.py start --interval 30

  # 현재 상태 확인
  python core/orchestrator.py status

  # 성과 리뷰 (fallback)
  python core/orchestrator.py review --no-claude
        """,
    )
    sub = p.add_subparsers(dest="command", required=True)

    # run
    r = sub.add_parser("run", help="파이프라인 1회 실행")
    r.add_argument("--no-claude",   action="store_true", help="Claude API 없이 fallback 모드")
    r.add_argument("--n-assets",    type=int, default=20, help="더미 자산 수")
    r.add_argument("--regime",      default=None, help="체제 강제 지정 (테스트용)")
    r.add_argument("--json",        action="store_true", help="JSON 출력")
    r.add_argument("--api-key",     default=None, help="Anthropic API 키")

    # start
    s = sub.add_parser("start", help="스케줄러 데몬 시작")
    s.add_argument("--interval",    type=int, default=30, help="장 중 모니터링 간격 (분)")
    s.add_argument("--no-claude",   action="store_true")
    s.add_argument("--api-key",     default=None)

    # status
    sub.add_parser("status", help="현재 상태 확인")

    # review
    rv = sub.add_parser("review", help="성과 리뷰 실행")
    rv.add_argument("--no-claude",  action="store_true")
    rv.add_argument("--api-key",    default=None)

    return p


def _make_dummy_data(n_assets: int = 20, n_days: int = 500):
    """CLI 테스트용 더미 데이터 생성"""
    np.random.seed(42)
    dates   = pd.date_range("2022-01-01", periods=n_days, freq="B")
    returns_arr = np.random.normal(0.0003, 0.012, n_days)
    prices  = pd.Series(100 * np.cumprod(1 + returns_arr), index=dates)
    vix     = pd.Series(20 + 10 * np.abs(returns_arr) / 0.012, index=dates)

    tickers = [f"ASSET{i:02d}" for i in range(n_assets)]
    ret_df  = pd.DataFrame(
        np.random.normal(0.0003, 0.015, (n_days, n_assets)),
        index=dates, columns=tickers,
    )
    return prices, vix, ret_df, tickers


def main() -> None:
    args = _build_cli().parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    # ── run ──────────────────────────────────
    if args.command == "run":
        prices, vix, ret_df, tickers = _make_dummy_data(args.n_assets)

        cfg = OrchestratorConfig(
            use_claude=not args.no_claude,
            portfolio_value=5_000_000,
        )

        # 더미 신호 생성 함수
        def dummy_signals(regime: MarketRegime) -> list[Signal]:
            sigs = []
            for s in AVAILABLE_STRATEGIES:
                for t in tickers:
                    sigs.append(Signal(
                        ticker=t,
                        value=float(np.random.uniform(-0.6, 0.8)),
                        strategy=s,
                        confidence=float(np.random.uniform(0.5, 1.0)),
                    ))
            return sigs

        orch = create_orchestrator(
            api_key=args.api_key,
            config=cfg,
            data_fn=lambda: (prices, vix),
            signal_fn=dummy_signals,
            returns_fn=lambda: ret_df,
        )

        result = orch.run_pipeline(
            prices=prices, vix=vix, returns=ret_df,
            run_analysis=not args.no_claude,
            run_risk=not args.no_claude,
        )

        if args.json:
            print(orch.to_json(result))
        else:
            print()
            print("═" * 60)
            print(f"  파이프라인 결과: {result.run_id}")
            print("═" * 60)
            if result.regime_state:
                print(orch.regime_detector.summary(result.regime_state))
            if result.selection:
                print()
                print(orch.strategy_selector.summary(result.selection))
            if result.construction:
                print()
                print(result.construction.summary())
            if result.market_analysis:
                print()
                print("## Claude 시장 분석")
                for k, v in result.market_analysis.items():
                    print(f"  {k}: {v}")
            if result.risk_assessment:
                print()
                print("## Claude 리스크 평가")
                for k, v in result.risk_assessment.items():
                    print(f"  {k}: {v}")
            if result.errors:
                print()
                print(f"⚠ 오류: {result.errors}")
            print()
            print(f"  소요: {result.elapsed_sec:.2f}s | Claude호출: {result.claude_calls}")
            print(f"  상태: {json.dumps(orch.status(), ensure_ascii=False)}")

    # ── start ─────────────────────────────────
    elif args.command == "start":
        cfg = OrchestratorConfig(
            use_claude=not args.no_claude,
            intraday_interval=args.interval,
        )
        orch = create_orchestrator(api_key=args.api_key, config=cfg)
        orch.start_scheduler()

        # Ctrl+C 핸들러
        def _handler(sig, frame):
            print("\n\n종료 신호 수신 — 스케줄러 중지...")
            orch.stop_scheduler()
            sys.exit(0)

        signal.signal(signal.SIGINT, _handler)
        signal.signal(signal.SIGTERM, _handler)

        print(f"스케줄러 시작 (장 중 모니터링 {args.interval}분 간격). Ctrl+C로 중지.")
        while True:
            time.sleep(1)

    # ── status ────────────────────────────────
    elif args.command == "status":
        orch = create_orchestrator()
        print(json.dumps(orch.status(), cls=NumpyEncoder, ensure_ascii=False, indent=2))

    # ── review ────────────────────────────────
    elif args.command == "review":
        cfg = OrchestratorConfig(use_claude=not args.no_claude)
        orch = create_orchestrator(api_key=args.api_key, config=cfg)
        result = orch.run_performance_review()
        if result:
            print(json.dumps(result, cls=NumpyEncoder, ensure_ascii=False, indent=2))
        else:
            print("성과 리뷰 결과 없음 (Claude 미사용 또는 데이터 부족)")


if __name__ == "__main__":
    main()
PYEOF

# ── core/prompts.py ────────────────────────────────────────
echo "  생성 중: core/prompts.py"
cat > "core/prompts.py" << 'PYEOF'
from __future__ import annotations
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))

import json
from datetime import datetime
from typing import Optional

from core.market_regime import NumpyEncoder


# ─────────────────────────────────────────────
# Shared helpers
# ─────────────────────────────────────────────

def _j(obj) -> str:
    """NumpyEncoder JSON 직렬화 헬퍼"""
    return json.dumps(obj, cls=NumpyEncoder, ensure_ascii=False, indent=2)


def _now() -> str:
    return datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")


# ─────────────────────────────────────────────
# 1. 시장 분석 프롬프트
# ─────────────────────────────────────────────

def market_analysis_prompt(
    regime_state_dict: dict,
    macro_snapshot: dict,
    recent_news: list[str],
    portfolio_summary: dict,
) -> str:
    """
    장 시작 전 / 주기적 시장 분석.
    Claude → JSON 반환:
      { outlook, key_risks, opportunities, confidence, recommended_action }
    """
    news_block = "\n".join(f"  - {n}" for n in recent_news[:10]) or "  (없음)"

    return f"""당신은 세계 최고 수준의 퀀트 헤지펀드 수석 포트폴리오 매니저(PM)입니다.
현재 시각: {_now()}

## 현재 시장 체제
```json
{_j(regime_state_dict)}
```

## 거시경제 스냅샷
```json
{_j(macro_snapshot)}
```

## 최근 주요 뉴스
{news_block}

## 현재 포트폴리오 상태
```json
{_j(portfolio_summary)}
```

## 임무
위 정보를 종합하여 **오늘의 시장 분석 보고서**를 작성하십시오.

## 반드시 아래 JSON 형식으로만 응답하십시오 (다른 텍스트 없이)
```json
{{
  "outlook": "bullish|bearish|neutral|cautious 중 하나",
  "market_summary": "현재 시장 상황 요약 (한국어, 150자 이내)",
  "key_risks": [
    "주요 리스크 1",
    "주요 리스크 2",
    "주요 리스크 3"
  ],
  "opportunities": [
    "기회 요인 1",
    "기회 요인 2"
  ],
  "sector_views": {{
    "technology": "overweight|neutral|underweight",
    "financials":  "overweight|neutral|underweight",
    "energy":      "overweight|neutral|underweight",
    "healthcare":  "overweight|neutral|underweight",
    "consumer":    "overweight|neutral|underweight"
  }},
  "confidence": 0.75,
  "recommended_action": "hold|reduce_risk|increase_risk|rebalance 중 하나",
  "action_rationale": "행동 근거 (한국어, 100자 이내)"
}}
```

제약: confidence 범위 0.0~1.0"""


# ─────────────────────────────────────────────
# 2. 전략 선택 프롬프트
# ─────────────────────────────────────────────

def strategy_selection_prompt(
    regime_state_dict: dict,
    strategy_performances: list[dict],
    portfolio_value: float,
    available_strategies: list[str],
    additional_context: str = "",
) -> str:
    """
    체제 + 성과 → 최적 전략 가중치 결정.
    Claude → JSON 반환:
      { weights, rationale, risk_level, max_gross_exposure, rebalance_freq, special_instructions }
    """
    perf_block = _j(strategy_performances)
    regime_block = _j(regime_state_dict)
    ctx_line = f"\n- 추가 컨텍스트: {additional_context}" if additional_context else ""

    return f"""당신은 세계 최고 수준의 퀀트 헤지펀드 포트폴리오 매니저(PM)입니다.
운용 철학: 리스크 조정 수익률 극대화, 꼬리 위험 통제, 체제 적응형 전략 배분.
현재 시각: {_now()}

## 현재 시장 체제
```json
{regime_block}
```

## 전략별 최근 성과
```json
{perf_block}
```

## 포트폴리오 현황
- 운용 자산(AUM): ${portfolio_value:,.0f}{ctx_line}

## 선택 가능 전략
{_j(available_strategies)}

## 판단 기준
1. 체제 적합성: 현 체제에서 역사적으로 어떤 전략이 우월한가?
2. 최근 성과 모멘텀: Sharpe/Calmar 우수 전략에 더 높은 가중치
3. 리스크 관리: 체제 전환 확률(transition_probability)이 높으면 방어적 배분
4. 분산: 단일 전략 60% 초과 금지

## 반드시 아래 JSON 형식으로만 응답하십시오 (다른 텍스트 없이)
```json
{{
  "weights": {{
    "momentum": 0.00,
    "mean_reversion": 0.00,
    "factor": 0.00,
    "ml_ensemble": 0.00,
    "ensemble": 0.00
  }},
  "rationale": "선택 근거 (한국어, 200자 이내)",
  "risk_level": "low|medium|high|extreme 중 하나",
  "max_gross_exposure": 1.0,
  "rebalance_freq": "daily|weekly|monthly 중 하나",
  "special_instructions": ["추가 지시사항 (없으면 빈 배열)"]
}}
```

제약:
- weights 합계 = 1.0 (소수점 4자리)
- max_gross_exposure 범위: 0.5 ~ 2.0
- crisis 체제: max_gross_exposure ≤ 0.8, momentum 가중치 최소화"""


# ─────────────────────────────────────────────
# 3. 리스크 판단 프롬프트
# ─────────────────────────────────────────────

def risk_assessment_prompt(
    portfolio_risk_metrics: dict,
    regime_state_dict: dict,
    position_details: list[dict],
    risk_limits: dict,
) -> str:
    """
    실시간 리스크 모니터링 및 경보.
    Claude → JSON 반환:
      { risk_level, breaches, actions, stop_loss_triggers, commentary }
    """
    pos_block  = _j(position_details[:20])   # 상위 20 포지션만
    risk_block = _j(portfolio_risk_metrics)
    lim_block  = _j(risk_limits)

    return f"""당신은 퀀트 헤지펀드의 최고 리스크 관리자(CRO)입니다.
포트폴리오를 꼼꼼히 점검하고 즉각 조치가 필요한 사항을 보고하십시오.
현재 시각: {_now()}

## 포트폴리오 리스크 지표
```json
{risk_block}
```

## 현재 시장 체제
```json
{_j(regime_state_dict)}
```

## 주요 포지션 (상위 20)
```json
{pos_block}
```

## 리스크 한도
```json
{lim_block}
```

## 반드시 아래 JSON 형식으로만 응답하십시오 (다른 텍스트 없이)
```json
{{
  "overall_risk_level": "green|yellow|orange|red 중 하나",
  "breaches": [
    {{
      "metric": "위반된 지표명",
      "current_value": 0.0,
      "limit_value": 0.0,
      "severity": "warning|critical 중 하나"
    }}
  ],
  "immediate_actions": [
    "즉시 취해야 할 조치 1",
    "즉시 취해야 할 조치 2"
  ],
  "stop_loss_triggers": [
    {{
      "ticker": "종목명",
      "reason": "손절 사유",
      "suggested_action": "close|reduce_50pct|hedge 중 하나"
    }}
  ],
  "hedging_suggestions": [
    "헤지 제안 1"
  ],
  "commentary": "전반적 리스크 상황 코멘트 (한국어, 150자 이내)"
}}
```

breaches, immediate_actions, stop_loss_triggers, hedging_suggestions는 없으면 빈 배열."""


# ─────────────────────────────────────────────
# 4. 성과 리뷰 프롬프트
# ─────────────────────────────────────────────

def performance_review_prompt(
    period: str,
    portfolio_performance: dict,
    strategy_contributions: dict,
    benchmark_performance: dict,
    regime_history: list[dict],
    attribution: dict,
) -> str:
    """
    장 마감 후 / 주간 성과 리뷰.
    Claude → JSON 반환:
      { summary, attribution_analysis, strategy_adjustments, lessons, next_period_outlook }
    """
    return f"""당신은 퀀트 헤지펀드의 수석 포트폴리오 매니저(PM)입니다.
해당 기간의 성과를 분석하고 다음 기간 전략을 수립하십시오.
현재 시각: {_now()} | 리뷰 기간: {period}

## 포트폴리오 성과
```json
{_j(portfolio_performance)}
```

## 전략별 기여도
```json
{_j(strategy_contributions)}
```

## 벤치마크 성과
```json
{_j(benchmark_performance)}
```

## 체제 변화 이력
```json
{_j(regime_history)}
```

## 수익 귀속 분석
```json
{_j(attribution)}
```

## 반드시 아래 JSON 형식으로만 응답하십시오 (다른 텍스트 없이)
```json
{{
  "period_summary": "기간 성과 요약 (한국어, 200자 이내)",
  "vs_benchmark": "outperform|underperform|inline 중 하나",
  "alpha_sources": [
    "알파 원천 1",
    "알파 원천 2"
  ],
  "detractors": [
    "성과 저해 요인 1",
    "성과 저해 요인 2"
  ],
  "strategy_adjustments": [
    {{
      "strategy": "전략명",
      "current_weight": 0.0,
      "suggested_weight": 0.0,
      "reason": "조정 사유 (한국어)"
    }}
  ],
  "lessons_learned": [
    "배운 점 1",
    "배운 점 2"
  ],
  "next_period_outlook": "다음 기간 전망 (한국어, 150자 이내)",
  "regime_alignment_score": 0.0
}}
```

제약:
- strategy_adjustments의 suggested_weight 합계 = 1.0
- regime_alignment_score 범위: 0.0(최악) ~ 1.0(최고)"""


# ─────────────────────────────────────────────
# 5. 이상 감지 프롬프트
# ─────────────────────────────────────────────

def anomaly_detection_prompt(
    anomalies: list[dict],
    market_context: dict,
    portfolio_context: dict,
) -> str:
    """
    장 중 이상 징후 감지 및 대응.
    Claude → JSON 반환:
      { severity, anomaly_type, recommended_response, urgency }
    """
    return f"""당신은 퀀트 헤지펀드의 시장 감시 전문가입니다.
아래 이상 징후를 분석하고 즉각적인 대응 방안을 제시하십시오.
현재 시각: {_now()}

## 감지된 이상 징후
```json
{_j(anomalies)}
```

## 시장 컨텍스트
```json
{_j(market_context)}
```

## 포트폴리오 컨텍스트
```json
{_j(portfolio_context)}
```

## 반드시 아래 JSON 형식으로만 응답하십시오 (다른 텍스트 없이)
```json
{{
  "severity": "low|medium|high|critical 중 하나",
  "anomaly_classification": "flash_crash|liquidity_crisis|correlation_breakdown|regime_shift|fat_tail|other 중 하나",
  "is_systemic": true,
  "recommended_response": "monitor|reduce_exposure|halt_trading|emergency_hedge 중 하나",
  "specific_actions": [
    "구체적 조치 1",
    "구체적 조치 2"
  ],
  "estimated_impact_pct": 0.0,
  "urgency_minutes": 15,
  "commentary": "이상 감지 코멘트 (한국어, 150자 이내)"
}}
```

urgency_minutes: 대응이 필요한 시간(분), 즉시=0, 장중=60, 장마감전=240"""


# ─────────────────────────────────────────────
# Response validator (공통)
# ─────────────────────────────────────────────

import re as _re

def extract_and_validate_json(raw: str, required_keys: list[str]) -> dict:
    """
    Claude 응답에서 JSON 추출 및 필수 키 검증.

    Parameters
    ----------
    raw           : Claude 원문 응답
    required_keys : 반드시 존재해야 하는 키 목록

    Returns
    -------
    파싱된 dict

    Raises
    ------
    ValueError : JSON 파싱 실패 또는 필수 키 누락
    """
    # ```json ... ``` 블록 우선
    m = _re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, _re.DOTALL)
    if m:
        text = m.group(1)
    else:
        start = raw.find("{")
        end   = raw.rfind("}")
        if start == -1 or end == -1:
            raise ValueError(f"JSON 블록을 찾을 수 없음: {raw[:200]}")
        text = raw[start:end+1]

    data = json.loads(text)

    missing = [k for k in required_keys if k not in data]
    if missing:
        raise ValueError(f"필수 키 누락: {missing}")

    return data


# ─────────────────────────────────────────────
# Prompt registry
# ─────────────────────────────────────────────

PROMPT_REGISTRY: dict[str, dict] = {
    "market_analysis": {
        "fn":            market_analysis_prompt,
        "required_keys": ["outlook", "market_summary", "key_risks",
                          "confidence", "recommended_action"],
        "description":   "시장 체제 + 매크로 → 오늘 시장 분석",
    },
    "strategy_selection": {
        "fn":            strategy_selection_prompt,
        "required_keys": ["weights", "rationale", "risk_level",
                          "max_gross_exposure", "rebalance_freq"],
        "description":   "체제 + 성과 → 최적 전략 가중치",
    },
    "risk_assessment": {
        "fn":            risk_assessment_prompt,
        "required_keys": ["overall_risk_level", "breaches",
                          "immediate_actions", "commentary"],
        "description":   "포트폴리오 리스크 → 경보 및 조치",
    },
    "performance_review": {
        "fn":            performance_review_prompt,
        "required_keys": ["period_summary", "vs_benchmark",
                          "strategy_adjustments", "next_period_outlook"],
        "description":   "기간 성과 → 리뷰 및 전략 조정 제안",
    },
    "anomaly_detection": {
        "fn":            anomaly_detection_prompt,
        "required_keys": ["severity", "recommended_response",
                          "specific_actions", "urgency_minutes"],
        "description":   "이상 징후 → 즉각 대응 방안",
    },
}


def list_prompts() -> None:
    print("=== 사용 가능한 프롬프트 템플릿 ===")
    for name, meta in PROMPT_REGISTRY.items():
        print(f"  [{name}]")
        print(f"    설명     : {meta['description']}")
        print(f"    필수 키  : {meta['required_keys']}")
        print()


if __name__ == "__main__":
    list_prompts()

    # 샘플 출력
    sample_regime = {
        "regime": "bull", "confidence": 0.82,
        "probabilities": {"bull": 0.82, "bear": 0.05, "sideways": 0.08,
                          "crisis": 0.01, "recovery": 0.04},
        "indicators": {"annualized_return": 0.12, "realized_volatility": 0.14,
                       "vix_normalized": 0.25, "yield_curve": 0.01,
                       "momentum_1m": 0.02, "momentum_3m": 0.06},
        "transition_probability": 0.08,
    }
    prompt = market_analysis_prompt(
        regime_state_dict=sample_regime,
        macro_snapshot={"fed_rate": 5.25, "cpi_yoy": 3.1, "unemployment": 3.9},
        recent_news=["Fed, 기준금리 동결 결정", "S&P500 사상 최고치 경신"],
        portfolio_summary={"nav": 5_000_000, "gross_exposure": 0.95, "n_positions": 45},
    )
    print("=== market_analysis_prompt 샘플 (첫 30줄) ===")
    for line in prompt.split("\n")[:30]:
        print(line)
PYEOF

# ── 생성 결과 확인 ─────────────────────────────────────────
echo ""
echo "생성된 파일:"
_lines_core_market_regime_py=$(wc -l < "core/market_regime.py")
echo "  ✓ $_lines_core_market_regime_py lines  →  core/market_regime.py"
_lines_core_strategy_selector_py=$(wc -l < "core/strategy_selector.py")
echo "  ✓ $_lines_core_strategy_selector_py lines  →  core/strategy_selector.py"
_lines_core_portfolio_constructor_py=$(wc -l < "core/portfolio_constructor.py")
echo "  ✓ $_lines_core_portfolio_constructor_py lines  →  core/portfolio_constructor.py"
_lines_core_orchestrator_py=$(wc -l < "core/orchestrator.py")
echo "  ✓ $_lines_core_orchestrator_py lines  →  core/orchestrator.py"
_lines_core_prompts_py=$(wc -l < "core/prompts.py")
echo "  ✓ $_lines_core_prompts_py lines  →  core/prompts.py"
echo ""
echo "✅ Phase 5 파일 생성 완료!"
