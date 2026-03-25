from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

"""
risk/portfolio_risk.py
──────────────────────
기관급 포트폴리오 리스크 모듈

지원 기능
  • VaR / CVaR          : Historical / Parametric / Monte Carlo
  • MDD                 : 실시간 최대낙폭 추적
  • 스트레스 테스트      : 2008 금융위기 / 2020 코로나 시나리오
  • 상관관계 리스크      : 군집화(클러스터) 분석 + 분산화 점수
  • 레버리지 자동 조절   : 리스크 지표 기반 레버리지 스케일링
"""

import json
import logging
import math
import warnings
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

warnings.filterwarnings("ignore", category=RuntimeWarning)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# NumpyEncoder
# ─────────────────────────────────────────────
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):  return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.ndarray):  return obj.tolist()
        if isinstance(obj, np.bool_):    return bool(obj)
        if isinstance(obj, pd.Timestamp): return obj.isoformat()
        return super().default(obj)


# ─────────────────────────────────────────────
# Enums & Configs
# ─────────────────────────────────────────────
class VaRMethod(str, Enum):
    HISTORICAL  = "historical"
    PARAMETRIC  = "parametric"
    MONTE_CARLO = "monte_carlo"


@dataclass
class VaRConfig:
    confidence_levels: List[float] = field(default_factory=lambda: [0.95, 0.99])
    lookback_days: int   = 252
    mc_simulations: int  = 10_000
    mc_horizon_days: int = 1


@dataclass
class MDDConfig:
    alert_threshold: float = -0.10    # -10 % 이하시 경고
    critical_threshold: float = -0.20  # -20 % 이하시 위험


@dataclass
class StressTestConfig:
    # 충격 배율 (1.0 = 시나리오 수익률 그대로 적용)
    scenario_scale: float = 1.0
    include_recovery: bool = True


@dataclass
class CorrelationConfig:
    lookback_days: int    = 60
    n_clusters: int       = 3
    high_corr_threshold: float = 0.70   # 고상관 경고 기준
    linkage_method: str   = "ward"


@dataclass
class LeverageConfig:
    max_leverage: float  = 2.0
    base_leverage: float = 1.0
    min_leverage: float  = 0.0
    var_limit: float     = 0.02    # 1일 VaR 95% 한도 (2 %)
    mdd_limit: float     = 0.15   # MDD 한도 (15 %)
    vol_target: float    = 0.15   # 목표 연율화 변동성


# ─────────────────────────────────────────────
# 결과 dataclasses
# ─────────────────────────────────────────────
@dataclass
class VaRResult:
    method: str
    confidence_level: float
    var_1d: float          # 1일 VaR (포지션 대비 비율)
    cvar_1d: float         # 1일 CVaR (Expected Shortfall)
    var_dollar: float      # 달러 금액
    cvar_dollar: float
    portfolio_value: float
    details: Dict = field(default_factory=dict)

    def to_dict(self) -> dict: return asdict(self)
    def to_json(self) -> str:
        return json.dumps(self.to_dict(), cls=NumpyEncoder, ensure_ascii=False, indent=2)


@dataclass
class MDDResult:
    current_drawdown: float     # 현재 낙폭
    max_drawdown: float         # 전체 기간 최대낙폭
    peak_value: float
    trough_value: float
    peak_date: Optional[str]
    trough_date: Optional[str]
    recovery_date: Optional[str]
    drawdown_duration_days: int
    alert_level: str            # "normal" / "warning" / "critical"

    def to_dict(self) -> dict: return asdict(self)
    def to_json(self) -> str:
        return json.dumps(self.to_dict(), cls=NumpyEncoder, ensure_ascii=False, indent=2)


@dataclass
class StressTestResult:
    scenario_name: str
    portfolio_loss_pct: float
    portfolio_loss_dollar: float
    worst_asset: str
    worst_asset_loss: float
    asset_losses: Dict[str, float]
    details: Dict = field(default_factory=dict)

    def to_dict(self) -> dict: return asdict(self)
    def to_json(self) -> str:
        return json.dumps(self.to_dict(), cls=NumpyEncoder, ensure_ascii=False, indent=2)


@dataclass
class CorrelationRiskResult:
    avg_correlation: float
    max_correlation: float
    high_corr_pairs: List[Tuple[str, str, float]]
    clusters: Dict[int, List[str]]
    diversification_score: float      # 0(완전집중) ~ 1(완전분산)
    concentration_risk: bool
    details: Dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["high_corr_pairs"] = [list(p) for p in self.high_corr_pairs]
        return d
    def to_json(self) -> str:
        return json.dumps(self.to_dict(), cls=NumpyEncoder, ensure_ascii=False, indent=2)


@dataclass
class LeverageDecision:
    recommended_leverage: float
    current_leverage: float
    adjustment_reason: str
    risk_scores: Dict[str, float]
    should_reduce: bool

    def to_dict(self) -> dict: return asdict(self)
    def to_json(self) -> str:
        return json.dumps(self.to_dict(), cls=NumpyEncoder, ensure_ascii=False, indent=2)


# ─────────────────────────────────────────────
# 1) VaR / CVaR
# ─────────────────────────────────────────────
class VaRCalculator:
    """
    3가지 방법으로 VaR / CVaR 계산.

    portfolio_returns : 포트폴리오 일별 수익률 시리즈
    weights           : {ticker: weight} (dict) — 가중 수익률 계산용
    returns_matrix    : DataFrame (날짜 × 종목) — MC/Hist 다종목용
    """

    def __init__(self, config: VaRConfig):
        self.cfg = config

    # ── Historical VaR ──
    def historical(
        self,
        portfolio_returns: pd.Series,
        portfolio_value: float,
        confidence: float = 0.95,
    ) -> VaRResult:
        rets = portfolio_returns.dropna().tail(self.cfg.lookback_days)
        if len(rets) < 20:
            raise ValueError("Historical VaR: 데이터 부족 (최소 20일)")

        var_pct  = float(-np.percentile(rets, (1 - confidence) * 100))
        tail     = rets[rets <= -var_pct]
        cvar_pct = float(-tail.mean()) if len(tail) > 0 else var_pct

        return VaRResult(
            method="historical",
            confidence_level=confidence,
            var_1d=var_pct,
            cvar_1d=cvar_pct,
            var_dollar=var_pct * portfolio_value,
            cvar_dollar=cvar_pct * portfolio_value,
            portfolio_value=portfolio_value,
            details={
                "n_observations": int(len(rets)),
                "mean_return": float(rets.mean()),
                "std_return": float(rets.std()),
                "skewness": float(stats.skew(rets)),
                "kurtosis": float(stats.kurtosis(rets)),
            },
        )

    # ── Parametric VaR (정규분포 가정) ──
    def parametric(
        self,
        portfolio_returns: pd.Series,
        portfolio_value: float,
        confidence: float = 0.95,
    ) -> VaRResult:
        rets = portfolio_returns.dropna().tail(self.cfg.lookback_days)
        mu   = float(rets.mean())
        sigma = float(rets.std())

        z_score  = stats.norm.ppf(1 - confidence)
        var_pct  = float(-(mu + z_score * sigma))
        cvar_pct = float(-(mu - sigma * stats.norm.pdf(z_score) / (1 - confidence)))

        return VaRResult(
            method="parametric",
            confidence_level=confidence,
            var_1d=max(var_pct, 0.0),
            cvar_1d=max(cvar_pct, 0.0),
            var_dollar=max(var_pct, 0.0) * portfolio_value,
            cvar_dollar=max(cvar_pct, 0.0) * portfolio_value,
            portfolio_value=portfolio_value,
            details={
                "mean": mu,
                "std": sigma,
                "z_score": float(z_score),
                "distribution": "normal",
            },
        )

    # ── Monte Carlo VaR ──
    def monte_carlo(
        self,
        portfolio_returns: pd.Series,
        portfolio_value: float,
        confidence: float = 0.95,
        weights: Optional[Dict[str, float]] = None,
        returns_matrix: Optional[pd.DataFrame] = None,
    ) -> VaRResult:
        cfg = self.cfg
        rng = np.random.default_rng(seed=42)

        if returns_matrix is not None and weights is not None and len(returns_matrix.columns) > 1:
            # 다변량 MC: 상관관계 보존 Cholesky 분해
            rets_mat = returns_matrix.dropna().tail(cfg.lookback_days)
            tickers  = [t for t in weights if t in rets_mat.columns]
            w_arr    = np.array([weights[t] for t in tickers])
            w_arr    = w_arr / w_arr.sum()

            mu_vec   = rets_mat[tickers].mean().values
            cov_mat  = rets_mat[tickers].cov().values

            # Cholesky 분해 (정치성 보장)
            try:
                L = np.linalg.cholesky(cov_mat)
            except np.linalg.LinAlgError:
                cov_mat += np.eye(len(tickers)) * 1e-8
                L = np.linalg.cholesky(cov_mat)

            Z        = rng.standard_normal((cfg.mc_simulations, len(tickers)))
            sim_rets = mu_vec + Z @ L.T          # (n_sim × n_assets)
            port_sim = sim_rets @ w_arr           # (n_sim,)
        else:
            # 단변량 MC
            mu    = float(portfolio_returns.dropna().tail(cfg.lookback_days).mean())
            sigma = float(portfolio_returns.dropna().tail(cfg.lookback_days).std())
            port_sim = rng.normal(mu, sigma, cfg.mc_simulations)

        var_pct  = float(-np.percentile(port_sim, (1 - confidence) * 100))
        tail     = port_sim[port_sim <= -var_pct]
        cvar_pct = float(-tail.mean()) if len(tail) > 0 else var_pct

        return VaRResult(
            method="monte_carlo",
            confidence_level=confidence,
            var_1d=max(var_pct, 0.0),
            cvar_1d=max(cvar_pct, 0.0),
            var_dollar=max(var_pct, 0.0) * portfolio_value,
            cvar_dollar=max(cvar_pct, 0.0) * portfolio_value,
            portfolio_value=portfolio_value,
            details={
                "n_simulations": cfg.mc_simulations,
                "sim_mean": float(port_sim.mean()),
                "sim_std":  float(port_sim.std()),
                "multivariate": returns_matrix is not None and weights is not None,
            },
        )

    def compute_all(
        self,
        portfolio_returns: pd.Series,
        portfolio_value: float,
        weights: Optional[Dict[str, float]] = None,
        returns_matrix: Optional[pd.DataFrame] = None,
    ) -> Dict[str, List[VaRResult]]:
        """3가지 방법 × 복수 신뢰수준 일괄 계산"""
        results: Dict[str, List[VaRResult]] = {
            "historical": [], "parametric": [], "monte_carlo": []
        }
        for conf in self.cfg.confidence_levels:
            results["historical"].append(
                self.historical(portfolio_returns, portfolio_value, conf))
            results["parametric"].append(
                self.parametric(portfolio_returns, portfolio_value, conf))
            results["monte_carlo"].append(
                self.monte_carlo(portfolio_returns, portfolio_value, conf,
                                 weights, returns_matrix))
        return results


# ─────────────────────────────────────────────
# 2) MDD 실시간 추적
# ─────────────────────────────────────────────
class MDDTracker:
    """누적 최대낙폭(MDD) 실시간 추적기."""

    def __init__(self, config: MDDConfig):
        self.cfg = config
        self._equity: pd.Series = pd.Series(dtype=float)

    def update(self, equity_curve: pd.Series) -> MDDResult:
        """equity_curve: DatetimeIndex 인덱스의 포트폴리오 가치 시리즈"""
        self._equity = equity_curve.dropna()
        eq = self._equity

        if len(eq) < 2:
            return MDDResult(0.0, 0.0, float(eq.iloc[-1]) if len(eq) else 0.0,
                             0.0, None, None, None, 0, "normal")

        # 누적 최고점
        rolling_max = eq.cummax()
        drawdown    = (eq - rolling_max) / rolling_max

        max_dd      = float(drawdown.min())
        current_dd  = float(drawdown.iloc[-1])

        peak_idx    = drawdown.idxmin()
        trough_idx  = eq[:peak_idx].idxmax() if isinstance(peak_idx, pd.Timestamp) else None

        # 피크 → 트로프 정확히 재계산
        peak_idx2   = rolling_max.idxmax()
        trough_idx2 = drawdown.idxmin()

        peak_val    = float(rolling_max.max())
        trough_val  = float(eq[trough_idx2]) if trough_idx2 is not None else float(eq.min())

        # 낙폭 지속 일수
        in_dd = drawdown < 0
        dd_duration = int(in_dd.iloc[::-1].cumprod().sum()) if in_dd.any() else 0

        # 회복일 (현재까지 회복 못 하면 None)
        recovery_date = None
        if trough_idx2 is not None:
            post_trough = eq[trough_idx2:]
            recovered   = post_trough[post_trough >= peak_val]
            if len(recovered) > 0:
                recovery_date = str(recovered.index[0])

        # 경고 수준
        if current_dd <= self.cfg.critical_threshold:
            alert = "critical"
        elif current_dd <= self.cfg.alert_threshold:
            alert = "warning"
        else:
            alert = "normal"

        return MDDResult(
            current_drawdown=current_dd,
            max_drawdown=max_dd,
            peak_value=peak_val,
            trough_value=trough_val,
            peak_date=str(peak_idx2) if peak_idx2 is not None else None,
            trough_date=str(trough_idx2) if trough_idx2 is not None else None,
            recovery_date=recovery_date,
            drawdown_duration_days=dd_duration,
            alert_level=alert,
        )


# ─────────────────────────────────────────────
# 3) 스트레스 테스트
# ─────────────────────────────────────────────
# 역사적 시나리오 충격 (자산 클래스별 근사 수익률)
STRESS_SCENARIOS: Dict[str, Dict[str, float]] = {
    "2008_financial_crisis": {
        # 위기 절정기 (2008-09 ~ 2009-03) 근사 누적 충격
        "equity_us":     -0.52,
        "equity_intl":   -0.54,
        "equity_em":     -0.61,
        "bonds_govt":    +0.10,
        "bonds_corp":    -0.18,
        "bonds_hy":      -0.33,
        "commodities":   -0.50,
        "gold":          +0.04,
        "real_estate":   -0.60,
        "default":       -0.40,   # 분류 불명 자산
    },
    "2020_covid_crash": {
        # 2020-02-20 ~ 2020-03-23 급락 구간 근사
        "equity_us":     -0.34,
        "equity_intl":   -0.34,
        "equity_em":     -0.32,
        "bonds_govt":    +0.05,
        "bonds_corp":    -0.08,
        "bonds_hy":      -0.21,
        "commodities":   -0.40,
        "gold":          -0.03,
        "real_estate":   -0.38,
        "default":       -0.25,
    },
    "2022_rate_hike": {
        # 2022년 연준 급격한 금리 인상
        "equity_us":     -0.19,
        "equity_intl":   -0.16,
        "equity_em":     -0.22,
        "bonds_govt":    -0.14,
        "bonds_corp":    -0.16,
        "bonds_hy":      -0.12,
        "commodities":   +0.16,
        "gold":          -0.02,
        "real_estate":   -0.25,
        "default":       -0.18,
    },
}


class StressTester:
    """
    역사적 시나리오 기반 스트레스 테스트.
    포지션별 자산 유형을 매핑해 충격을 적용.
    """

    def __init__(self, config: StressTestConfig):
        self.cfg = config

    def run(
        self,
        positions: Dict[str, float],       # ticker → dollar_value
        asset_type_map: Dict[str, str],     # ticker → 자산 유형 키
        portfolio_value: float,
        scenario_name: str = "2008_financial_crisis",
    ) -> StressTestResult:
        scenario = STRESS_SCENARIOS.get(scenario_name)
        if scenario is None:
            raise ValueError(f"알 수 없는 시나리오: {scenario_name}. "
                             f"가능: {list(STRESS_SCENARIOS.keys())}")

        scale = self.cfg.scenario_scale
        asset_losses: Dict[str, float] = {}
        total_loss = 0.0

        for ticker, dollar_val in positions.items():
            asset_type = asset_type_map.get(ticker, "default")
            shock      = scenario.get(asset_type, scenario["default"])
            loss_pct   = shock * scale
            loss_dollar = dollar_val * loss_pct
            asset_losses[ticker] = float(loss_pct)
            total_loss += loss_dollar

        loss_pct_total = total_loss / portfolio_value if portfolio_value > 0 else 0.0
        worst           = min(asset_losses, key=asset_losses.get) if asset_losses else ""
        worst_loss      = asset_losses.get(worst, 0.0)

        return StressTestResult(
            scenario_name=scenario_name,
            portfolio_loss_pct=float(loss_pct_total),
            portfolio_loss_dollar=float(total_loss),
            worst_asset=worst,
            worst_asset_loss=float(worst_loss),
            asset_losses=asset_losses,
            details={
                "scenario_scale": scale,
                "n_positions": len(positions),
                "scenario_shocks": {k: v for k, v in scenario.items()},
            },
        )

    def run_all(
        self,
        positions: Dict[str, float],
        asset_type_map: Dict[str, str],
        portfolio_value: float,
    ) -> Dict[str, StressTestResult]:
        return {
            name: self.run(positions, asset_type_map, portfolio_value, name)
            for name in STRESS_SCENARIOS
        }


# ─────────────────────────────────────────────
# 4) 상관관계 리스크 & 군집화
# ─────────────────────────────────────────────
class CorrelationRiskAnalyzer:
    """
    포트폴리오 내 종목 간 상관관계를 분석하고
    계층적 군집화로 분산화 수준을 측정.
    """

    def __init__(self, config: CorrelationConfig):
        self.cfg = config

    def analyze(
        self,
        returns_matrix: pd.DataFrame,       # 날짜 × 종목 수익률
        weights: Optional[Dict[str, float]] = None,
    ) -> CorrelationRiskResult:
        cfg  = self.cfg
        rets = returns_matrix.dropna(how="all").tail(cfg.lookback_days)
        rets = rets.dropna(axis=1, how="any")

        if rets.shape[1] < 2:
            return CorrelationRiskResult(
                avg_correlation=0.0, max_correlation=0.0,
                high_corr_pairs=[], clusters={1: list(rets.columns)},
                diversification_score=1.0, concentration_risk=False,
                details={"note": "종목 수 부족"},
            )

        corr_matrix = rets.corr()
        tickers     = list(corr_matrix.columns)
        n           = len(tickers)

        # 평균·최대 상관계수 (대각선 제외)
        mask     = np.triu(np.ones((n, n), dtype=bool), k=1)
        corr_arr = corr_matrix.values
        upper    = corr_arr[mask]

        avg_corr = float(upper.mean()) if len(upper) > 0 else 0.0
        max_corr = float(upper.max())  if len(upper) > 0 else 0.0

        # 고상관 쌍 탐지
        high_pairs: List[Tuple[str, str, float]] = []
        for i in range(n):
            for j in range(i + 1, n):
                c = float(corr_arr[i, j])
                if abs(c) >= cfg.high_corr_threshold:
                    high_pairs.append((tickers[i], tickers[j], c))
        high_pairs.sort(key=lambda x: -abs(x[2]))

        # 계층적 군집화 (Ward linkage)
        dist_matrix = np.sqrt(np.clip((1 - corr_arr) / 2, 0, 1))
        np.fill_diagonal(dist_matrix, 0)
        try:
            condensed = squareform(dist_matrix, checks=False)
            Z         = linkage(condensed, method=cfg.linkage_method)
            labels    = fcluster(Z, t=cfg.n_clusters, criterion="maxclust")
        except Exception:
            labels = np.ones(n, dtype=int)

        clusters: Dict[int, List[str]] = {}
        for idx, lab in enumerate(labels):
            clusters.setdefault(int(lab), []).append(tickers[idx])

        # 분산화 점수 (Diversification Ratio 근사)
        if weights:
            w  = np.array([weights.get(t, 1.0 / n) for t in tickers])
            w  = w / w.sum()
        else:
            w  = np.ones(n) / n

        vols    = rets.std().values
        port_vol = float(np.sqrt(w @ corr_arr @ w * (vols @ w) ** 2 + 1e-10))
        wtd_vol  = float(np.dot(w, vols))
        div_score = min(wtd_vol / (port_vol + 1e-10), 1.0) if port_vol > 0 else 1.0

        concentration_risk = (
            len(high_pairs) > n * 0.3 or
            avg_corr > cfg.high_corr_threshold or
            max(len(v) for v in clusters.values()) / n > 0.6
        )

        return CorrelationRiskResult(
            avg_correlation=avg_corr,
            max_correlation=max_corr,
            high_corr_pairs=high_pairs[:10],   # 상위 10쌍만
            clusters=clusters,
            diversification_score=float(div_score),
            concentration_risk=concentration_risk,
            details={
                "n_assets": n,
                "lookback_days": cfg.lookback_days,
                "n_clusters": cfg.n_clusters,
                "linkage_method": cfg.linkage_method,
            },
        )


# ─────────────────────────────────────────────
# 5) 레버리지 자동 조절
# ─────────────────────────────────────────────
class LeverageController:
    """
    VaR / MDD / 변동성 지표를 종합하여
    적정 레버리지 배율을 계산·권고.
    """

    def __init__(self, config: LeverageConfig):
        self.cfg = config

    def compute(
        self,
        current_leverage: float,
        var_result: Optional[VaRResult]  = None,
        mdd_result: Optional[MDDResult]  = None,
        portfolio_returns: Optional[pd.Series] = None,
    ) -> LeverageDecision:
        cfg = self.cfg
        risk_scores: Dict[str, float] = {}
        reasons: List[str] = []

        # ── VaR 스코어 (var_1d / var_limit 비율) ──
        var_score = 0.0
        if var_result:
            var_score = var_result.var_1d / cfg.var_limit if cfg.var_limit > 0 else 0.0
            risk_scores["var_score"] = float(var_score)
            if var_score > 1.0:
                reasons.append(f"VaR({var_result.var_1d:.2%}) > 한도({cfg.var_limit:.2%})")

        # ── MDD 스코어 ──
        mdd_score = 0.0
        if mdd_result:
            mdd_score = abs(mdd_result.current_drawdown) / cfg.mdd_limit if cfg.mdd_limit > 0 else 0.0
            risk_scores["mdd_score"] = float(mdd_score)
            if mdd_score > 1.0:
                reasons.append(f"MDD({mdd_result.current_drawdown:.2%}) > 한도(-{cfg.mdd_limit:.2%})")

        # ── 변동성 스코어 ──
        vol_score = 0.0
        if portfolio_returns is not None and len(portfolio_returns.dropna()) >= 5:
            realized_vol = float(portfolio_returns.dropna().std() * math.sqrt(252))
            vol_score    = realized_vol / cfg.vol_target if cfg.vol_target > 0 else 0.0
            risk_scores["vol_score"] = float(vol_score)
            risk_scores["realized_vol"] = float(realized_vol)
            if vol_score > 1.0:
                reasons.append(f"실현변동성({realized_vol:.2%}) > 목표({cfg.vol_target:.2%})")

        # ── 종합 리스크 점수 → 권고 레버리지 ──
        combined_score = max(var_score, mdd_score, vol_score)
        if combined_score <= 0:
            combined_score = 1.0  # 데이터 없을 때 현 레버리지 유지

        raw_leverage = cfg.base_leverage / combined_score
        recommended  = float(np.clip(raw_leverage, cfg.min_leverage, cfg.max_leverage))
        should_reduce = recommended < current_leverage

        reason_str = "; ".join(reasons) if reasons else "정상 범위"

        return LeverageDecision(
            recommended_leverage=recommended,
            current_leverage=float(current_leverage),
            adjustment_reason=reason_str,
            risk_scores=risk_scores,
            should_reduce=should_reduce,
        )


# ─────────────────────────────────────────────
# 통합 PortfolioRiskManager
# ─────────────────────────────────────────────
@dataclass
class PortfolioRiskReport:
    var_results: Dict[str, List[dict]]
    mdd: dict
    stress_tests: Dict[str, dict]
    correlation: dict
    leverage: dict
    summary: Dict[str, float]

    def to_json(self) -> str:
        return json.dumps(asdict(self), cls=NumpyEncoder, ensure_ascii=False, indent=2)


class PortfolioRiskManager:
    """
    5개 리스크 모듈 통합 퍼사드.

    run_full_report() 한 번으로 전체 리스크 리포트 생성.
    """

    def __init__(
        self,
        var_config:      Optional[VaRConfig]           = None,
        mdd_config:      Optional[MDDConfig]           = None,
        stress_config:   Optional[StressTestConfig]    = None,
        corr_config:     Optional[CorrelationConfig]   = None,
        leverage_config: Optional[LeverageConfig]      = None,
    ):
        self.var_calc  = VaRCalculator(var_config or VaRConfig())
        self.mdd_track = MDDTracker(mdd_config or MDDConfig())
        self.stress    = StressTester(stress_config or StressTestConfig())
        self.corr      = CorrelationRiskAnalyzer(corr_config or CorrelationConfig())
        self.leverage  = LeverageController(leverage_config or LeverageConfig())

    def run_full_report(
        self,
        portfolio_returns: pd.Series,
        equity_curve: pd.Series,
        portfolio_value: float,
        positions: Optional[Dict[str, float]] = None,
        weights: Optional[Dict[str, float]] = None,
        returns_matrix: Optional[pd.DataFrame] = None,
        asset_type_map: Optional[Dict[str, str]] = None,
        current_leverage: float = 1.0,
    ) -> PortfolioRiskReport:
        """
        전체 리스크 리포트 생성.

        Parameters
        ----------
        portfolio_returns : 포트폴리오 일별 수익률
        equity_curve      : 포트폴리오 가치 시계열
        portfolio_value   : 현재 포트폴리오 총 가치
        positions         : {ticker: dollar_amount}
        weights           : {ticker: weight}
        returns_matrix    : DataFrame(날짜 × 종목 수익률)
        asset_type_map    : {ticker: asset_type_key}
        current_leverage  : 현재 레버리지
        """

        # ── VaR ──
        var_all = self.var_calc.compute_all(
            portfolio_returns, portfolio_value, weights, returns_matrix
        )
        var_dicts = {
            method: [r.to_dict() for r in results]
            for method, results in var_all.items()
        }
        # 95% VaR 대표값
        var_95 = var_all["historical"][0] if var_all["historical"] else None

        # ── MDD ──
        mdd_result = self.mdd_track.update(equity_curve)

        # ── 스트레스 테스트 ──
        stress_results: Dict[str, dict] = {}
        if positions and asset_type_map:
            for name, res in self.stress.run_all(
                positions, asset_type_map, portfolio_value
            ).items():
                stress_results[name] = res.to_dict()

        # ── 상관관계 ──
        corr_result: dict = {}
        if returns_matrix is not None and len(returns_matrix.columns) >= 2:
            corr_result = self.corr.analyze(returns_matrix, weights).to_dict()

        # ── 레버리지 ──
        lev_decision = self.leverage.compute(
            current_leverage=current_leverage,
            var_result=var_95,
            mdd_result=mdd_result,
            portfolio_returns=portfolio_returns,
        )

        # ── 요약 ──
        summary = {
            "portfolio_value": float(portfolio_value),
            "var_95_hist": float(var_95.var_1d) if var_95 else 0.0,
            "cvar_95_hist": float(var_95.cvar_1d) if var_95 else 0.0,
            "current_drawdown": float(mdd_result.current_drawdown),
            "max_drawdown": float(mdd_result.max_drawdown),
            "mdd_alert": mdd_result.alert_level,
            "recommended_leverage": float(lev_decision.recommended_leverage),
            "leverage_should_reduce": bool(lev_decision.should_reduce),
            "avg_correlation": float(corr_result.get("avg_correlation", 0.0)),
            "concentration_risk": bool(corr_result.get("concentration_risk", False)),
        }

        logger.info(
            f"[PortfolioRisk] VaR95={summary['var_95_hist']:.3%} | "
            f"MDD={summary['current_drawdown']:.3%} ({summary['mdd_alert']}) | "
            f"Leverage 권고={summary['recommended_leverage']:.2f}x"
        )

        return PortfolioRiskReport(
            var_results=var_dicts,
            mdd=mdd_result.to_dict(),
            stress_tests=stress_results,
            correlation=corr_result,
            leverage=lev_decision.to_dict(),
            summary=summary,
        )


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────
def _demo_cli():
    import argparse

    parser = argparse.ArgumentParser(description="PortfolioRiskManager 데모 CLI")
    parser.add_argument("--n-assets",  type=int,   default=5)
    parser.add_argument("--n-days",    type=int,   default=504)
    parser.add_argument("--pv",        type=float, default=10_000_000, help="포트폴리오 가치 ($)")
    parser.add_argument("--leverage",  type=float, default=1.2)
    parser.add_argument("--seed",      type=int,   default=42)
    args = parser.parse_args()

    rng     = np.random.default_rng(args.seed)
    n, d    = args.n_assets, args.n_days
    tickers = [f"ASSET_{i}" for i in range(n)]

    # 가상 수익률 행렬 (상관관계 포함)
    corr_base   = np.full((n, n), 0.4)
    np.fill_diagonal(corr_base, 1.0)
    L           = np.linalg.cholesky(corr_base)
    raw         = rng.normal(4e-4, 0.012, (d, n))
    corr_rets   = raw @ L.T
    ret_df      = pd.DataFrame(corr_rets, columns=tickers,
                               index=pd.bdate_range("2022-01-01", periods=d))

    port_ret    = ret_df.mean(axis=1)
    equity      = (1_000_000 * (1 + port_ret).cumprod()).rename("equity")
    weights     = {t: 1.0 / n for t in tickers}
    positions   = {t: args.pv / n for t in tickers}
    asset_types = {t: "equity_us" for t in tickers}

    mgr    = PortfolioRiskManager()
    report = mgr.run_full_report(
        portfolio_returns=port_ret,
        equity_curve=equity,
        portfolio_value=args.pv,
        positions=positions,
        weights=weights,
        returns_matrix=ret_df,
        asset_type_map=asset_types,
        current_leverage=args.leverage,
    )

    print("\n" + "=" * 60)
    print("  PortfolioRiskManager 전체 리포트  (요약)")
    print("=" * 60)
    print(json.dumps(report.summary, cls=NumpyEncoder, ensure_ascii=False, indent=2))
    print("=" * 60)
    print("\n[VaR 상세 - Historical 95%]")
    print(json.dumps(report.var_results["historical"][0], cls=NumpyEncoder,
                     ensure_ascii=False, indent=2))
    print("\n[스트레스 테스트 - 2008 금융위기]")
    if report.stress_tests:
        st = report.stress_tests.get("2008_financial_crisis", {})
        print(json.dumps({k: v for k, v in st.items() if k != "details"},
                         cls=NumpyEncoder, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    _demo_cli()
