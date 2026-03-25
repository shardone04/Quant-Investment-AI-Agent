from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import logging
import itertools
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple, Type

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore", category=RuntimeWarning)


# ─────────────────────────────────────────
# NumpyEncoder (공통 모듈 사용)
# ─────────────────────────────────────────
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from utils.common import NumpyEncoder  # noqa: F401


# ─────────────────────────────────────────
# Result dataclasses
# ─────────────────────────────────────────
@dataclass
class WFOWindow:
    fold: int
    is_start: pd.Timestamp
    is_end: pd.Timestamp
    oos_start: pd.Timestamp
    oos_end: pd.Timestamp
    best_params: Dict[str, Any]
    is_score: float
    oos_score: float
    efficiency: float          # oos_score / is_score
    is_trades: int = 0
    oos_trades: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "fold": self.fold,
            "is_start": str(self.is_start),
            "is_end": str(self.is_end),
            "oos_start": str(self.oos_start),
            "oos_end": str(self.oos_end),
            "best_params": self.best_params,
            "is_score": round(self.is_score, 4),
            "oos_score": round(self.oos_score, 4),
            "efficiency": round(self.efficiency, 4),
            "is_trades": self.is_trades,
            "oos_trades": self.oos_trades,
        }


@dataclass
class WFOResult:
    windows: List[WFOWindow] = field(default_factory=list)
    combined_oos_equity: Optional[pd.Series] = None
    avg_efficiency: float = 0.0
    best_params_stability: Dict[str, Any] = field(default_factory=dict)
    degradation_ratio: float = 0.0   # avg oos / avg is

    def to_dict(self) -> Dict[str, Any]:
        return {
            "num_folds": len(self.windows),
            "avg_efficiency": round(self.avg_efficiency, 4),
            "degradation_ratio": round(self.degradation_ratio, 4),
            "best_params_stability": self.best_params_stability,
            "windows": [w.to_dict() for w in self.windows],
            "combined_oos_equity": (
                {str(k): v for k, v in self.combined_oos_equity.items()}
                if self.combined_oos_equity is not None else {}
            ),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), cls=NumpyEncoder, indent=2)


@dataclass
class MonteCarloResult:
    n_simulations: int = 1000
    original_sharpe: float = 0.0
    original_max_dd: float = 0.0
    original_total_return: float = 0.0
    sharpe_percentile: float = 0.0      # original rank in simulations
    sharpe_distribution: Optional[np.ndarray] = None
    max_dd_distribution: Optional[np.ndarray] = None
    total_return_distribution: Optional[np.ndarray] = None
    p_value: float = 0.0                # prob that result is due to chance
    confidence_intervals: Dict[str, Dict[str, float]] = field(default_factory=dict)
    is_robust: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_simulations": self.n_simulations,
            "original_sharpe": round(self.original_sharpe, 4),
            "original_max_dd": round(self.original_max_dd, 4),
            "original_total_return": round(self.original_total_return, 4),
            "sharpe_percentile": round(self.sharpe_percentile, 4),
            "p_value": round(self.p_value, 4),
            "is_robust": self.is_robust,
            "confidence_intervals": {
                k: {ck: round(cv, 4) for ck, cv in v.items()}
                for k, v in self.confidence_intervals.items()
            },
            "sharpe_distribution": (
                self.sharpe_distribution.tolist()
                if self.sharpe_distribution is not None else []
            ),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), cls=NumpyEncoder, indent=2)


@dataclass
class SensitivityResult:
    param_name: str
    param_values: List[Any]
    scores: List[float]
    best_value: Any
    best_score: float
    stability_score: float      # 1 - (std / mean of scores), higher = more stable
    gradient: List[float]       # derivative of score w.r.t. param

    def to_dict(self) -> Dict[str, Any]:
        return {
            "param_name": self.param_name,
            "param_values": self.param_values,
            "scores": [round(s, 4) for s in self.scores],
            "best_value": self.best_value,
            "best_score": round(self.best_score, 4),
            "stability_score": round(self.stability_score, 4),
            "gradient": [round(g, 6) for g in self.gradient],
        }


@dataclass
class CPCVResult:
    n_paths: int = 0
    n_combinations: int = 0
    backtest_overfitting_probability: float = 0.0   # PBO
    deflated_sharpe_ratio: float = 0.0              # DSR
    oos_sharpe_distribution: Optional[np.ndarray] = None
    is_sharpe_distribution: Optional[np.ndarray] = None
    median_oos_sharpe: float = 0.0
    pbo_interpretation: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_paths": self.n_paths,
            "n_combinations": self.n_combinations,
            "backtest_overfitting_probability": round(self.backtest_overfitting_probability, 4),
            "deflated_sharpe_ratio": round(self.deflated_sharpe_ratio, 4),
            "median_oos_sharpe": round(self.median_oos_sharpe, 4),
            "pbo_interpretation": self.pbo_interpretation,
            "oos_sharpe_distribution": (
                self.oos_sharpe_distribution.tolist()
                if self.oos_sharpe_distribution is not None else []
            ),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), cls=NumpyEncoder, indent=2)


# ─────────────────────────────────────────
# Scoring functions
# ─────────────────────────────────────────
def _sharpe_score(equity: pd.Series, rfr: float = 0.0) -> float:
    if equity is None or len(equity) < 10:
        return -999.0
    rets = equity.pct_change().dropna()
    std = rets.std()
    if std < 1e-10:
        return 0.0
    return float(rets.mean() / std * np.sqrt(252))


def _calmar_score(equity: pd.Series) -> float:
    if equity is None or len(equity) < 10:
        return -999.0
    rets = equity.pct_change().dropna()
    ann_ret = float((1 + rets).prod() ** (252 / len(rets)) - 1)
    roll_max = equity.cummax()
    dd = (equity - roll_max) / roll_max
    mdd = abs(dd.min())
    return float(ann_ret / mdd) if mdd > 1e-9 else 0.0


def _total_return_score(equity: pd.Series) -> float:
    if equity is None or len(equity) < 2:
        return -999.0
    return float(equity.iloc[-1] / equity.iloc[0] - 1)


SCORING_FUNCTIONS: Dict[str, Callable[[pd.Series], float]] = {
    "sharpe": _sharpe_score,
    "calmar": _calmar_score,
    "total_return": _total_return_score,
}


# ─────────────────────────────────────────
# Internal worker helpers (must be top-level for pickle)
# ─────────────────────────────────────────
def _run_single(
    engine_cls: type,
    engine_kwargs: Dict[str, Any],
    strategy_cls: type,
    strategy_kwargs: Dict[str, Any],
    data: pd.DataFrame,
    start_date: Optional[str],
    end_date: Optional[str],
) -> Optional[pd.Series]:
    """Run one backtest; return equity curve or None on failure."""
    try:
        engine = engine_cls(**engine_kwargs)
        engine._data = data
        symbols = data.index.get_level_values("symbol").unique().tolist()
        from backtesting.engine import UniverseManager
        engine._universe = UniverseManager(symbols)
        strategy = strategy_cls(**strategy_kwargs)
        result = engine.run(strategy, start_date, end_date)
        return result.get("equity_curve")
    except Exception as exc:
        logger.debug("Worker failed: %s", exc)
        return None


def _mc_single(shuffled_returns: np.ndarray) -> Tuple[float, float, float]:
    """Compute (sharpe, max_dd, total_return) for one shuffled return path."""
    eq = pd.Series(np.cumprod(1 + shuffled_returns))
    rets = pd.Series(shuffled_returns)
    std = rets.std()
    sharpe = float(rets.mean() / std * np.sqrt(252)) if std > 1e-10 else 0.0
    roll_max = eq.cummax()
    dd = (eq - roll_max) / roll_max
    max_dd = float(dd.min())
    total_ret = float(eq.iloc[-1] - 1)
    return sharpe, max_dd, total_ret


# ─────────────────────────────────────────
# StrategyOptimizer
# ─────────────────────────────────────────
class StrategyOptimizer:
    """
    Institutional-grade strategy optimization framework.

    Supports
    --------
    1. Walk-Forward Optimization (anchored & rolling)
    2. Monte Carlo robustness testing (return shuffle)
    3. Parameter sensitivity analysis
    4. Combinatorial Purged Cross-Validation (CPCV)
    """

    def __init__(
        self,
        engine_cls: type,
        strategy_cls: type,
        engine_kwargs: Optional[Dict[str, Any]] = None,
        scoring: str = "sharpe",
        max_workers: int = 4,
        random_seed: int = 42,
    ) -> None:
        self.engine_cls = engine_cls
        self.strategy_cls = strategy_cls
        self.engine_kwargs = engine_kwargs or {}
        self.scoring_fn: Callable[[pd.Series], float] = SCORING_FUNCTIONS.get(
            scoring, _sharpe_score
        )
        self.scoring_name = scoring
        self.max_workers = max_workers
        self.rng = np.random.default_rng(random_seed)

    # ─── data normalisation ──────────────────────────────────────────────────
    @staticmethod
    def _normalize_data(data: pd.DataFrame) -> pd.DataFrame:
        """Ensure MultiIndex (timestamp, symbol) regardless of input format."""
        if isinstance(data.index, pd.MultiIndex):
            names = list(data.index.names)
            if names != ["timestamp", "symbol"]:
                data = data.copy()
                data.index.names = ["timestamp", "symbol"]
            return data.sort_index()
        for ts_col in ("timestamp", "date", "Timestamp", "Date"):
            if ts_col in data.columns:
                data = data.rename(columns={ts_col: "timestamp"})
                break
        if "timestamp" not in data.columns:
            raise ValueError("DataFrame must have a 'timestamp' column.")
        if "symbol" not in data.columns:
            raise ValueError("DataFrame must have a 'symbol' column.")
        return data.set_index(["timestamp", "symbol"]).sort_index()

    # ─── parameter grid ──────────────────────────────────────────────────────
    @staticmethod
    def _expand_grid(param_grid: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
        keys = list(param_grid.keys())
        combos = list(itertools.product(*[param_grid[k] for k in keys]))
        return [{keys[i]: c[i] for i in range(len(keys))} for c in combos]

    # ─── single IS run ───────────────────────────────────────────────────────
    def _score_params(
        self,
        data: pd.DataFrame,
        params: Dict[str, Any],
        start_date: Optional[str],
        end_date: Optional[str],
    ) -> float:
        eq = _run_single(
            self.engine_cls, self.engine_kwargs,
            self.strategy_cls, params,
            data, start_date, end_date,
        )
        if eq is None or len(eq) < 10:
            return -999.0
        return self.scoring_fn(eq)

    # =========================================================================
    # 1. Walk-Forward Optimization
    # =========================================================================
    def walk_forward_optimize(
        self,
        data: pd.DataFrame,
        param_grid: Dict[str, List[Any]],
        n_splits: int = 5,
        oos_ratio: float = 0.2,
        anchored: bool = False,
        min_is_bars: int = 252,
    ) -> WFOResult:
        """
        Walk-Forward Optimization.

        Parameters
        ----------
        data        : full OHLCV DataFrame (MultiIndex timestamp/symbol)
        param_grid  : e.g. {"fast_period": [5,10,20], "slow_period": [20,40,60]}
        n_splits    : number of IS/OOS folds
        oos_ratio   : fraction of each window used as OOS
        anchored    : if True, IS start is always fixed (anchored WFO)
        min_is_bars : minimum bars in IS window
        """
        data = self._normalize_data(data)
        timestamps = data.index.get_level_values("timestamp").unique().sort_values()
        total = len(timestamps)
        window_size = total // (n_splits + int(n_splits * oos_ratio))
        oos_size = max(1, int(window_size * oos_ratio))
        is_size = window_size - oos_size

        if is_size < min_is_bars:
            logger.warning(
                "IS window (%d bars) < min_is_bars (%d). Consider reducing n_splits.",
                is_size, min_is_bars,
            )

        param_combos = self._expand_grid(param_grid)
        logger.info(
            "WFO: %d folds × %d param combos = %d fits",
            n_splits, len(param_combos), n_splits * len(param_combos),
        )

        windows: List[WFOWindow] = []
        combined_oos_pieces: List[pd.Series] = []

        for fold in range(n_splits):
            oos_end_idx = min(total - 1, is_size + (fold + 1) * oos_size)
            oos_start_idx = oos_end_idx - oos_size
            is_end_idx = oos_start_idx
            is_start_idx = 0 if anchored else max(0, is_end_idx - is_size)

            if is_end_idx <= is_start_idx or oos_end_idx <= oos_start_idx:
                continue

            is_start = timestamps[is_start_idx]
            is_end = timestamps[is_end_idx - 1]
            oos_start = timestamps[oos_start_idx]
            oos_end = timestamps[min(oos_end_idx, total - 1)]

            logger.info(
                "Fold %d/%d — IS: %s→%s | OOS: %s→%s",
                fold + 1, n_splits, is_start.date(), is_end.date(),
                oos_start.date(), oos_end.date(),
            )

            # IS optimization: find best params
            best_params, best_is_score = self._optimize_is(
                data, param_combos, str(is_start.date()), str(is_end.date())
            )

            # OOS evaluation with best params
            oos_eq = _run_single(
                self.engine_cls, self.engine_kwargs,
                self.strategy_cls, best_params,
                data, str(oos_start.date()), str(oos_end.date()),
            )
            oos_score = self.scoring_fn(oos_eq) if oos_eq is not None else -999.0
            efficiency = (oos_score / best_is_score) if abs(best_is_score) > 1e-9 else 0.0

            oos_trades = 0
            if oos_eq is not None:
                combined_oos_pieces.append(oos_eq)

            windows.append(
                WFOWindow(
                    fold=fold + 1,
                    is_start=is_start,
                    is_end=is_end,
                    oos_start=oos_start,
                    oos_end=oos_end,
                    best_params=best_params,
                    is_score=best_is_score,
                    oos_score=oos_score,
                    efficiency=efficiency,
                    oos_trades=oos_trades,
                )
            )

        # Stitch OOS equity curves
        combined_oos = _stitch_equity_curves(combined_oos_pieces)

        # Stability of best params across folds
        stability = _params_stability(windows)

        avg_eff = float(np.mean([w.efficiency for w in windows])) if windows else 0.0
        avg_is = float(np.mean([w.is_score for w in windows])) if windows else 0.0
        avg_oos = float(np.mean([w.oos_score for w in windows])) if windows else 0.0
        degradation = float(avg_oos / avg_is) if abs(avg_is) > 1e-9 else 0.0

        result = WFOResult(
            windows=windows,
            combined_oos_equity=combined_oos,
            avg_efficiency=avg_eff,
            best_params_stability=stability,
            degradation_ratio=degradation,
        )
        logger.info(
            "WFO complete. Avg efficiency=%.3f | Degradation=%.3f",
            avg_eff, degradation,
        )
        return result

    def _optimize_is(
        self,
        data: pd.DataFrame,
        param_combos: List[Dict[str, Any]],
        start: str,
        end: str,
    ) -> Tuple[Dict[str, Any], float]:
        """Parallel IS optimization over param grid."""
        best_params: Dict[str, Any] = param_combos[0]
        best_score = -float("inf")

        with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {
                executor.submit(
                    _run_single,
                    self.engine_cls, self.engine_kwargs,
                    self.strategy_cls, params,
                    data, start, end,
                ): params
                for params in param_combos
            }
            for future in as_completed(futures):
                params = futures[future]
                try:
                    eq = future.result()
                    score = self.scoring_fn(eq) if eq is not None else -999.0
                    if score > best_score:
                        best_score = score
                        best_params = params
                except Exception as exc:
                    logger.debug("IS fit failed: %s", exc)

        return best_params, best_score

    # =========================================================================
    # 2. Monte Carlo Robustness
    # =========================================================================
    def monte_carlo(
        self,
        equity: pd.Series,
        n_simulations: int = 1000,
        robustness_threshold: float = 0.05,
    ) -> MonteCarloResult:
        """
        Monte Carlo robustness via return shuffling.

        Null hypothesis: strategy performance is due to random luck.
        p-value = fraction of simulations with Sharpe >= original.
        """
        returns = equity.pct_change().dropna().values
        n = len(returns)

        orig_sharpe = _sharpe_score(equity)
        orig_max_dd = float(
            ((1 + pd.Series(returns)).cumprod() -
             (1 + pd.Series(returns)).cumprod().cummax()).min()
        )
        orig_total_ret = float(np.prod(1 + returns) - 1)

        sharpes = np.empty(n_simulations)
        max_dds = np.empty(n_simulations)
        total_rets = np.empty(n_simulations)

        for i in range(n_simulations):
            shuffled = self.rng.permutation(returns)
            s, d, r = _mc_single(shuffled)
            sharpes[i] = s
            max_dds[i] = d
            total_rets[i] = r

        p_value = float(np.mean(sharpes >= orig_sharpe))
        sharpe_pct = float(np.mean(sharpes <= orig_sharpe))

        ci = {
            "sharpe": {
                "p5": float(np.percentile(sharpes, 5)),
                "p25": float(np.percentile(sharpes, 25)),
                "median": float(np.median(sharpes)),
                "p75": float(np.percentile(sharpes, 75)),
                "p95": float(np.percentile(sharpes, 95)),
            },
            "max_drawdown": {
                "p5": float(np.percentile(max_dds, 5)),
                "p25": float(np.percentile(max_dds, 25)),
                "median": float(np.median(max_dds)),
                "p75": float(np.percentile(max_dds, 75)),
                "p95": float(np.percentile(max_dds, 95)),
            },
            "total_return": {
                "p5": float(np.percentile(total_rets, 5)),
                "p25": float(np.percentile(total_rets, 25)),
                "median": float(np.median(total_rets)),
                "p75": float(np.percentile(total_rets, 75)),
                "p95": float(np.percentile(total_rets, 95)),
            },
        }

        result = MonteCarloResult(
            n_simulations=n_simulations,
            original_sharpe=orig_sharpe,
            original_max_dd=orig_max_dd,
            original_total_return=orig_total_ret,
            sharpe_percentile=sharpe_pct,
            sharpe_distribution=sharpes,
            max_dd_distribution=max_dds,
            total_return_distribution=total_rets,
            p_value=p_value,
            confidence_intervals=ci,
            is_robust=p_value < robustness_threshold,
        )
        logger.info(
            "Monte Carlo: original Sharpe=%.3f | p-value=%.4f | robust=%s",
            orig_sharpe, p_value, result.is_robust,
        )
        return result

    # =========================================================================
    # 3. Parameter Sensitivity Analysis
    # =========================================================================
    def sensitivity_analysis(
        self,
        data: pd.DataFrame,
        param_grid: Dict[str, List[Any]],
        fixed_params: Optional[Dict[str, Any]] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> List[SensitivityResult]:
        """
        One-at-a-time (OAT) sensitivity analysis.
        For each parameter, vary it while holding others fixed at base values.
        """
        data = self._normalize_data(data)
        fixed = fixed_params or {}
        results: List[SensitivityResult] = []

        for param_name, values in param_grid.items():
            scores: List[float] = []
            for val in values:
                trial_params = {**fixed, param_name: val}
                score = self._score_params(data, trial_params, start_date, end_date)
                scores.append(score)

            valid = [(v, s) for v, s in zip(values, scores) if s > -999]
            if not valid:
                continue

            best_val, best_sc = max(valid, key=lambda x: x[1])
            sc_arr = np.array([s for _, s in valid])
            mean_sc = sc_arr.mean()
            std_sc = sc_arr.std()
            stability = float(1 - std_sc / abs(mean_sc)) if abs(mean_sc) > 1e-9 else 0.0
            stability = max(0.0, min(1.0, stability))

            # Gradient (finite difference)
            grad: List[float] = [0.0] * len(scores)
            for i in range(1, len(scores) - 1):
                if scores[i - 1] > -999 and scores[i + 1] > -999:
                    try:
                        dx = float(values[i + 1]) - float(values[i - 1])
                        grad[i] = (scores[i + 1] - scores[i - 1]) / dx if dx != 0 else 0.0
                    except (TypeError, ValueError):
                        grad[i] = 0.0

            results.append(
                SensitivityResult(
                    param_name=param_name,
                    param_values=list(values),
                    scores=scores,
                    best_value=best_val,
                    best_score=best_sc,
                    stability_score=stability,
                    gradient=grad,
                )
            )
            logger.info(
                "Sensitivity [%s]: best=%.4f @ %s | stability=%.3f",
                param_name, best_sc, best_val, stability,
            )

        return results

    # =========================================================================
    # 4. Combinatorial Purged Cross-Validation (CPCV)
    # =========================================================================
    def cpcv(
        self,
        data: pd.DataFrame,
        param_grid: Dict[str, List[Any]],
        n_splits: int = 6,
        n_test_splits: int = 2,
        purge_bars: int = 5,
        embargo_bars: int = 2,
        max_combinations: int = 50,
    ) -> CPCVResult:
        """
        Combinatorial Purged Cross-Validation (López de Prado 2018).

        For each C(n_splits, n_test_splits) combination of test folds:
        - Train on remaining folds (with purge + embargo gaps)
        - Evaluate on test folds
        - Compute PBO and Deflated Sharpe Ratio
        """
        data = self._normalize_data(data)
        timestamps = data.index.get_level_values("timestamp").unique().sort_values()
        total = len(timestamps)
        fold_size = total // n_splits

        # Create fold index ranges
        folds: List[Tuple[int, int]] = []
        for i in range(n_splits):
            start = i * fold_size
            end = start + fold_size if i < n_splits - 1 else total
            folds.append((start, end))

        # All combinations of test folds
        all_combos = list(itertools.combinations(range(n_splits), n_test_splits))
        if len(all_combos) > max_combinations:
            rng = np.random.default_rng(42)
            idx = rng.choice(len(all_combos), max_combinations, replace=False)
            all_combos = [all_combos[i] for i in sorted(idx)]

        param_combos = self._expand_grid(param_grid)
        is_sharpes: List[float] = []
        oos_sharpes: List[float] = []

        n_total = len(all_combos)
        logger.info("CPCV: %d combinations × %d params", n_total, len(param_combos))

        for combo_idx, test_fold_ids in enumerate(all_combos):
            test_fold_set = set(test_fold_ids)
            train_fold_ids = [i for i in range(n_splits) if i not in test_fold_set]

            # Build train date range with purge/embargo
            train_ranges: List[Tuple[pd.Timestamp, pd.Timestamp]] = []
            for fi in train_fold_ids:
                s, e = folds[fi]
                # Apply purge: skip bars adjacent to test folds
                purge_start = max(0, s - purge_bars)
                embargo_end = min(total - 1, e + embargo_bars)
                t_start = timestamps[purge_start]
                t_end = timestamps[min(embargo_end, total - 1)]
                train_ranges.append((t_start, t_end))

            # Build test date range
            test_start_idx = folds[min(test_fold_ids)][0]
            test_end_idx = folds[max(test_fold_ids)][1] - 1
            test_start = timestamps[test_start_idx]
            test_end = timestamps[min(test_end_idx, total - 1)]

            # IS: optimize on training folds (use first train range as proxy)
            if train_ranges:
                tr_start, tr_end = train_ranges[0]
                best_params, is_score = self._optimize_is(
                    data, param_combos,
                    str(tr_start.date()), str(tr_end.date()),
                )
            else:
                best_params = param_combos[0]
                is_score = -999.0

            # OOS: evaluate on test folds
            oos_eq = _run_single(
                self.engine_cls, self.engine_kwargs,
                self.strategy_cls, best_params,
                data, str(test_start.date()), str(test_end.date()),
            )
            oos_score = _sharpe_score(oos_eq) if oos_eq is not None else -999.0

            if is_score > -999 and oos_score > -999:
                is_sharpes.append(is_score)
                oos_sharpes.append(oos_score)

            logger.debug(
                "CPCV combo %d/%d — IS=%.3f OOS=%.3f",
                combo_idx + 1, n_total, is_score, oos_score,
            )

        if not oos_sharpes:
            return CPCVResult(n_paths=0, n_combinations=n_total)

        oos_arr = np.array(oos_sharpes)
        is_arr = np.array(is_sharpes)

        # PBO: probability that OOS median < IS median
        pbo = float(np.mean(oos_arr < np.median(is_arr)))

        # Deflated Sharpe Ratio (simplified Bailey et al. 2014)
        median_oos = float(np.median(oos_arr))
        std_oos = float(oos_arr.std())
        n_trials = len(param_combos)
        # Expected maximum Sharpe under multiple testing
        expected_max = (
            (1 - np.euler_gamma) * norm_ppf(1 - 1 / n_trials)
            + np.euler_gamma * norm_ppf(1 - 1 / (n_trials * np.e))
        ) if n_trials > 1 else 0.0
        dsr = (median_oos - expected_max) / std_oos if std_oos > 1e-9 else median_oos

        pbo_interp = (
            "Low overfit risk (PBO < 0.25)" if pbo < 0.25 else
            "Moderate overfit risk (PBO 0.25–0.50)" if pbo < 0.50 else
            "High overfit risk (PBO > 0.50)"
        )

        result = CPCVResult(
            n_paths=len(oos_sharpes),
            n_combinations=n_total,
            backtest_overfitting_probability=pbo,
            deflated_sharpe_ratio=float(dsr),
            oos_sharpe_distribution=oos_arr,
            is_sharpe_distribution=is_arr,
            median_oos_sharpe=median_oos,
            pbo_interpretation=pbo_interp,
        )
        logger.info(
            "CPCV complete. PBO=%.3f | DSR=%.3f | Median OOS Sharpe=%.3f",
            pbo, dsr, median_oos,
        )
        return result


# ─────────────────────────────────────────
# Utility helpers
# ─────────────────────────────────────────
def _stitch_equity_curves(pieces: List[pd.Series]) -> Optional[pd.Series]:
    """Chain OOS equity curves so they start where the previous ended."""
    if not pieces:
        return None
    normalized: List[pd.Series] = []
    base = 1.0
    for piece in pieces:
        if len(piece) == 0:
            continue
        p = piece / piece.iloc[0] * base
        base = float(p.iloc[-1])
        normalized.append(p)
    if not normalized:
        return None
    combined = pd.concat(normalized)
    combined = combined[~combined.index.duplicated(keep="last")]
    return combined.sort_index()


def _params_stability(windows: List[WFOWindow]) -> Dict[str, Any]:
    """Analyse how stable the best params are across WFO folds."""
    if not windows:
        return {}
    all_keys = set()
    for w in windows:
        all_keys.update(w.best_params.keys())

    stability: Dict[str, Any] = {}
    for key in all_keys:
        vals = [w.best_params.get(key) for w in windows if key in w.best_params]
        try:
            numeric = [float(v) for v in vals]
            stability[key] = {
                "values": vals,
                "mode": _mode(vals),
                "mean": round(float(np.mean(numeric)), 4),
                "std": round(float(np.std(numeric)), 4),
                "cv": round(float(np.std(numeric) / abs(np.mean(numeric))), 4)
                if abs(np.mean(numeric)) > 1e-9 else 0.0,
            }
        except (TypeError, ValueError):
            stability[key] = {"values": vals, "mode": _mode(vals)}
    return stability


def _mode(vals: list) -> Any:
    if not vals:
        return None
    counts: Dict[Any, int] = defaultdict(int)
    for v in vals:
        counts[v] += 1
    return max(counts, key=lambda k: counts[k])


def norm_ppf(p: float) -> float:
    """Approximation of normal percent-point function (no scipy needed)."""
    if p <= 0:
        return -float("inf")
    if p >= 1:
        return float("inf")
    # Rational approximation (Abramowitz & Stegun)
    c = [2.515517, 0.802853, 0.010328]
    d = [1.432788, 0.189269, 0.001308]
    if p < 0.5:
        t = np.sqrt(-2 * np.log(p))
        sign = -1
    else:
        t = np.sqrt(-2 * np.log(1 - p))
        sign = 1
    num = c[0] + c[1] * t + c[2] * t ** 2
    den = 1 + d[0] * t + d[1] * t ** 2 + d[2] * t ** 3
    return sign * (t - num / den)


# ─────────────────────────────────────────
# Summary printer
# ─────────────────────────────────────────
def print_optimization_summary(
    wfo: Optional[WFOResult] = None,
    mc: Optional[MonteCarloResult] = None,
    cpcv: Optional[CPCVResult] = None,
    sensitivity: Optional[List[SensitivityResult]] = None,
) -> None:
    sep = "=" * 62

    if wfo:
        print(sep)
        print("  WALK-FORWARD OPTIMIZATION")
        print(sep)
        print(f"  Folds           : {len(wfo.windows)}")
        print(f"  Avg Efficiency  : {wfo.avg_efficiency:.4f}")
        print(f"  Degradation     : {wfo.degradation_ratio:.4f}")
        print()
        print(f"  {'Fold':>4}  {'IS Score':>9}  {'OOS Score':>9}  {'Efficiency':>10}  Best Params")
        print("  " + "-" * 58)
        for w in wfo.windows:
            print(
                f"  {w.fold:>4}  {w.is_score:>9.4f}  {w.oos_score:>9.4f}"
                f"  {w.efficiency:>10.4f}  {w.best_params}"
            )
        print()
        print("  Parameter Stability:")
        for p, info in wfo.best_params_stability.items():
            mode = info.get("mode")
            cv = info.get("cv", "n/a")
            print(f"    {p}: mode={mode}  cv={cv}")

    if mc:
        print(sep)
        print("  MONTE CARLO ROBUSTNESS")
        print(sep)
        print(f"  Simulations     : {mc.n_simulations}")
        print(f"  Original Sharpe : {mc.original_sharpe:.4f}")
        print(f"  Sharpe Pct      : {mc.sharpe_percentile:.2%}")
        print(f"  p-value         : {mc.p_value:.4f}")
        print(f"  Robust          : {mc.is_robust}")
        ci = mc.confidence_intervals.get("sharpe", {})
        print(f"  Sharpe CI       : [{ci.get('p5', 0):.3f}, {ci.get('p95', 0):.3f}]")

    if cpcv:
        print(sep)
        print("  CPCV")
        print(sep)
        print(f"  Paths           : {cpcv.n_paths}")
        print(f"  Combinations    : {cpcv.n_combinations}")
        print(f"  PBO             : {cpcv.backtest_overfitting_probability:.4f}")
        print(f"  DSR             : {cpcv.deflated_sharpe_ratio:.4f}")
        print(f"  Median OOS Sharpe: {cpcv.median_oos_sharpe:.4f}")
        print(f"  Interpretation  : {cpcv.pbo_interpretation}")

    if sensitivity:
        print(sep)
        print("  PARAMETER SENSITIVITY")
        print(sep)
        print(f"  {'Parameter':20}  {'Best Val':>10}  {'Best Score':>10}  {'Stability':>10}")
        print("  " + "-" * 58)
        for s in sensitivity:
            print(
                f"  {s.param_name:20}  {str(s.best_value):>10}"
                f"  {s.best_score:>10.4f}  {s.stability_score:>10.4f}"
            )
    print(sep)


# ─────────────────────────────────────────
# Smoke test
# ─────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    from backtesting.engine import (
        BacktestEngine, SlippageModel, SimpleMovingAverageCrossStrategy,
    )

    # Synthetic data
    rng = np.random.default_rng(7)
    dates = pd.date_range("2017-01-01", "2023-12-31", freq="B")
    rows = []
    for sym in ["AAPL", "MSFT"]:
        price = 100.0
        for d in dates:
            ret = rng.normal(0.0004, 0.015)
            price = max(price * (1 + ret), 1)
            rows.append({
                "timestamp": d, "symbol": sym,
                "open": price, "high": price * 1.005, "low": price * 0.995,
                "close": price, "volume": float(rng.integers(500_000, 5_000_000)),
            })
    df = pd.DataFrame(rows)

    engine_kwargs = {
        "initial_capital": 500_000,
        "slippage_model": SlippageModel.SQRT_IMPACT,
        "commission_params": {"commission_rate": 0.0005},
    }
    param_grid = {
        "fast_period": [5, 10, 15],
        "slow_period": [20, 30, 40],
    }

    optimizer = StrategyOptimizer(
        engine_cls=BacktestEngine,
        strategy_cls=SimpleMovingAverageCrossStrategy,
        engine_kwargs=engine_kwargs,
        scoring="sharpe",
        max_workers=2,
    )

    # ── WFO
    print("\nRunning Walk-Forward Optimization (3 folds)...")
    wfo_result = optimizer.walk_forward_optimize(df, param_grid, n_splits=3, oos_ratio=0.25)

    # ── Monte Carlo (on combined OOS equity)
    mc_result = None
    if wfo_result.combined_oos_equity is not None and len(wfo_result.combined_oos_equity) > 20:
        print("\nRunning Monte Carlo (200 simulations)...")
        mc_result = optimizer.monte_carlo(wfo_result.combined_oos_equity, n_simulations=200)

    # ── Sensitivity
    print("\nRunning Sensitivity Analysis...")
    sens_result = optimizer.sensitivity_analysis(
        df, param_grid,
        start_date="2021-01-01", end_date="2023-12-31",
    )

    print_optimization_summary(
        wfo=wfo_result,
        mc=mc_result,
        sensitivity=sens_result,
    )

    # JSON round-trip
    j = wfo_result.to_json()
    assert json.loads(j)["num_folds"] == len(wfo_result.windows)
    print("\nJSON serialisation: OK")
