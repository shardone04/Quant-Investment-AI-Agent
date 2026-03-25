from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import logging
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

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
class ReturnMetrics:
    total_return: float = 0.0
    annualized_return: float = 0.0
    annualized_volatility: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0
    omega_ratio: float = 0.0
    information_ratio: float = 0.0


@dataclass
class DrawdownMetrics:
    max_drawdown: float = 0.0
    max_drawdown_start: Optional[pd.Timestamp] = None
    max_drawdown_end: Optional[pd.Timestamp] = None
    max_drawdown_recovery: Optional[pd.Timestamp] = None
    avg_drawdown: float = 0.0
    max_drawdown_duration_days: int = 0
    recovery_duration_days: int = 0
    ulcer_index: float = 0.0


@dataclass
class TradeMetrics:
    num_trades: int = 0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    win_loss_ratio: float = 0.0
    avg_holding_days: float = 0.0
    largest_win: float = 0.0
    largest_loss: float = 0.0
    expectancy: float = 0.0
    avg_trade_pnl: float = 0.0
    total_commission: float = 0.0
    total_slippage: float = 0.0


@dataclass
class BenchmarkMetrics:
    alpha: float = 0.0
    beta: float = 0.0
    correlation: float = 0.0
    tracking_error: float = 0.0
    information_ratio: float = 0.0
    up_capture: float = 0.0
    down_capture: float = 0.0
    benchmark_return: float = 0.0


@dataclass
class PerformanceReport:
    strategy_name: str = ""
    start_date: str = ""
    end_date: str = ""
    num_bars: int = 0
    initial_capital: float = 0.0
    final_value: float = 0.0
    returns: ReturnMetrics = field(default_factory=ReturnMetrics)
    drawdown: DrawdownMetrics = field(default_factory=DrawdownMetrics)
    trades: TradeMetrics = field(default_factory=TradeMetrics)
    benchmark: Optional[BenchmarkMetrics] = None
    rolling_sharpe: Optional[pd.Series] = None
    monthly_returns: Optional[pd.DataFrame] = None
    annual_returns: Optional[pd.Series] = None
    strategy_contribution: Optional[pd.DataFrame] = None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "strategy_name": self.strategy_name,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "num_bars": self.num_bars,
            "initial_capital": self.initial_capital,
            "final_value": self.final_value,
            "returns": self.returns.__dict__,
            "drawdown": {
                k: str(v) if isinstance(v, pd.Timestamp) else v
                for k, v in self.drawdown.__dict__.items()
            },
            "trades": self.trades.__dict__,
        }
        if self.benchmark:
            d["benchmark"] = self.benchmark.__dict__
        if self.rolling_sharpe is not None:
            d["rolling_sharpe"] = {str(k): v for k, v in self.rolling_sharpe.items()}
        if self.monthly_returns is not None:
            d["monthly_returns"] = self.monthly_returns.to_dict()
        if self.annual_returns is not None:
            d["annual_returns"] = {str(k): v for k, v in self.annual_returns.items()}
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), cls=NumpyEncoder, indent=2)


# ─────────────────────────────────────────
# Core computation helpers
# ─────────────────────────────────────────
def _to_returns(equity: pd.Series) -> pd.Series:
    """Equity curve → simple daily returns, drop NaN."""
    return equity.pct_change().dropna()


def _annualisation_factor(freq: str = "1D") -> float:
    mapping = {
        "1D": 252.0, "D": 252.0,
        "1W": 52.0,  "W": 52.0,
        "1M": 12.0,  "M": 12.0,
        "1H": 252 * 6.5, "H": 252 * 6.5,
    }
    return mapping.get(freq, 252.0)


def compute_sharpe(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    freq: str = "1D",
) -> float:
    ann = _annualisation_factor(freq)
    excess = returns - risk_free_rate / ann
    std = excess.std()
    if std == 0 or np.isnan(std):
        return 0.0
    return float(excess.mean() / std * np.sqrt(ann))


def compute_sortino(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    freq: str = "1D",
) -> float:
    ann = _annualisation_factor(freq)
    excess = returns - risk_free_rate / ann
    downside = excess[excess < 0]
    downside_std = downside.std()
    if downside_std == 0 or np.isnan(downside_std) or len(downside) == 0:
        return 0.0
    return float(excess.mean() / downside_std * np.sqrt(ann))


def compute_calmar(
    returns: pd.Series,
    freq: str = "1D",
) -> float:
    ann = _annualisation_factor(freq)
    ann_ret = (1 + returns).prod() ** (ann / len(returns)) - 1
    equity = (1 + returns).cumprod()
    dd = _max_drawdown_value(equity)
    if abs(dd) < 1e-9:
        return 0.0
    return float(ann_ret / abs(dd))


def compute_omega(
    returns: pd.Series,
    threshold: float = 0.0,
) -> float:
    excess = returns - threshold
    gains = excess[excess > 0].sum()
    losses = abs(excess[excess < 0].sum())
    if losses == 0:
        return float("inf")
    return float(gains / losses)


def _max_drawdown_value(equity: pd.Series) -> float:
    roll_max = equity.cummax()
    dd = (equity - roll_max) / roll_max
    return float(dd.min())


def compute_drawdown_series(equity: pd.Series) -> pd.Series:
    roll_max = equity.cummax()
    return (equity - roll_max) / roll_max


def compute_ulcer_index(equity: pd.Series) -> float:
    dd = compute_drawdown_series(equity)
    return float(np.sqrt((dd ** 2).mean()))


# ─────────────────────────────────────────
# Drawdown full analysis
# ─────────────────────────────────────────
def analyse_drawdowns(equity: pd.Series) -> DrawdownMetrics:
    dd_series = compute_drawdown_series(equity)
    mdd = float(dd_series.min())

    if mdd == 0.0:
        return DrawdownMetrics(max_drawdown=0.0, ulcer_index=0.0)

    # Locate worst drawdown period
    end_idx = dd_series.idxmin()
    peak_series = equity.loc[:end_idx]
    start_idx = peak_series.idxmax()

    # Recovery: first bar after end_idx where equity >= peak
    peak_val = equity[start_idx]
    after_trough = equity.loc[end_idx:]
    recovered = after_trough[after_trough >= peak_val]
    recovery_idx = recovered.index[0] if len(recovered) > 0 else None

    # Duration helpers
    def _days(a: Optional[pd.Timestamp], b: Optional[pd.Timestamp]) -> int:
        if a is None or b is None:
            return 0
        delta = b - a
        return int(getattr(delta, "days", 0))

    avg_dd = float(dd_series[dd_series < 0].mean()) if (dd_series < 0).any() else 0.0
    ulcer = compute_ulcer_index(equity)

    return DrawdownMetrics(
        max_drawdown=mdd,
        max_drawdown_start=start_idx,
        max_drawdown_end=end_idx,
        max_drawdown_recovery=recovery_idx,
        avg_drawdown=avg_dd,
        max_drawdown_duration_days=_days(start_idx, end_idx),
        recovery_duration_days=_days(end_idx, recovery_idx),
        ulcer_index=ulcer,
    )


# ─────────────────────────────────────────
# Rolling performance
# ─────────────────────────────────────────
def rolling_sharpe(
    returns: pd.Series,
    window: int = 252,
    risk_free_rate: float = 0.0,
    freq: str = "1D",
) -> pd.Series:
    ann = _annualisation_factor(freq)
    excess = returns - risk_free_rate / ann

    roll_mean = excess.rolling(window).mean()
    roll_std = excess.rolling(window).std()
    rs = roll_mean / roll_std * np.sqrt(ann)
    rs.name = f"rolling_sharpe_{window}d"
    return rs.dropna()


def rolling_returns(
    equity: pd.Series,
    window: int = 252,
) -> pd.Series:
    return equity.pct_change(window).dropna()


def rolling_volatility(
    returns: pd.Series,
    window: int = 63,
    freq: str = "1D",
) -> pd.Series:
    ann = _annualisation_factor(freq)
    return returns.rolling(window).std() * np.sqrt(ann)


# ─────────────────────────────────────────
# Benchmark analysis
# ─────────────────────────────────────────
def analyse_benchmark(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
    risk_free_rate: float = 0.0,
    freq: str = "1D",
) -> BenchmarkMetrics:
    ann = _annualisation_factor(freq)

    # Align
    strat, bench = strategy_returns.align(benchmark_returns, join="inner")
    if len(strat) < 2:
        return BenchmarkMetrics()

    # Beta / Alpha via OLS
    cov_matrix = np.cov(strat.values, bench.values)
    bench_var = cov_matrix[1, 1]
    beta = float(cov_matrix[0, 1] / bench_var) if bench_var > 1e-12 else 0.0

    ann_strat = (1 + strat).prod() ** (ann / len(strat)) - 1
    ann_bench = (1 + bench).prod() ** (ann / len(bench)) - 1
    rf = risk_free_rate
    alpha = float(ann_strat - rf - beta * (ann_bench - rf))

    # Tracking error & IR
    active = strat - bench
    te = float(active.std() * np.sqrt(ann))
    ir = float(active.mean() / active.std() * np.sqrt(ann)) if active.std() > 0 else 0.0

    # Correlation
    corr = float(strat.corr(bench))

    # Up/Down capture
    up_mask = bench > 0
    down_mask = bench < 0
    up_capture = (
        float((1 + strat[up_mask]).prod() ** (ann / up_mask.sum()) - 1) /
        float((1 + bench[up_mask]).prod() ** (ann / up_mask.sum()) - 1)
        if up_mask.sum() > 0 and (1 + bench[up_mask]).prod() != 1 else 0.0
    )
    down_capture = (
        float((1 + strat[down_mask]).prod() ** (ann / down_mask.sum()) - 1) /
        float((1 + bench[down_mask]).prod() ** (ann / down_mask.sum()) - 1)
        if down_mask.sum() > 0 and (1 + bench[down_mask]).prod() != 1 else 0.0
    )

    return BenchmarkMetrics(
        alpha=alpha,
        beta=beta,
        correlation=corr,
        tracking_error=te,
        information_ratio=ir,
        up_capture=up_capture,
        down_capture=down_capture,
        benchmark_return=float(ann_bench),
    )


# ─────────────────────────────────────────
# Monthly / Annual return heatmap data
# ─────────────────────────────────────────
def monthly_returns_table(equity: pd.Series) -> pd.DataFrame:
    """
    Returns DataFrame(index=year, columns=month 1-12 + 'Annual').
    Values are percentage returns.
    """
    monthly = equity.resample("ME").last().pct_change().dropna()
    df = monthly.to_frame("ret")
    df["year"] = df.index.year
    df["month"] = df.index.month

    pivot = df.pivot_table(values="ret", index="year", columns="month", aggfunc="sum")
    pivot.columns = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ][:len(pivot.columns)]

    # Fill full month grid
    all_months = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    for m in all_months:
        if m not in pivot.columns:
            pivot[m] = np.nan
    pivot = pivot[all_months]

    # Annual column — align by year index
    annual = equity.resample("YE").last().pct_change().dropna()
    annual.index = annual.index.year
    pivot["Annual"] = pivot.index.map(lambda y: annual.get(y, np.nan))

    return (pivot * 100).round(2)


def annual_returns(equity: pd.Series) -> pd.Series:
    return equity.resample("YE").last().pct_change().dropna() * 100


# ─────────────────────────────────────────
# Trade analysis
# ─────────────────────────────────────────
def analyse_trades(trades_df: pd.DataFrame) -> TradeMetrics:
    if trades_df is None or len(trades_df) == 0:
        return TradeMetrics()

    pnl = trades_df["pnl"].values
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]

    win_rate = len(wins) / len(pnl) if len(pnl) > 0 else 0.0
    avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
    avg_loss = float(losses.mean()) if len(losses) > 0 else 0.0
    profit_factor = (
        float(wins.sum() / abs(losses.sum()))
        if len(losses) > 0 and abs(losses.sum()) > 0
        else float("inf")
    )
    win_loss_ratio = float(abs(avg_win / avg_loss)) if avg_loss != 0 else float("inf")
    expectancy = win_rate * avg_win + (1 - win_rate) * avg_loss

    # Holding period
    avg_holding = 0.0
    if "timestamp" in trades_df.columns and len(trades_df) >= 2:
        try:
            ts = pd.to_datetime(trades_df["timestamp"])
            avg_holding = float((ts.max() - ts.min()).days / max(len(ts) // 2, 1))
        except Exception:
            pass  # avg_holding is optional; timestamp parsing errors are non-fatal

    total_commission = float(trades_df["commission"].sum()) if "commission" in trades_df.columns else 0.0
    total_slippage = float(trades_df["slippage"].sum()) if "slippage" in trades_df.columns else 0.0

    return TradeMetrics(
        num_trades=len(trades_df),
        win_rate=float(win_rate),
        profit_factor=profit_factor,
        avg_win=avg_win,
        avg_loss=avg_loss,
        win_loss_ratio=win_loss_ratio,
        avg_holding_days=avg_holding,
        largest_win=float(wins.max()) if len(wins) > 0 else 0.0,
        largest_loss=float(losses.min()) if len(losses) > 0 else 0.0,
        expectancy=float(expectancy),
        avg_trade_pnl=float(pnl.mean()),
        total_commission=total_commission,
        total_slippage=total_slippage,
    )


# ─────────────────────────────────────────
# Strategy contribution (multi-strategy)
# ─────────────────────────────────────────
def strategy_contribution(
    strategy_equities: Dict[str, pd.Series],
    weights: Optional[Dict[str, float]] = None,
) -> pd.DataFrame:
    """
    Given per-strategy equity curves, compute contribution metrics.
    Returns DataFrame with columns: strategy, total_return, sharpe, weight, contribution.
    """
    rows = []
    for name, eq in strategy_equities.items():
        if len(eq) < 2:
            continue
        rets = _to_returns(eq)
        total_ret = float(eq.iloc[-1] / eq.iloc[0] - 1)
        sharpe = compute_sharpe(rets)
        weight = (weights or {}).get(name, 1.0 / len(strategy_equities))
        rows.append(
            {
                "strategy": name,
                "total_return_pct": round(total_ret * 100, 2),
                "sharpe": round(sharpe, 3),
                "weight": round(weight, 4),
                "weighted_return_pct": round(total_ret * weight * 100, 2),
            }
        )
    df = pd.DataFrame(rows)
    if len(df) > 0:
        df["contribution_pct"] = (
            df["weighted_return_pct"] / df["weighted_return_pct"].abs().sum() * 100
        ).round(2)
    return df


# ─────────────────────────────────────────
# Main PerformanceAnalyser
# ─────────────────────────────────────────
class PerformanceAnalyser:
    """
    Comprehensive performance measurement for a single backtest result.

    Usage
    -----
    analyser = PerformanceAnalyser(freq="1D", risk_free_rate=0.05)
    report = analyser.analyse(
        equity_curve   = result["equity_curve"],
        trades_df      = result["trades"],
        strategy_name  = result["strategy"],
        benchmark      = spy_equity_curve,   # optional
    )
    print(report.to_json())
    """

    def __init__(
        self,
        freq: str = "1D",
        risk_free_rate: float = 0.0,
        rolling_sharpe_window: int = 252,
    ) -> None:
        self.freq = freq
        self.rfr = risk_free_rate
        self.rs_window = rolling_sharpe_window

    # ── main entry ───────────────────────────────────────────────────────────
    def analyse(
        self,
        equity_curve: pd.Series,
        trades_df: Optional[pd.DataFrame] = None,
        strategy_name: str = "Strategy",
        benchmark: Optional[pd.Series] = None,
        initial_capital: Optional[float] = None,
    ) -> PerformanceReport:

        equity = equity_curve.dropna().sort_index()
        if len(equity) < 2:
            logger.warning("Equity curve too short for analysis.")
            return PerformanceReport(strategy_name=strategy_name)

        returns = _to_returns(equity)
        ann = _annualisation_factor(self.freq)

        # ── Return metrics ──
        total_ret = float(equity.iloc[-1] / equity.iloc[0] - 1)
        n = len(returns)
        ann_ret = float((1 + total_ret) ** (ann / n) - 1) if n > 0 else 0.0
        ann_vol = float(returns.std() * np.sqrt(ann))

        ret_metrics = ReturnMetrics(
            total_return=round(total_ret * 100, 4),
            annualized_return=round(ann_ret * 100, 4),
            annualized_volatility=round(ann_vol * 100, 4),
            sharpe_ratio=round(compute_sharpe(returns, self.rfr, self.freq), 4),
            sortino_ratio=round(compute_sortino(returns, self.rfr, self.freq), 4),
            calmar_ratio=round(compute_calmar(returns, self.freq), 4),
            omega_ratio=round(compute_omega(returns), 4),
            information_ratio=0.0,  # filled by benchmark section if available
        )

        # ── Drawdown metrics ──
        dd_metrics = analyse_drawdowns(equity)

        # ── Trade metrics ──
        trade_metrics = analyse_trades(trades_df) if trades_df is not None else TradeMetrics()

        # ── Benchmark ──
        bench_metrics: Optional[BenchmarkMetrics] = None
        if benchmark is not None:
            bench_ret = _to_returns(benchmark.dropna().sort_index())
            bench_metrics = analyse_benchmark(returns, bench_ret, self.rfr, self.freq)
            ret_metrics.information_ratio = round(bench_metrics.information_ratio, 4)

        # ── Rolling sharpe ──
        rs = rolling_sharpe(returns, self.rs_window, self.rfr, self.freq)

        # ── Monthly / annual tables ──
        monthly = monthly_returns_table(equity)
        annual = annual_returns(equity)

        cap = initial_capital if initial_capital is not None else float(equity.iloc[0])

        return PerformanceReport(
            strategy_name=strategy_name,
            start_date=str(equity.index[0]),
            end_date=str(equity.index[-1]),
            num_bars=len(equity),
            initial_capital=cap,
            final_value=float(equity.iloc[-1]),
            returns=ret_metrics,
            drawdown=dd_metrics,
            trades=trade_metrics,
            benchmark=bench_metrics,
            rolling_sharpe=rs,
            monthly_returns=monthly,
            annual_returns=annual,
        )

    # ── convenience: compare multiple strategies ─────────────────────────────
    def compare(
        self,
        results: List[Dict[str, Any]],
        benchmark: Optional[pd.Series] = None,
    ) -> pd.DataFrame:
        """
        Accept list of engine result dicts, return comparison DataFrame.
        """
        rows = []
        for res in results:
            eq = res.get("equity_curve")
            if eq is None or len(eq) < 2:
                continue
            report = self.analyse(
                equity_curve=eq,
                trades_df=res.get("trades"),
                strategy_name=res.get("strategy", "?"),
                benchmark=benchmark,
                initial_capital=res.get("initial_capital"),
            )
            r = report.returns
            d = report.drawdown
            t = report.trades
            row: Dict[str, Any] = {
                "strategy": report.strategy_name,
                "total_return_%": r.total_return,
                "ann_return_%": r.annualized_return,
                "ann_vol_%": r.annualized_volatility,
                "sharpe": r.sharpe_ratio,
                "sortino": r.sortino_ratio,
                "calmar": r.calmar_ratio,
                "omega": r.omega_ratio,
                "max_dd_%": round(d.max_drawdown * 100, 2),
                "ulcer_index": round(d.ulcer_index, 4),
                "num_trades": t.num_trades,
                "win_rate_%": round(t.win_rate * 100, 2),
                "profit_factor": t.profit_factor,
                "expectancy": t.expectancy,
            }
            if report.benchmark:
                row["alpha_%"] = round(report.benchmark.alpha * 100, 3)
                row["beta"] = round(report.benchmark.beta, 3)
                row["ir"] = round(report.benchmark.information_ratio, 3)
                row["tracking_err_%"] = round(report.benchmark.tracking_error * 100, 3)
            rows.append(row)

        return pd.DataFrame(rows).set_index("strategy") if rows else pd.DataFrame()

    # ── print summary ─────────────────────────────────────────────────────────
    @staticmethod
    def print_summary(report: PerformanceReport) -> str:
        r = report.returns
        d = report.drawdown
        t = report.trades
        lines = [
            "=" * 62,
            f"  PERFORMANCE REPORT — {report.strategy_name}",
            "=" * 62,
            f"  Period       : {report.start_date}  →  {report.end_date}",
            f"  Bars         : {report.num_bars}",
            f"  Capital      : ${report.initial_capital:>12,.0f}",
            f"  Final Value  : ${report.final_value:>12,.0f}",
            "-" * 62,
            "  RETURNS",
            f"    Total Return      : {r.total_return:>9.2f}%",
            f"    Annualised Return : {r.annualized_return:>9.2f}%",
            f"    Annualised Vol    : {r.annualized_volatility:>9.2f}%",
            f"    Sharpe Ratio      : {r.sharpe_ratio:>9.4f}",
            f"    Sortino Ratio     : {r.sortino_ratio:>9.4f}",
            f"    Calmar Ratio      : {r.calmar_ratio:>9.4f}",
            f"    Omega Ratio       : {r.omega_ratio:>9.4f}",
            "-" * 62,
            "  DRAWDOWN",
            f"    Max Drawdown      : {d.max_drawdown * 100:>9.2f}%",
            f"    Avg Drawdown      : {d.avg_drawdown * 100:>9.2f}%",
            f"    Max DD Duration   : {d.max_drawdown_duration_days:>9} days",
            f"    Recovery Duration : {d.recovery_duration_days:>9} days",
            f"    Ulcer Index       : {d.ulcer_index:>9.4f}",
            f"    DD Start          : {d.max_drawdown_start}",
            f"    DD End            : {d.max_drawdown_end}",
            f"    DD Recovery       : {d.max_drawdown_recovery}",
            "-" * 62,
            "  TRADES",
            f"    Num Trades        : {t.num_trades:>9}",
            f"    Win Rate          : {t.win_rate * 100:>9.2f}%",
            f"    Profit Factor     : {t.profit_factor:>9.4f}",
            f"    Avg Win           : ${t.avg_win:>10,.2f}",
            f"    Avg Loss          : ${t.avg_loss:>10,.2f}",
            f"    Win/Loss Ratio    : {t.win_loss_ratio:>9.4f}",
            f"    Expectancy        : ${t.expectancy:>10,.2f}",
            f"    Avg Holding (d)   : {t.avg_holding_days:>9.1f}",
            f"    Total Commission  : ${t.total_commission:>10,.2f}",
            f"    Total Slippage    : ${t.total_slippage:>10,.2f}",
        ]
        if report.benchmark:
            b = report.benchmark
            lines += [
                "-" * 62,
                "  BENCHMARK",
                f"    Alpha             : {b.alpha * 100:>9.3f}%",
                f"    Beta              : {b.beta:>9.4f}",
                f"    Correlation       : {b.correlation:>9.4f}",
                f"    Tracking Error    : {b.tracking_error * 100:>9.3f}%",
                f"    Information Ratio : {b.information_ratio:>9.4f}",
                f"    Up Capture        : {b.up_capture * 100:>9.2f}%",
                f"    Down Capture      : {b.down_capture * 100:>9.2f}%",
            ]
        if report.annual_returns is not None and len(report.annual_returns) > 0:
            lines += ["-" * 62, "  ANNUAL RETURNS"]
            for yr, ret in report.annual_returns.items():
                lines.append(f"    {str(yr)[:4]}              : {ret:>9.2f}%")
        lines.append("=" * 62)
        summary = "\n".join(lines)
        print(summary)
        return summary


# ─────────────────────────────────────────
# Smoke test
# ─────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # ── Import engine and run quick backtest ──
    from backtesting.engine import (
        BacktestEngine, SlippageModel, SimpleMovingAverageCrossStrategy,
    )

    rng = np.random.default_rng(0)
    dates = pd.date_range("2018-01-01", "2023-12-31", freq="B")
    symbols = ["AAPL", "MSFT"]
    rows = []
    for sym in symbols:
        price = 100.0
        for d in dates:
            ret = rng.normal(0.0004, 0.016)
            price = max(price * (1 + ret), 1)
            rows.append({
                "timestamp": d, "symbol": sym,
                "open": price, "high": price * 1.005, "low": price * 0.995,
                "close": price, "volume": float(rng.integers(500_000, 5_000_000)),
            })

    df = pd.DataFrame(rows)

    engine = BacktestEngine(
        initial_capital=1_000_000,
        slippage_model=SlippageModel.SQRT_IMPACT,
        commission_params={"commission_rate": 0.0005},
    )
    engine.load_data(df)
    result = engine.run(SimpleMovingAverageCrossStrategy(10, 30))

    # Benchmark: simple buy-and-hold AAPL
    bh_prices = df[df["symbol"] == "AAPL"].set_index("timestamp")["close"]
    bh_equity = bh_prices / bh_prices.iloc[0] * 1_000_000

    analyser = PerformanceAnalyser(freq="1D", risk_free_rate=0.04)
    report = analyser.analyse(
        equity_curve=result["equity_curve"],
        trades_df=result["trades"],
        strategy_name=result["strategy"],
        benchmark=bh_equity,
        initial_capital=result["initial_capital"],
    )

    PerformanceAnalyser.print_summary(report)

    print("\nMonthly Returns Table (last 3 years):")
    print(report.monthly_returns.tail(3).to_string())
