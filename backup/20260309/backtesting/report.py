from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import logging
import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────
# NumpyEncoder
# ─────────────────────────────────────────
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (pd.Timestamp, datetime)):
            return str(obj)
        if isinstance(obj, pd.Series):
            return obj.tolist()
        if isinstance(obj, pd.DataFrame):
            return obj.to_dict(orient="records")
        return super().default(obj)


# ─────────────────────────────────────────
# Report data container
# ─────────────────────────────────────────
@dataclass
class BacktestReportData:
    strategy_name: str = "Strategy"
    generated_at: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    # core results
    engine_result: Dict[str, Any] = field(default_factory=dict)
    performance_report: Optional[Any] = None          # PerformanceReport
    wfo_result: Optional[Any] = None                  # WFOResult
    mc_result: Optional[Any] = None                   # MonteCarloResult
    cpcv_result: Optional[Any] = None                 # CPCVResult
    sensitivity_results: Optional[List[Any]] = None   # List[SensitivityResult]
    benchmark_equity: Optional[pd.Series] = None
    benchmark_name: str = "Benchmark"
    strategy_equities: Optional[Dict[str, pd.Series]] = None  # multi-strategy


# ─────────────────────────────────────────
# Text / JSON report
# ─────────────────────────────────────────
class TextReporter:
    """Plain-text + JSON summary output."""

    @staticmethod
    def summary(data: BacktestReportData) -> str:
        lines: List[str] = []
        pr = data.performance_report
        sep = "=" * 70

        lines += [
            sep,
            f"  BACKTEST REPORT  —  {data.strategy_name}",
            f"  Generated : {data.generated_at}",
            sep,
        ]

        if pr is not None:
            r, d, t = pr.returns, pr.drawdown, pr.trades
            lines += [
                "  ── PERFORMANCE SUMMARY ──────────────────────────────────────────",
                f"  Period            : {pr.start_date}  →  {pr.end_date}",
                f"  Bars              : {pr.num_bars}",
                f"  Initial Capital   : ${pr.initial_capital:>14,.0f}",
                f"  Final Value       : ${pr.final_value:>14,.0f}",
                f"  Total Return      : {r.total_return:>10.2f}%",
                f"  Ann. Return       : {r.annualized_return:>10.2f}%",
                f"  Ann. Volatility   : {r.annualized_volatility:>10.2f}%",
                f"  Sharpe Ratio      : {r.sharpe_ratio:>10.4f}",
                f"  Sortino Ratio     : {r.sortino_ratio:>10.4f}",
                f"  Calmar Ratio      : {r.calmar_ratio:>10.4f}",
                f"  Omega Ratio       : {r.omega_ratio:>10.4f}",
                "  ── DRAWDOWN ─────────────────────────────────────────────────────",
                f"  Max Drawdown      : {d.max_drawdown * 100:>10.2f}%",
                f"  Ulcer Index       : {d.ulcer_index:>10.4f}",
                f"  Max DD Duration   : {d.max_drawdown_duration_days:>10} days",
                f"  Recovery Duration : {d.recovery_duration_days:>10} days",
                "  ── TRADES ───────────────────────────────────────────────────────",
                f"  Num Trades        : {t.num_trades:>10}",
                f"  Win Rate          : {t.win_rate * 100:>10.2f}%",
                f"  Profit Factor     : {t.profit_factor:>10.4f}",
                f"  Expectancy        : ${t.expectancy:>13,.2f}",
                f"  Total Commission  : ${t.total_commission:>13,.2f}",
                f"  Total Slippage    : ${t.total_slippage:>13,.2f}",
            ]
            if pr.benchmark:
                b = pr.benchmark
                lines += [
                    "  ── BENCHMARK ────────────────────────────────────────────────────",
                    f"  Alpha             : {b.alpha * 100:>10.3f}%",
                    f"  Beta              : {b.beta:>10.4f}",
                    f"  Information Ratio : {b.information_ratio:>10.4f}",
                    f"  Tracking Error    : {b.tracking_error * 100:>10.3f}%",
                    f"  Up Capture        : {b.up_capture * 100:>10.2f}%",
                    f"  Down Capture      : {b.down_capture * 100:>10.2f}%",
                ]
            if pr.annual_returns is not None and len(pr.annual_returns) > 0:
                lines += ["  ── ANNUAL RETURNS ───────────────────────────────────────────────"]
                for yr, ret in pr.annual_returns.items():
                    lines.append(f"    {str(yr)[:4]}  :  {ret:>8.2f}%")

        if data.wfo_result is not None:
            wfo = data.wfo_result
            lines += [
                "  ── WALK-FORWARD OPTIMIZATION ────────────────────────────────────",
                f"  Folds             : {len(wfo.windows)}",
                f"  Avg Efficiency    : {wfo.avg_efficiency:.4f}",
                f"  Degradation Ratio : {wfo.degradation_ratio:.4f}",
            ]
            for w in wfo.windows:
                lines.append(
                    f"    Fold {w.fold}: IS={w.is_score:.3f}  OOS={w.oos_score:.3f}"
                    f"  eff={w.efficiency:.3f}  params={w.best_params}"
                )

        if data.mc_result is not None:
            mc = data.mc_result
            lines += [
                "  ── MONTE CARLO ──────────────────────────────────────────────────",
                f"  Simulations       : {mc.n_simulations}",
                f"  Original Sharpe   : {mc.original_sharpe:.4f}",
                f"  p-value           : {mc.p_value:.4f}",
                f"  Robust            : {mc.is_robust}",
            ]

        if data.cpcv_result is not None:
            cpcv = data.cpcv_result
            lines += [
                "  ── CPCV ─────────────────────────────────────────────────────────",
                f"  PBO               : {cpcv.backtest_overfitting_probability:.4f}",
                f"  Deflated Sharpe   : {cpcv.deflated_sharpe_ratio:.4f}",
                f"  Median OOS Sharpe : {cpcv.median_oos_sharpe:.4f}",
                f"  Interpretation    : {cpcv.pbo_interpretation}",
            ]

        lines.append(sep)
        return "\n".join(lines)

    @staticmethod
    def to_json(data: BacktestReportData) -> str:
        payload: Dict[str, Any] = {"strategy_name": data.strategy_name, "generated_at": data.generated_at}
        if data.performance_report is not None:
            payload["performance"] = data.performance_report.to_dict()
        if data.wfo_result is not None:
            payload["wfo"] = data.wfo_result.to_dict()
        if data.mc_result is not None:
            payload["monte_carlo"] = data.mc_result.to_dict()
        if data.cpcv_result is not None:
            payload["cpcv"] = data.cpcv_result.to_dict()
        if data.sensitivity_results:
            payload["sensitivity"] = [s.to_dict() for s in data.sensitivity_results]
        er = data.engine_result
        if er:
            payload["engine"] = {
                k: v for k, v in er.items()
                if k not in ("equity_curve", "trades", "orders", "portfolio")
            }
        return json.dumps(payload, cls=NumpyEncoder, indent=2)


# ─────────────────────────────────────────
# Monthly / annual table helpers
# ─────────────────────────────────────────
def _cell_color(val: float) -> str:
    """Return a CSS background colour based on return magnitude."""
    if math.isnan(val):
        return "#f0f0f0"
    if val >= 5:
        return "#1a7a3e"
    if val >= 3:
        return "#2d9e57"
    if val >= 1:
        return "#5bbf7f"
    if val >= 0:
        return "#a8dbb8"
    if val >= -1:
        return "#f9b8b8"
    if val >= -3:
        return "#e87070"
    if val >= -5:
        return "#d43f3f"
    return "#a80000"


def _text_color(val: float) -> str:
    return "#ffffff" if abs(val) >= 3 else "#222222"


def _fmt(val: float) -> str:
    if math.isnan(val):
        return "—"
    return f"{val:+.1f}%"


def _monthly_table_html(monthly_df: pd.DataFrame) -> str:
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
              "Jul", "Aug", "Sep", "Oct", "Nov", "Dec", "Annual"]
    header = "".join(f'<th class="th-month">{m}</th>' for m in months)
    rows_html = ""
    for yr, row in monthly_df.iterrows():
        cells = ""
        for m in months:
            val = row.get(m, float("nan"))
            try:
                v = float(val)
            except (TypeError, ValueError):
                v = float("nan")
            bg = _cell_color(v)
            fg = _text_color(v)
            weight = "bold" if m == "Annual" else "normal"
            cells += (
                f'<td style="background:{bg};color:{fg};font-weight:{weight};">'
                f'{_fmt(v)}</td>'
            )
        rows_html += f"<tr><td class='td-year'>{yr}</td>{cells}</tr>\n"
    return f"""
<table class="monthly-table">
  <thead><tr><th>Year</th>{header}</tr></thead>
  <tbody>{rows_html}</tbody>
</table>"""


# ─────────────────────────────────────────
# Inline SVG charts (no external deps)
# ─────────────────────────────────────────
def _equity_svg(
    equity: pd.Series,
    benchmark: Optional[pd.Series],
    width: int = 900,
    height: int = 280,
) -> str:
    """Render normalised equity curve (and optional benchmark) as inline SVG."""
    pad_l, pad_r, pad_t, pad_b = 60, 20, 20, 40
    w = width - pad_l - pad_r
    h = height - pad_t - pad_b

    def norm(s: pd.Series) -> pd.Series:
        return s / s.iloc[0] * 100

    def to_xy(s: pd.Series) -> List[str]:
        n = len(s)
        xs = [pad_l + i / (n - 1) * w for i in range(n)]
        mn, mx = s.min(), s.max()
        rng = mx - mn if mx != mn else 1
        ys = [pad_t + h - (v - mn) / rng * h for v in s]
        return [f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys)]

    ns = norm(equity)
    pts = " ".join(to_xy(ns))
    lines = f'<polyline points="{pts}" fill="none" stroke="#2563eb" stroke-width="2"/>'
    bench_line = ""
    if benchmark is not None and len(benchmark) > 1:
        nb = norm(benchmark.reindex(equity.index, method="ffill").dropna())
        if len(nb) > 1:
            bpts = " ".join(to_xy(nb))
            bench_line = f'<polyline points="{bpts}" fill="none" stroke="#f59e0b" stroke-width="1.5" stroke-dasharray="5,3"/>'

    # Y axis ticks
    y_ticks = ""
    mn_v, mx_v = float(ns.min()), float(ns.max())
    for tick in np.linspace(mn_v, mx_v, 5):
        rng = mx_v - mn_v if mx_v != mn_v else 1
        y = pad_t + h - (tick - mn_v) / rng * h
        y_ticks += (
            f'<line x1="{pad_l-5}" y1="{y:.1f}" x2="{pad_l}" y2="{y:.1f}" stroke="#999"/>'
            f'<text x="{pad_l-8}" y="{y+4:.1f}" text-anchor="end" font-size="10" fill="#666">{tick:.0f}</text>'
        )

    # X axis ticks (every ~20% of series)
    x_ticks = ""
    idx = equity.index
    step = max(1, len(idx) // 5)
    for i in range(0, len(idx), step):
        x = pad_l + i / (len(idx) - 1) * w
        label = str(idx[i])[:10]
        x_ticks += (
            f'<line x1="{x:.1f}" y1="{pad_t+h}" x2="{x:.1f}" y2="{pad_t+h+5}" stroke="#999"/>'
            f'<text x="{x:.1f}" y="{pad_t+h+18}" text-anchor="middle" font-size="10" fill="#666">{label}</text>'
        )

    legend = (
        '<rect x="70" y="5" width="12" height="3" fill="#2563eb"/>'
        '<text x="86" y="14" font-size="11" fill="#333">Strategy</text>'
    )
    if benchmark is not None:
        legend += (
            '<rect x="160" y="5" width="12" height="3" fill="#f59e0b"/>'
            '<text x="176" y="14" font-size="11" fill="#333">Benchmark</text>'
        )

    return f"""<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" class="chart-svg">
  <rect width="{width}" height="{height}" fill="#fafafa" rx="6"/>
  <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t+h}" stroke="#ccc"/>
  <line x1="{pad_l}" y1="{pad_t+h}" x2="{pad_l+w}" y2="{pad_t+h}" stroke="#ccc"/>
  {y_ticks}{x_ticks}{lines}{bench_line}{legend}
</svg>"""


def _drawdown_svg(equity: pd.Series, width: int = 900, height: int = 180) -> str:
    """Render drawdown series as a filled area SVG."""
    pad_l, pad_r, pad_t, pad_b = 60, 20, 10, 40
    w = width - pad_l - pad_r
    h = height - pad_t - pad_b

    roll_max = equity.cummax()
    dd = ((equity - roll_max) / roll_max * 100).values
    n = len(dd)

    def xi(i: int) -> float:
        return pad_l + i / (n - 1) * w

    mn = min(dd.min(), -0.01)
    pts_top = f"{xi(0):.1f},{pad_t+h}"
    pts_fill = pts_top
    for i, v in enumerate(dd):
        y = pad_t + h - (v - mn) / (-mn) * h
        pts_fill += f" {xi(i):.1f},{y:.1f}"
    pts_fill += f" {xi(n-1):.1f},{pad_t+h}"

    # Y axis
    y_ticks = ""
    for tick in [0, mn * 0.25, mn * 0.5, mn * 0.75, mn]:
        rng = -mn if mn != 0 else 1
        y = pad_t + h - (tick - mn) / rng * h
        y_ticks += (
            f'<text x="{pad_l-8}" y="{y+4:.1f}" text-anchor="end" font-size="10" fill="#666">{tick:.1f}%</text>'
            f'<line x1="{pad_l-4}" y1="{y:.1f}" x2="{pad_l}" y2="{y:.1f}" stroke="#bbb"/>'
        )

    return f"""<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" class="chart-svg">
  <rect width="{width}" height="{height}" fill="#fafafa" rx="6"/>
  <polygon points="{pts_fill}" fill="#ef444466"/>
  <polyline points="{' '.join(f'{xi(i):.1f},{pad_t+h-(dd[i]-mn)/(-mn)*h:.1f}' for i in range(n))}"
            fill="none" stroke="#ef4444" stroke-width="1.5"/>
  <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t+h}" stroke="#ccc"/>
  <line x1="{pad_l}" y1="{pad_t+h}" x2="{pad_l+w}" y2="{pad_t+h}" stroke="#ccc"/>
  {y_ticks}
</svg>"""


def _rolling_sharpe_svg(rs: pd.Series, width: int = 900, height: int = 160) -> str:
    pad_l, pad_r, pad_t, pad_b = 60, 20, 10, 40
    w = width - pad_l - pad_r
    h = height - pad_t - pad_b
    vals = rs.values
    n = len(vals)
    if n < 2:
        return ""
    mn, mx = float(vals.min()), float(vals.max())
    rng = mx - mn if mx != mn else 1

    def xi(i: int) -> float:
        return pad_l + i / (n - 1) * w

    def yi(v: float) -> float:
        return pad_t + h - (v - mn) / rng * h

    pts = " ".join(f"{xi(i):.1f},{yi(v):.1f}" for i, v in enumerate(vals))
    zero_y = yi(0.0)
    zero_line = (
        f'<line x1="{pad_l}" y1="{zero_y:.1f}" x2="{pad_l+w}" y2="{zero_y:.1f}"'
        f' stroke="#9ca3af" stroke-dasharray="4,3" stroke-width="1"/>'
        if mn < 0 < mx else ""
    )
    return f"""<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" class="chart-svg">
  <rect width="{width}" height="{height}" fill="#fafafa" rx="6"/>
  {zero_line}
  <polyline points="{pts}" fill="none" stroke="#7c3aed" stroke-width="1.8"/>
  <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t+h}" stroke="#ccc"/>
  <line x1="{pad_l}" y1="{pad_t+h}" x2="{pad_l+w}" y2="{pad_t+h}" stroke="#ccc"/>
  <text x="{pad_l-8}" y="{yi(mx)+4:.1f}" text-anchor="end" font-size="10" fill="#666">{mx:.2f}</text>
  <text x="{pad_l-8}" y="{yi(mn)+4:.1f}" text-anchor="end" font-size="10" fill="#666">{mn:.2f}</text>
  <text x="72" y="22" font-size="11" fill="#555">12M Rolling Sharpe</text>
</svg>"""


def _wfo_bar_svg(windows: list, width: int = 900, height: int = 200) -> str:
    """IS vs OOS score bar chart for WFO folds."""
    pad_l, pad_r, pad_t, pad_b = 60, 20, 20, 50
    w = width - pad_l - pad_r
    h = height - pad_t - pad_b
    n = len(windows)
    if n == 0:
        return ""

    all_scores = [w.is_score for w in windows] + [w.oos_score for w in windows]
    mn = min(0, min(all_scores))
    mx = max(all_scores) * 1.1 if max(all_scores) > 0 else 1
    rng = mx - mn if mx != mn else 1

    bar_w = w / n / 3
    bars = ""
    labels = ""
    for i, win in enumerate(windows):
        cx = pad_l + (i + 0.5) / n * w
        # IS bar
        is_h = abs(win.is_score - mn) / rng * h
        is_y = pad_t + h - (max(win.is_score, mn) - mn) / rng * h
        bars += f'<rect x="{cx - bar_w - 2:.1f}" y="{is_y:.1f}" width="{bar_w:.1f}" height="{is_h:.1f}" fill="#3b82f6" rx="2"/>'
        # OOS bar
        oos_h = abs(win.oos_score - mn) / rng * h
        oos_y = pad_t + h - (max(win.oos_score, mn) - mn) / rng * h
        oos_col = "#10b981" if win.oos_score >= 0 else "#ef4444"
        bars += f'<rect x="{cx + 2:.1f}" y="{oos_y:.1f}" width="{bar_w:.1f}" height="{oos_h:.1f}" fill="{oos_col}" rx="2"/>'
        labels += f'<text x="{cx:.1f}" y="{pad_t+h+18}" text-anchor="middle" font-size="10" fill="#555">Fold {win.fold}</text>'

    zero_y = pad_t + h - (0 - mn) / rng * h
    legend = (
        '<rect x="70" y="5" width="12" height="10" fill="#3b82f6" rx="2"/>'
        '<text x="86" y="14" font-size="11" fill="#333">IS</text>'
        '<rect x="110" y="5" width="12" height="10" fill="#10b981" rx="2"/>'
        '<text x="126" y="14" font-size="11" fill="#333">OOS</text>'
    )
    return f"""<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" class="chart-svg">
  <rect width="{width}" height="{height}" fill="#fafafa" rx="6"/>
  <line x1="{pad_l}" y1="{zero_y:.1f}" x2="{pad_l+w}" y2="{zero_y:.1f}" stroke="#9ca3af" stroke-dasharray="4,3"/>
  {bars}{labels}{legend}
  <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t+h}" stroke="#ccc"/>
  <line x1="{pad_l}" y1="{pad_t+h}" x2="{pad_l+w}" y2="{pad_t+h}" stroke="#ccc"/>
</svg>"""


def _mc_hist_svg(sharpes: np.ndarray, orig: float, width: int = 900, height: int = 200) -> str:
    """Monte Carlo Sharpe distribution histogram."""
    pad_l, pad_r, pad_t, pad_b = 60, 20, 20, 40
    w = width - pad_l - pad_r
    h = height - pad_t - pad_b

    # Guard: need meaningful variance
    finite = sharpes[np.isfinite(sharpes)]
    if len(finite) < 5 or (finite.max() - finite.min()) < 1e-9:
        return '<svg viewBox="0 0 900 200" xmlns="http://www.w3.org/2000/svg"><text x="50" y="50" font-size="13" fill="#999">Insufficient variance for histogram</text></svg>'

    n_bins = min(40, max(10, len(finite) // 10))
    counts, edges = np.histogram(finite, bins=n_bins)
    mx_cnt = counts.max()
    bin_w = w / n_bins

    bars = ""
    for i, cnt in enumerate(counts):
        bh = cnt / mx_cnt * h
        bx = pad_l + i * bin_w
        by = pad_t + h - bh
        col = "#ef4444" if edges[i] >= orig else "#93c5fd"
        bars += f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bin_w:.1f}" height="{bh:.1f}" fill="{col}" opacity="0.8"/>'

    # Original line
    orig_x = pad_l + (orig - edges[0]) / (edges[-1] - edges[0]) * w
    orig_line = (
        f'<line x1="{orig_x:.1f}" y1="{pad_t}" x2="{orig_x:.1f}" y2="{pad_t+h}"'
        f' stroke="#1d4ed8" stroke-width="2" stroke-dasharray="5,3"/>'
        f'<text x="{orig_x+4:.1f}" y="{pad_t+14}" font-size="10" fill="#1d4ed8">orig={orig:.2f}</text>'
    )
    return f"""<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" class="chart-svg">
  <rect width="{width}" height="{height}" fill="#fafafa" rx="6"/>
  {bars}{orig_line}
  <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t+h}" stroke="#ccc"/>
  <line x1="{pad_l}" y1="{pad_t+h}" x2="{pad_l+w}" y2="{pad_t+h}" stroke="#ccc"/>
  <text x="72" y="14" font-size="11" fill="#555">Monte Carlo Sharpe Distribution</text>
</svg>"""


def _sensitivity_svg(sens_results: list, width: int = 900, height: int = 200) -> str:
    """Line chart: param value vs score for each parameter."""
    if not sens_results:
        return ""
    colors = ["#2563eb", "#10b981", "#f59e0b", "#ef4444", "#8b5cf6"]
    pad_l, pad_r, pad_t, pad_b = 70, 150, 20, 50
    w = width - pad_l - pad_r
    h = height - pad_t - pad_b

    all_scores = [s for sr in sens_results for s in sr.scores if s > -999]
    if not all_scores:
        return ""
    mn_s = min(all_scores)
    mx_s = max(all_scores)
    rng_s = mx_s - mn_s if mx_s != mn_s else 1

    lines_svg = ""
    legend_svg = ""
    for idx, sr in enumerate(sens_results[:5]):
        col = colors[idx % len(colors)]
        valid = [(v, s) for v, s in zip(sr.param_values, sr.scores) if s > -999]
        if len(valid) < 2:
            continue
        n = len(valid)
        pts = []
        for j, (v, s) in enumerate(valid):
            x = pad_l + j / (n - 1) * w
            y = pad_t + h - (s - mn_s) / rng_s * h
            pts.append(f"{x:.1f},{y:.1f}")
        lines_svg += f'<polyline points="{" ".join(pts)}" fill="none" stroke="{col}" stroke-width="2"/>'
        legend_svg += (
            f'<rect x="{width-140}" y="{8+idx*18}" width="10" height="10" fill="{col}" rx="2"/>'
            f'<text x="{width-126}" y="{17+idx*18}" font-size="10" fill="#333">{sr.param_name}</text>'
        )

    y_ticks = ""
    for tick in np.linspace(mn_s, mx_s, 5):
        y = pad_t + h - (tick - mn_s) / rng_s * h
        y_ticks += (
            f'<line x1="{pad_l-4}" y1="{y:.1f}" x2="{pad_l}" y2="{y:.1f}" stroke="#bbb"/>'
            f'<text x="{pad_l-8}" y="{y+4:.1f}" text-anchor="end" font-size="10" fill="#666">{tick:.2f}</text>'
        )

    return f"""<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" class="chart-svg">
  <rect width="{width}" height="{height}" fill="#fafafa" rx="6"/>
  {y_ticks}{lines_svg}{legend_svg}
  <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t+h}" stroke="#ccc"/>
  <line x1="{pad_l}" y1="{pad_t+h}" x2="{pad_l+w}" y2="{pad_t+h}" stroke="#ccc"/>
  <text x="72" y="14" font-size="11" fill="#555">Parameter Sensitivity</text>
</svg>"""


# ─────────────────────────────────────────
# Stat card helpers
# ─────────────────────────────────────────
def _stat_card(label: str, value: str, sub: str = "", color: str = "#2563eb") -> str:
    return f"""
<div class="stat-card">
  <div class="stat-label">{label}</div>
  <div class="stat-value" style="color:{color};">{value}</div>
  <div class="stat-sub">{sub}</div>
</div>"""


def _section(title: str, content: str) -> str:
    return f"""
<section class="report-section">
  <h2 class="section-title">{title}</h2>
  {content}
</section>"""


# ─────────────────────────────────────────
# HTML Report Generator
# ─────────────────────────────────────────
class HTMLReporter:
    """
    Generates a self-contained single-file HTML backtest report.
    No external CDN dependencies — everything is inline.
    """

    # ── CSS ──────────────────────────────────────────────────────────────────
    _CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
       background: #f1f5f9; color: #1e293b; font-size: 14px; }
.page-wrap { max-width: 1100px; margin: 0 auto; padding: 24px; }
header { background: linear-gradient(135deg,#1e3a5f,#2563eb);
         color:#fff; padding: 28px 32px; border-radius: 12px; margin-bottom: 24px; }
header h1 { font-size: 24px; font-weight: 700; letter-spacing: -.5px; }
header p  { opacity: .75; font-size: 13px; margin-top: 4px; }
.stat-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(170px,1fr)); gap: 12px; margin-bottom: 16px; }
.stat-card { background: #fff; border-radius: 10px; padding: 16px 18px;
             box-shadow: 0 1px 4px rgba(0,0,0,.08); }
.stat-label { font-size: 11px; color: #64748b; text-transform: uppercase; letter-spacing: .6px; }
.stat-value { font-size: 22px; font-weight: 700; margin: 6px 0 2px; }
.stat-sub   { font-size: 11px; color: #94a3b8; }
.report-section { background: #fff; border-radius: 12px; padding: 22px 24px;
                  margin-bottom: 20px; box-shadow: 0 1px 4px rgba(0,0,0,.07); }
.section-title { font-size: 16px; font-weight: 600; color: #1e3a5f;
                 margin-bottom: 16px; padding-bottom: 8px;
                 border-bottom: 2px solid #e2e8f0; }
.chart-svg { width: 100%; height: auto; display: block; border-radius: 8px; }
.monthly-table { width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 8px; }
.monthly-table th, .monthly-table td { text-align: center; padding: 5px 6px; border: 1px solid #e2e8f0; }
.monthly-table th { background: #f8fafc; font-weight: 600; color: #475569; }
.th-month { min-width: 46px; }
.td-year  { background: #f8fafc; font-weight: 600; color: #334155; }
.metrics-table { width: 100%; border-collapse: collapse; font-size: 13px; }
.metrics-table tr:nth-child(even) td { background: #f8fafc; }
.metrics-table td { padding: 7px 12px; border-bottom: 1px solid #e2e8f0; }
.metrics-table td:first-child { color: #64748b; font-weight: 500; width: 50%; }
.metrics-table td:last-child  { font-weight: 600; text-align: right; }
.two-col { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
.badge { display: inline-block; padding: 2px 10px; border-radius: 20px;
         font-size: 11px; font-weight: 600; }
.badge-green { background:#dcfce7; color:#15803d; }
.badge-red   { background:#fee2e2; color:#b91c1c; }
.badge-amber { background:#fef3c7; color:#b45309; }
.wfo-table { width:100%; border-collapse:collapse; font-size:12px; }
.wfo-table th,.wfo-table td { padding:6px 10px; border:1px solid #e2e8f0; text-align:center; }
.wfo-table th { background:#f8fafc; font-weight:600; color:#475569; }
@media (max-width:700px) { .two-col { grid-template-columns:1fr; } .stat-grid { grid-template-columns:1fr 1fr; } }
"""

    # ── build ────────────────────────────────────────────────────────────────
    def generate(
        self,
        data: BacktestReportData,
        output_path: Optional[str] = None,
    ) -> str:
        """Build the HTML string; optionally write to file."""
        pr = data.performance_report
        equity = data.engine_result.get("equity_curve")

        sections_html = ""

        # ── Key metrics row ──────────────────────────────────────────────────
        if pr:
            r, d, t = pr.returns, pr.drawdown, pr.trades
            total_col = "#10b981" if r.total_return >= 0 else "#ef4444"
            sharpe_col = "#10b981" if r.sharpe_ratio >= 1 else ("#f59e0b" if r.sharpe_ratio >= 0 else "#ef4444")
            dd_col = "#ef4444" if d.max_drawdown < -0.15 else ("#f59e0b" if d.max_drawdown < -0.05 else "#10b981")
            cards = (
                _stat_card("Total Return", f"{r.total_return:+.2f}%", f"Ann: {r.annualized_return:+.2f}%", total_col) +
                _stat_card("Sharpe Ratio", f"{r.sharpe_ratio:.3f}", f"Sortino: {r.sortino_ratio:.3f}", sharpe_col) +
                _stat_card("Max Drawdown", f"{d.max_drawdown*100:.2f}%", f"Ulcer: {d.ulcer_index:.4f}", dd_col) +
                _stat_card("Calmar Ratio", f"{r.calmar_ratio:.3f}", f"Omega: {r.omega_ratio:.3f}") +
                _stat_card("Ann. Vol", f"{r.annualized_volatility:.2f}%", f"Bars: {pr.num_bars}") +
                _stat_card("Num Trades", f"{t.num_trades}", f"Win: {t.win_rate*100:.1f}%") +
                _stat_card("Profit Factor", f"{t.profit_factor:.3f}" if t.profit_factor < 1e6 else "∞",
                           f"Expect: ${t.expectancy:,.0f}") +
                _stat_card("Commission", f"${t.total_commission:,.0f}", f"Slip: ${t.total_slippage:,.0f}", "#64748b")
            )
            sections_html += f'<div class="stat-grid">{cards}</div>'

        # ── Equity curve ─────────────────────────────────────────────────────
        if equity is not None and len(equity) > 1:
            svg = _equity_svg(equity, data.benchmark_equity)
            bench_label = f' vs <span style="color:#f59e0b">{data.benchmark_name}</span>' if data.benchmark_equity is not None else ""
            sections_html += _section(
                f"Equity Curve{bench_label}",
                f'<p style="font-size:12px;color:#94a3b8;margin-bottom:8px;">Base = 100 (normalised)</p>{svg}',
            )

        # ── Drawdown ─────────────────────────────────────────────────────────
        if equity is not None and len(equity) > 1 and pr:
            d = pr.drawdown
            dd_svg = _drawdown_svg(equity)
            dd_table = f"""
<table class="metrics-table" style="margin-top:14px;max-width:500px;">
  <tr><td>Max Drawdown</td><td>{d.max_drawdown*100:.2f}%</td></tr>
  <tr><td>Avg Drawdown</td><td>{d.avg_drawdown*100:.2f}%</td></tr>
  <tr><td>Max DD Duration</td><td>{d.max_drawdown_duration_days} days</td></tr>
  <tr><td>Recovery Duration</td><td>{d.recovery_duration_days} days</td></tr>
  <tr><td>Ulcer Index</td><td>{d.ulcer_index:.4f}</td></tr>
  <tr><td>DD Start</td><td>{d.max_drawdown_start}</td></tr>
  <tr><td>DD End</td><td>{d.max_drawdown_end}</td></tr>
  <tr><td>Recovery Date</td><td>{d.max_drawdown_recovery if d.max_drawdown_recovery else 'Not yet'}</td></tr>
</table>"""
            sections_html += _section("Drawdown Analysis", dd_svg + dd_table)

        # ── Rolling Sharpe ───────────────────────────────────────────────────
        if pr and pr.rolling_sharpe is not None and len(pr.rolling_sharpe) > 1:
            rs_svg = _rolling_sharpe_svg(pr.rolling_sharpe)
            sections_html += _section("Rolling Sharpe (12M)", rs_svg)

        # ── Full metrics two-col table ────────────────────────────────────────
        if pr:
            r, t = pr.returns, pr.trades
            left = f"""
<table class="metrics-table">
  <tr><td>Total Return</td><td>{r.total_return:+.2f}%</td></tr>
  <tr><td>Annualised Return</td><td>{r.annualized_return:+.2f}%</td></tr>
  <tr><td>Annualised Volatility</td><td>{r.annualized_volatility:.2f}%</td></tr>
  <tr><td>Sharpe Ratio</td><td>{r.sharpe_ratio:.4f}</td></tr>
  <tr><td>Sortino Ratio</td><td>{r.sortino_ratio:.4f}</td></tr>
  <tr><td>Calmar Ratio</td><td>{r.calmar_ratio:.4f}</td></tr>
  <tr><td>Omega Ratio</td><td>{r.omega_ratio:.4f}</td></tr>
  <tr><td>Information Ratio</td><td>{r.information_ratio:.4f}</td></tr>
</table>"""
            right = f"""
<table class="metrics-table">
  <tr><td>Num Trades</td><td>{t.num_trades}</td></tr>
  <tr><td>Win Rate</td><td>{t.win_rate*100:.2f}%</td></tr>
  <tr><td>Profit Factor</td><td>{t.profit_factor:.4f}</td></tr>
  <tr><td>Avg Win</td><td>${t.avg_win:,.2f}</td></tr>
  <tr><td>Avg Loss</td><td>${t.avg_loss:,.2f}</td></tr>
  <tr><td>Win/Loss Ratio</td><td>{t.win_loss_ratio:.4f}</td></tr>
  <tr><td>Expectancy</td><td>${t.expectancy:,.2f}</td></tr>
  <tr><td>Avg Holding (days)</td><td>{t.avg_holding_days:.1f}</td></tr>
</table>"""
            sections_html += _section(
                "Detailed Metrics",
                f'<div class="two-col">{left}{right}</div>',
            )

        # ── Benchmark metrics ─────────────────────────────────────────────────
        if pr and pr.benchmark:
            b = pr.benchmark
            up_badge = f'<span class="badge badge-green">{b.up_capture*100:.1f}%</span>'
            dn_badge = f'<span class="badge badge-red">{b.down_capture*100:.1f}%</span>'
            bm_table = f"""
<table class="metrics-table" style="max-width:500px;">
  <tr><td>Alpha</td><td>{b.alpha*100:+.3f}%</td></tr>
  <tr><td>Beta</td><td>{b.beta:.4f}</td></tr>
  <tr><td>Correlation</td><td>{b.correlation:.4f}</td></tr>
  <tr><td>Tracking Error</td><td>{b.tracking_error*100:.3f}%</td></tr>
  <tr><td>Information Ratio</td><td>{b.information_ratio:.4f}</td></tr>
  <tr><td>Up Capture</td><td>{up_badge}</td></tr>
  <tr><td>Down Capture</td><td>{dn_badge}</td></tr>
  <tr><td>Benchmark Return (ann.)</td><td>{b.benchmark_return*100:.2f}%</td></tr>
</table>"""
            sections_html += _section(f"Benchmark — {data.benchmark_name}", bm_table)

        # ── Monthly returns heatmap ───────────────────────────────────────────
        if pr and pr.monthly_returns is not None and len(pr.monthly_returns) > 0:
            sections_html += _section(
                "Monthly Returns (%)",
                _monthly_table_html(pr.monthly_returns),
            )

        # ── Annual returns table ──────────────────────────────────────────────
        if pr and pr.annual_returns is not None and len(pr.annual_returns) > 0:
            rows = ""
            for yr, ret in pr.annual_returns.items():
                col = "#10b981" if ret >= 0 else "#ef4444"
                rows += f'<tr><td>{str(yr)[:4]}</td><td style="color:{col};font-weight:700;">{ret:+.2f}%</td></tr>'
            sections_html += _section(
                "Annual Returns",
                f'<table class="metrics-table" style="max-width:280px;">{rows}</table>',
            )

        # ── WFO ──────────────────────────────────────────────────────────────
        if data.wfo_result is not None:
            wfo = data.wfo_result
            wfo_svg = _wfo_bar_svg(wfo.windows)
            wfo_rows = ""
            for win in wfo.windows:
                eff_col = "#10b981" if win.efficiency >= 0.5 else ("#f59e0b" if win.efficiency >= 0 else "#ef4444")
                wfo_rows += (
                    f"<tr><td>{win.fold}</td>"
                    f"<td>{win.is_start.date()} → {win.is_end.date()}</td>"
                    f"<td>{win.oos_start.date()} → {win.oos_end.date()}</td>"
                    f"<td>{win.is_score:.4f}</td>"
                    f"<td>{win.oos_score:.4f}</td>"
                    f'<td style="color:{eff_col};font-weight:600;">{win.efficiency:.4f}</td>'
                    f"<td>{win.best_params}</td></tr>"
                )
            wfo_summary = f"""
<div class="stat-grid" style="margin-bottom:14px;">
  {_stat_card("Avg Efficiency", f"{wfo.avg_efficiency:.4f}", "OOS/IS ratio")}
  {_stat_card("Degradation", f"{wfo.degradation_ratio:.4f}", "avg OOS / avg IS")}
  {_stat_card("Folds", str(len(wfo.windows)))}
</div>
{wfo_svg}
<table class="wfo-table" style="margin-top:14px;">
  <thead><tr><th>Fold</th><th>IS Period</th><th>OOS Period</th><th>IS Score</th><th>OOS Score</th><th>Efficiency</th><th>Best Params</th></tr></thead>
  <tbody>{wfo_rows}</tbody>
</table>"""
            sections_html += _section("Walk-Forward Optimization", wfo_summary)

        # ── Monte Carlo ───────────────────────────────────────────────────────
        if data.mc_result is not None:
            mc = data.mc_result
            robust_badge = (
                '<span class="badge badge-green">ROBUST</span>'
                if mc.is_robust else
                '<span class="badge badge-red">NOT ROBUST</span>'
            )
            mc_svg = (
                _mc_hist_svg(mc.sharpe_distribution, mc.original_sharpe)
                if mc.sharpe_distribution is not None else ""
            )
            ci = mc.confidence_intervals.get("sharpe", {})
            mc_table = f"""
<div style="margin-bottom:12px;">{robust_badge}</div>
{mc_svg}
<table class="metrics-table" style="margin-top:14px;max-width:420px;">
  <tr><td>Simulations</td><td>{mc.n_simulations}</td></tr>
  <tr><td>Original Sharpe</td><td>{mc.original_sharpe:.4f}</td></tr>
  <tr><td>Sharpe Percentile</td><td>{mc.sharpe_percentile:.2%}</td></tr>
  <tr><td>p-value</td><td>{mc.p_value:.4f}</td></tr>
  <tr><td>Sharpe CI (5th–95th)</td><td>[{ci.get('p5',0):.3f}, {ci.get('p95',0):.3f}]</td></tr>
</table>"""
            sections_html += _section("Monte Carlo Robustness", mc_table)

        # ── CPCV ─────────────────────────────────────────────────────────────
        if data.cpcv_result is not None:
            cpcv = data.cpcv_result
            pbo = cpcv.backtest_overfitting_probability
            pbo_badge = (
                '<span class="badge badge-green">Low Overfit Risk</span>' if pbo < 0.25 else
                '<span class="badge badge-amber">Moderate Risk</span>' if pbo < 0.50 else
                '<span class="badge badge-red">High Overfit Risk</span>'
            )
            cpcv_content = f"""
{pbo_badge}
<table class="metrics-table" style="margin-top:12px;max-width:420px;">
  <tr><td>Paths Evaluated</td><td>{cpcv.n_paths}</td></tr>
  <tr><td>Combinations</td><td>{cpcv.n_combinations}</td></tr>
  <tr><td>PBO</td><td>{pbo:.4f}</td></tr>
  <tr><td>Deflated Sharpe Ratio</td><td>{cpcv.deflated_sharpe_ratio:.4f}</td></tr>
  <tr><td>Median OOS Sharpe</td><td>{cpcv.median_oos_sharpe:.4f}</td></tr>
  <tr><td>Interpretation</td><td>{cpcv.pbo_interpretation}</td></tr>
</table>"""
            sections_html += _section("CPCV — Overfit Analysis", cpcv_content)

        # ── Sensitivity ───────────────────────────────────────────────────────
        if data.sensitivity_results:
            sens_svg = _sensitivity_svg(data.sensitivity_results)
            sens_rows = ""
            for sr in data.sensitivity_results:
                stab_col = "#10b981" if sr.stability_score > 0.7 else ("#f59e0b" if sr.stability_score > 0.4 else "#ef4444")
                sens_rows += (
                    f"<tr><td>{sr.param_name}</td>"
                    f"<td>{sr.best_value}</td>"
                    f"<td>{sr.best_score:.4f}</td>"
                    f'<td style="color:{stab_col};font-weight:600;">{sr.stability_score:.4f}</td></tr>'
                )
            sens_content = f"""
{sens_svg}
<table class="metrics-table" style="margin-top:14px;max-width:550px;">
  <thead style="background:#f8fafc;">
    <tr><td><b>Parameter</b></td><td><b>Best Value</b></td><td><b>Best Score</b></td><td><b>Stability</b></td></tr>
  </thead>
  <tbody>{sens_rows}</tbody>
</table>"""
            sections_html += _section("Parameter Sensitivity", sens_content)

        # ── Multi-strategy contribution ───────────────────────────────────────
        if data.strategy_equities and len(data.strategy_equities) > 1:
            from backtesting.performance import strategy_contribution
            contrib_df = strategy_contribution(data.strategy_equities)
            if len(contrib_df) > 0:
                rows_html = ""
                for _, row in contrib_df.iterrows():
                    col = "#10b981" if row.get("weighted_return_pct", 0) >= 0 else "#ef4444"
                    rows_html += (
                        f"<tr><td>{row['strategy']}</td>"
                        f"<td>{row.get('total_return_pct', 0):+.2f}%</td>"
                        f"<td>{row.get('sharpe', 0):.3f}</td>"
                        f"<td>{row.get('weight', 0):.3f}</td>"
                        f'<td style="color:{col};font-weight:600;">{row.get("weighted_return_pct", 0):+.2f}%</td>'
                        f"<td>{row.get('contribution_pct', 0):+.1f}%</td></tr>"
                    )
                contrib_content = f"""
<table class="metrics-table">
  <thead style="background:#f8fafc;">
    <tr><td><b>Strategy</b></td><td><b>Return</b></td><td><b>Sharpe</b></td>
    <td><b>Weight</b></td><td><b>Wtd Return</b></td><td><b>Contribution</b></td></tr>
  </thead>
  <tbody>{rows_html}</tbody>
</table>"""
                sections_html += _section("Strategy Contribution", contrib_content)

        # ── Assemble full page ────────────────────────────────────────────────
        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width,initial-scale=1"/>
  <title>Backtest Report — {data.strategy_name}</title>
  <style>{self._CSS}</style>
</head>
<body>
<div class="page-wrap">
  <header>
    <h1>📊 Backtest Report — {data.strategy_name}</h1>
    <p>Generated: {data.generated_at}</p>
  </header>
  {sections_html}
  <footer style="text-align:center;color:#94a3b8;font-size:11px;padding:16px 0;">
    Quant AI Agent · Backtesting Framework · {data.generated_at}
  </footer>
</div>
</body>
</html>"""

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            Path(output_path).write_text(html, encoding="utf-8")
            logger.info("HTML report written → %s", output_path)

        return html


# ─────────────────────────────────────────
# ReportBuilder  (facade)
# ─────────────────────────────────────────
class ReportBuilder:
    """
    High-level facade that wires together engine result,
    PerformanceAnalyser, and optional optimizer results into
    text / JSON / HTML reports.

    Usage
    -----
    builder = ReportBuilder()
    builder.add_engine_result(result)
    builder.add_benchmark(spy_equity, "SPY")
    builder.add_wfo(wfo_result)
    builder.add_monte_carlo(mc_result)
    builder.add_cpcv(cpcv_result)
    builder.add_sensitivity(sens_list)

    text   = builder.text()
    js     = builder.json()
    html   = builder.html(output_path="report.html")
    """

    def __init__(
        self,
        freq: str = "1D",
        risk_free_rate: float = 0.0,
    ) -> None:
        self.freq = freq
        self.rfr = risk_free_rate
        self._data = BacktestReportData()

    def add_engine_result(self, result: Dict[str, Any]) -> "ReportBuilder":
        self._data.engine_result = result
        self._data.strategy_name = result.get("strategy", "Strategy")
        self._data.performance_report = self._build_perf(result)
        return self

    def add_benchmark(self, equity: pd.Series, name: str = "Benchmark") -> "ReportBuilder":
        self._data.benchmark_equity = equity
        self._data.benchmark_name = name
        # Recompute performance with benchmark
        if self._data.engine_result:
            self._data.performance_report = self._build_perf(
                self._data.engine_result, equity
            )
        return self

    def add_wfo(self, wfo: Any) -> "ReportBuilder":
        self._data.wfo_result = wfo
        return self

    def add_monte_carlo(self, mc: Any) -> "ReportBuilder":
        self._data.mc_result = mc
        return self

    def add_cpcv(self, cpcv: Any) -> "ReportBuilder":
        self._data.cpcv_result = cpcv
        return self

    def add_sensitivity(self, sens: List[Any]) -> "ReportBuilder":
        self._data.sensitivity_results = sens
        return self

    def add_strategy_equities(self, equities: Dict[str, pd.Series]) -> "ReportBuilder":
        self._data.strategy_equities = equities
        return self

    def _build_perf(
        self,
        result: Dict[str, Any],
        benchmark: Optional[pd.Series] = None,
    ) -> Any:
        from backtesting.performance import PerformanceAnalyser
        analyser = PerformanceAnalyser(freq=self.freq, risk_free_rate=self.rfr)
        return analyser.analyse(
            equity_curve=result["equity_curve"],
            trades_df=result.get("trades"),
            strategy_name=result.get("strategy", "Strategy"),
            benchmark=benchmark if benchmark is not None else self._data.benchmark_equity,
            initial_capital=result.get("initial_capital"),
        )

    def text(self) -> str:
        return TextReporter.summary(self._data)

    def json(self) -> str:
        return TextReporter.to_json(self._data)

    def html(self, output_path: Optional[str] = None) -> str:
        return HTMLReporter().generate(self._data, output_path=output_path)


# ─────────────────────────────────────────
# Smoke test
# ─────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    from backtesting.engine import (
        BacktestEngine, SlippageModel, SimpleMovingAverageCrossStrategy,
    )
    from backtesting.optimizer import StrategyOptimizer

    rng = np.random.default_rng(5)
    dates = pd.date_range("2018-01-01", "2023-12-31", freq="B")
    rows = []
    for sym in ["AAPL", "MSFT"]:
        price = 100.0
        for d in dates:
            ret = rng.normal(0.0005, 0.015)
            price = max(price * (1 + ret), 1)
            rows.append({
                "timestamp": d, "symbol": sym,
                "open": price, "high": price*1.006, "low": price*0.994,
                "close": price, "volume": float(rng.integers(1_000_000, 8_000_000)),
            })
    df = pd.DataFrame(rows)

    engine = BacktestEngine(
        initial_capital=1_000_000,
        slippage_model=SlippageModel.SQRT_IMPACT,
        commission_params={"commission_rate": 0.0005},
    )
    engine.load_data(df)
    result = engine.run(SimpleMovingAverageCrossStrategy(10, 30))

    # Benchmark
    bh = df[df["symbol"] == "AAPL"].set_index("timestamp")["close"]
    bh_equity = bh / bh.iloc[0] * 1_000_000

    # WFO
    engine_kwargs = {"initial_capital": 1_000_000, "slippage_model": SlippageModel.SQRT_IMPACT,
                     "commission_params": {"commission_rate": 0.0005}}
    optimizer = StrategyOptimizer(BacktestEngine, SimpleMovingAverageCrossStrategy,
                                  engine_kwargs, scoring="sharpe", max_workers=2)
    wfo = optimizer.walk_forward_optimize(
        df, {"fast_period": [5, 10], "slow_period": [20, 30]},
        n_splits=3, oos_ratio=0.25,
    )

    mc = None
    if wfo.combined_oos_equity is not None and len(wfo.combined_oos_equity) > 20:
        mc = optimizer.monte_carlo(wfo.combined_oos_equity, n_simulations=300)

    # Build & export
    builder = (
        ReportBuilder(freq="1D", risk_free_rate=0.04)
        .add_engine_result(result)
        .add_benchmark(bh_equity, "AAPL B&H")
        .add_wfo(wfo)
    )
    if mc:
        builder.add_monte_carlo(mc)

    print(builder.text())

    json_str = builder.json()
    assert json.loads(json_str)
    print("\nJSON serialisation: OK")

    html = builder.html(output_path="reports/backtest_report.html")
    print(f"HTML report: {len(html):,} chars  →  /mnt/user-data/outputs/backtest_report.html")
