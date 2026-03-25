from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import json
import pathlib
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import dash
from dash import dcc, html, Input, Output, State
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dashboard.components.shared import (
    T, NumpyEncoder, card, section_title, kpi_card, apply_base_layout, rgba
)

# ── Backtest data loader ───────────────────────────────────────────────────────

def load_latest_backtest_metrics() -> dict | None:
    """Scan results/ for the newest *.json and return parsed dict, or None."""
    results_dir = pathlib.Path(__file__).parent.parent.parent / "results"
    try:
        files = sorted(results_dir.glob("*.json"),
                       key=lambda p: p.stat().st_mtime, reverse=True)
    except Exception:
        return None
    if not files:
        return None
    try:
        with open(files[0], encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _get_primary_strategy(data: dict | None) -> dict | None:
    """Return the first strategy dict from backtest data, or None."""
    if not data or "strategies" not in data:
        return None
    strategies = data.get("strategies", {})
    if not strategies:
        return None
    return next(iter(strategies.values()))


# ── Mock data (fallback) ───────────────────────────────────────────────────────

def _mock_perf_data(years: int = 3) -> dict:
    np.random.seed(42)
    days  = years * 252
    dates = pd.date_range(end=datetime.today(), periods=days, freq="B")

    port_rets = np.random.normal(0.0010, 0.012, days)
    spy_rets  = np.random.normal(0.0004, 0.010, days)

    port_cum = (1 + port_rets).cumprod() - 1
    spy_cum  = (1 + spy_rets).cumprod()  - 1

    df = pd.DataFrame({"date": dates, "ret": port_rets,
                       "cum": port_cum, "spy_cum": spy_cum})
    df["year"]  = df["date"].dt.year
    df["month"] = df["date"].dt.month

    monthly = (df.set_index("date")["ret"]
                 .resample("ME").apply(lambda x: (1 + x).prod() - 1))

    hm = monthly.reset_index()
    hm.columns = ["date", "ret"]
    hm["year"]  = hm["date"].dt.year
    hm["month"] = hm["date"].dt.month
    pivot = hm.pivot(index="year", columns="month", values="ret")

    yearly = (df.set_index("date")["ret"]
                .resample("YE").apply(lambda x: (1 + x).prod() - 1))

    return {
        "dates": dates, "port_cum": port_cum, "spy_cum": spy_cum,
        "monthly": monthly, "pivot": pivot, "yearly": yearly,
        "ret": port_rets,
    }


def _mock_trades() -> list[dict]:
    np.random.seed(13)
    tickers = ["AAPL","MSFT","NVDA","AMZN","GOOGL","META","JPM","TSLA","V","AVGO"]
    trades  = []
    for i in range(20):
        tkr   = np.random.choice(tickers)
        side  = np.random.choice(["BUY", "SELL"])
        qty   = int(np.random.randint(10, 300))
        price = round(np.random.uniform(80, 600), 2)
        pnl   = round(np.random.normal(500, 2000), 0)
        dt    = datetime.now() - timedelta(days=np.random.randint(0, 30),
                                           hours=np.random.randint(0, 8),
                                           minutes=np.random.randint(0, 59))
        trades.append({"dt": dt, "ticker": tkr, "side": side,
                       "qty": qty, "price": price, "pnl": pnl})
    return sorted(trades, key=lambda x: x["dt"], reverse=True)


MONTHS = ["Jan","Feb","Mar","Apr","May","Jun",
          "Jul","Aug","Sep","Oct","Nov","Dec"]


# ── Layout ────────────────────────────────────────────────────────────────────

def create_performance_panel() -> html.Div:
    return html.Div([
        # Status bar
        html.Div([
            html.Div(id="perf-data-status", style={
                "fontFamily": "'IBM Plex Mono', monospace",
                "fontSize":   "11px",
                "color":      T["text_secondary"],
                "display":    "flex",
                "alignItems": "center",
                "gap":        "8px",
            }),
            html.Button([
                html.I(className="fa-solid fa-rotate-right",
                       style={"marginRight": "6px", "fontSize": "11px"}),
                html.Span("새로고침", style={"fontSize": "11px", "letterSpacing": "1px"}),
            ],
            id="btn-refresh-backtest",
            n_clicks=0,
            style={
                "padding":     "5px 14px",
                "fontFamily":  "'IBM Plex Mono', monospace",
                "fontWeight":  "600",
                "color":       T["accent"],
                "background":  "rgba(0,212,255,0.08)",
                "border":      f"1px solid {T['accent']}40",
                "borderRadius":"4px",
                "cursor":      "pointer",
                "fontSize":    "11px",
            }),
        ], style={
            "display":        "flex",
            "justifyContent": "space-between",
            "alignItems":     "center",
            "marginBottom":   "12px",
            "padding":        "8px 12px",
            "background":     T["bg_card2"],
            "borderRadius":   "6px",
            "border":         f"1px solid {T['border']}",
        }),

        # Dynamic KPI row
        html.Div(id="perf-kpi-row", style={
            "display":             "grid",
            "gridTemplateColumns": "repeat(6, 1fr)",
            "gap":                 "12px",
            "marginBottom":        "16px",
        }),

        # Row 2: rolling chart + annual returns
        html.Div([
            card([
                section_title("Cumulative Return vs SPY", "fa-chart-line", T["accent"]),
                dcc.Graph(id="perf-cumret-chart",
                          config={"displayModeBar": False},
                          style={"height": "260px"}),
            ], style={"flex": "3"}),

            card([
                section_title("Annual Returns", "fa-calendar-check", T["accent2"]),
                dcc.Graph(id="perf-yearly-chart",
                          config={"displayModeBar": False},
                          style={"height": "260px"}),
            ], style={"flex": "2"}),
        ], style={"display": "flex", "gap": "14px", "marginBottom": "16px"}),

        # Row 3: monthly heatmap + trade summary
        html.Div([
            card([
                section_title("Monthly Returns Heatmap", "fa-fire", T["warning"]),
                dcc.Graph(id="perf-heatmap-chart",
                          config={"displayModeBar": False},
                          style={"height": "200px"}),
            ], style={"flex": "2"}),

            card([
                section_title("Trade History", "fa-clock-rotate-left", T["accent"]),
                html.Div(id="perf-trades-table"),
            ], style={"flex": "3"}),
        ], style={"display": "flex", "gap": "14px"}),

    ], id="performance-panel")


# ── Callbacks ─────────────────────────────────────────────────────────────────

def register_performance_callbacks(app: dash.Dash):

    # Refresh button → reload store from disk
    @app.callback(
        Output("backtest-data-store", "data"),
        Input("btn-refresh-backtest", "n_clicks"),
        prevent_initial_call=True,
    )
    def refresh_backtest(n):
        return load_latest_backtest_metrics()

    # KPI row + status bar
    @app.callback(
        [Output("perf-kpi-row", "children"),
         Output("perf-data-status", "children")],
        [Input("interval-30s", "n_intervals"),
         Input("backtest-data-store", "data")],
    )
    def update_kpis(n, data):
        strat = _get_primary_strategy(data)

        if strat:
            ret    = strat.get("returns", {})
            trades = strat.get("trades", {})
            bench  = strat.get("benchmark", {})

            ann_ret    = ret.get("annualized_return", 0)
            sharpe     = ret.get("sharpe_ratio", 0)
            sortino    = ret.get("sortino_ratio", 0)
            alpha      = bench.get("alpha", 0) * 100
            win_rate   = trades.get("win_rate", 0) * 100
            avg_pnl    = trades.get("avg_trade_pnl", 0)
            num_trades = trades.get("num_trades", 0)
            pf         = trades.get("profit_factor", 0)

            kpis = [
                kpi_card("Ann. Return",   f"{ann_ret:+.1f}%",
                         strat["strategy_name"].upper(),
                         ann_ret >= 0, "fa-percent",
                         T["success"] if ann_ret >= 0 else T["danger"]),
                kpi_card("Sharpe",        f"{sharpe:.2f}",
                         "vs SPY bench",  sharpe >= 1,
                         "fa-bolt",       T["accent"]),
                kpi_card("Sortino",       f"{sortino:.2f}",
                         "Downside adj.", sortino >= 1,
                         "fa-shield",     T["accent2"]),
                kpi_card("Alpha (ann.)",  f"{alpha:+.1f}%",
                         "vs SPY bench",  alpha >= 0,
                         "fa-star",
                         T["accent3"] if alpha >= 0 else T["danger"]),
                kpi_card("Win Rate",      f"{win_rate:.1f}%",
                         f"{pf:.2f}:1 payoff", win_rate >= 50,
                         "fa-trophy",     T["warning"]),
                kpi_card("Avg Trade P&L", f"${avg_pnl:+,.0f}",
                         f"{num_trades} trades", avg_pnl >= 0,
                         "fa-hand-holding-dollar",
                         T["accent"] if avg_pnl >= 0 else T["danger"]),
            ]

            run = data.get("run_period", {})
            strategy_names = ", ".join(data["strategies"].keys())
            status = [
                html.I(className="fa-solid fa-circle-check",
                       style={"color": T["success"], "fontSize": "10px"}),
                html.Span(
                    f"백테스팅 결과 로드됨: {run.get('start','?')} ~ "
                    f"{run.get('end','?')}  |  전략: {strategy_names}"
                ),
            ]

        else:
            kpis = [
                kpi_card("Ann. Return",   "24.7%",  "3Y CAGR",       True, "fa-percent",             T["success"]),
                kpi_card("Sharpe",        "1.84",   "vs 0.93 SPY",   True, "fa-bolt",                T["accent"]),
                kpi_card("Sortino",       "2.31",   "Downside adj.", True, "fa-shield",              T["accent2"]),
                kpi_card("Alpha (ann.)",  "+11.3%", "vs SPY bench",  True, "fa-star",                T["accent3"]),
                kpi_card("Win Rate",      "58.4%",  "3.2:1 payoff",  True, "fa-trophy",              T["warning"]),
                kpi_card("Avg Trade P&L", "+$847",  "120 trades",    True, "fa-hand-holding-dollar", T["accent"]),
            ]
            label = "백테스팅 결과 없음" if data is None else "데이터 구조 오류"
            status = [
                html.I(className="fa-solid fa-circle-xmark",
                       style={"color": T["warning"], "fontSize": "10px"}),
                html.Span(f"{label} — MOCK 데이터 표시 중"),
            ]

        return kpis, status

    # Cumulative return / Rolling Sharpe chart
    @app.callback(
        Output("perf-cumret-chart", "figure"),
        [Input("interval-30s", "n_intervals"),
         Input("backtest-data-store", "data")],
    )
    def update_cumret(n, data):
        strat = _get_primary_strategy(data)
        fig   = go.Figure()

        if strat and strat.get("rolling_sharpe"):
            rs     = strat["rolling_sharpe"]
            dates  = [pd.Timestamp(d) for d in rs.keys()]
            values = list(rs.values())

            fig.add_trace(go.Scatter(
                x=dates, y=values,
                mode="lines", name="Rolling Sharpe (60d)",
                line=dict(color=T["accent"], width=2),
                fill="tozeroy", fillcolor=rgba(T["accent"], 0.07),
                hovertemplate="%{x|%Y-%m-%d}<br>Sharpe: %{y:.2f}<extra></extra>",
            ))
            fig.add_hline(y=0, line=dict(color=T["border"], width=1, dash="dot"))
            fig.add_hline(y=1, line=dict(color=T["success"], width=1, dash="dash"),
                          annotation_text="Sharpe = 1",
                          annotation_font_size=9,
                          annotation_font_color=T["text_secondary"])
            apply_base_layout(fig, title="Rolling Sharpe Ratio (60d window)")
            fig.update_layout(yaxis=dict(title="Sharpe Ratio"), hovermode="x unified")

        else:
            d = _mock_perf_data()
            fig.add_trace(go.Scatter(
                x=d["dates"], y=d["port_cum"] * 100,
                mode="lines", name="Portfolio",
                line=dict(color=T["accent"], width=2),
                fill="tozeroy", fillcolor=rgba(T["accent"], 0.07),
                hovertemplate="%{x|%Y-%m-%d}<br>Portfolio: %{y:.1f}%<extra></extra>",
            ))
            fig.add_trace(go.Scatter(
                x=d["dates"], y=d["spy_cum"] * 100,
                mode="lines", name="SPY",
                line=dict(color=T["text_secondary"], width=1.5, dash="dot"),
                hovertemplate="%{x|%Y-%m-%d}<br>SPY: %{y:.1f}%<extra></extra>",
            ))
            fig.add_trace(go.Scatter(
                x=list(d["dates"]) + list(d["dates"])[::-1],
                y=list(d["port_cum"] * 100) + list(d["spy_cum"] * 100)[::-1],
                fill="toself", fillcolor=rgba(T["success"], 0.05),
                line=dict(color="rgba(0,0,0,0)"),
                name="Alpha", hoverinfo="skip",
            ))
            apply_base_layout(fig, title="Cumulative Return (%) [MOCK]")
            fig.update_layout(yaxis=dict(ticksuffix="%"), hovermode="x unified")

        return fig

    # Annual / total returns bar chart
    @app.callback(
        Output("perf-yearly-chart", "figure"),
        [Input("interval-30s", "n_intervals"),
         Input("backtest-data-store", "data")],
    )
    def update_yearly(n, data):
        strat = _get_primary_strategy(data)
        fig   = go.Figure()

        if strat:
            ret       = strat.get("returns", {})
            bench     = strat.get("benchmark", {})
            total_ret = ret.get("total_return", 0)          # already in %
            bench_ret = bench.get("benchmark_return", 0) * 100
            sname     = strat.get("strategy_name", "Strategy").upper()
            run       = data.get("run_period", {})
            label     = f"{run.get('start','?')} ~ {run.get('end','?')}"

            cs = T["success"] if total_ret >= 0 else T["danger"]
            cb = T["success"] if bench_ret >= 0 else T["danger"]

            fig.add_trace(go.Bar(
                x=[sname, "SPY"],
                y=[total_ret, bench_ret],
                marker=dict(
                    color=[rgba(cs, 0.7), rgba(cb, 0.4)],
                    line=dict(color=[cs, cb], width=1.5),
                ),
                text=[f"{total_ret:+.1f}%", f"{bench_ret:+.1f}%"],
                textposition="outside",
                textfont=dict(size=11, color=T["text_secondary"]),
                hovertemplate="<b>%{x}</b><br>Return: %{y:+.1f}%<extra></extra>",
            ))
            fig.add_hline(y=0, line=dict(color=T["border"], width=1))
            apply_base_layout(fig, title=f"Total Return: {label}")
            fig.update_layout(yaxis=dict(ticksuffix="%"), bargap=0.4)

        else:
            d      = _mock_perf_data()
            yearly = d["yearly"]
            years  = [str(y.year) for y in yearly.index]
            vals   = yearly.values * 100
            colors = [T["success"] if v >= 0 else T["danger"] for v in vals]

            fig.add_trace(go.Bar(
                x=years, y=vals,
                marker=dict(
                    color=[rgba(c, 0.7) for c in colors],
                    line=dict(color=colors, width=1.5),
                ),
                text=[f"{v:+.1f}%" for v in vals],
                textposition="outside",
                textfont=dict(size=11, color=T["text_secondary"]),
                hovertemplate="<b>%{x}</b><br>Return: %{y:+.1f}%<extra></extra>",
            ))
            fig.add_hline(y=0, line=dict(color=T["border"], width=1))
            apply_base_layout(fig, title="Annual Return (%) [MOCK]")
            fig.update_layout(yaxis=dict(ticksuffix="%"), bargap=0.25)

        return fig

    # Monthly heatmap (always mock — no monthly breakdown in JSON)
    @app.callback(
        Output("perf-heatmap-chart", "figure"),
        [Input("interval-30s", "n_intervals"),
         Input("backtest-data-store", "data")],
    )
    def update_heatmap(n, data):
        perf  = _mock_perf_data()
        pivot = perf["pivot"]
        z     = pivot.values * 100
        years = [str(y) for y in pivot.index]
        months_labels = [MONTHS[m-1] for m in pivot.columns]
        text  = [[f"{v:+.1f}%" if not np.isnan(v) else "" for v in row] for row in z]

        fig = go.Figure(go.Heatmap(
            z=z, x=months_labels, y=years,
            text=text, texttemplate="%{text}",
            textfont=dict(size=9, color="white"),
            colorscale=[
                [0.0,  "#8b0000"],
                [0.35, T["danger"]],
                [0.45, "#2d1b35"],
                [0.5,  T["bg_card"]],
                [0.55, "#1b2d1f"],
                [0.65, T["success"]],
                [1.0,  "#006400"],
            ],
            zmid=0,
            colorbar=dict(
                thickness=10, len=0.8,
                tickfont=dict(size=8, color=T["text_secondary"]),
                ticksuffix="%",
                outlinecolor=T["border"],
            ),
            hovertemplate="<b>%{y} %{x}</b><br>Return: %{z:+.1f}%<extra></extra>",
        ))
        apply_base_layout(fig)
        fig.update_layout(
            xaxis=dict(side="top"),
            margin=dict(l=40, r=60, t=30, b=10),
        )
        return fig

    # Trade history / summary table
    @app.callback(
        Output("perf-trades-table", "children"),
        [Input("interval-30s", "n_intervals"),
         Input("backtest-data-store", "data")],
    )
    def update_trades(n, data):
        strat = _get_primary_strategy(data)

        if strat:
            tr = strat.get("trades", {})
            dd = strat.get("drawdown", {})

            stats = [
                ("거래 수",       f"{tr.get('num_trades', 0):,}"),
                ("승률",          f"{tr.get('win_rate', 0)*100:.1f}%"),
                ("Profit Factor", f"{tr.get('profit_factor', 0):.2f}"),
                ("평균 수익",     f"${tr.get('avg_win', 0):+,.0f}"),
                ("평균 손실",     f"${tr.get('avg_loss', 0):+,.0f}"),
                ("최대 수익",     f"${tr.get('largest_win', 0):,.0f}"),
                ("최대 손실",     f"${tr.get('largest_loss', 0):,.0f}"),
                ("Expectancy",    f"${tr.get('expectancy', 0):+,.0f}"),
                ("평균 보유일",   f"{tr.get('avg_holding_days', 0):.1f}d"),
                ("최대 낙폭",     f"{dd.get('max_drawdown', 0)*100:.2f}%"),
                ("낙폭 기간",     f"{dd.get('max_drawdown_duration_days', 0)}d"),
                ("총 수수료",     f"${tr.get('total_commission', 0):,.0f}"),
            ]
            rows = [
                html.Tr([
                    html.Td(label, style={
                        "color": T["text_secondary"], "fontSize": "10px",
                        "letterSpacing": "0.5px", "paddingRight": "12px",
                        "padding": "5px 12px 5px 6px",
                    }),
                    html.Td(value, style={
                        "color": T["text_primary"], "fontSize": "12px",
                        "fontWeight": "600", "textAlign": "right",
                        "padding": "5px 6px",
                    }),
                ], style={"borderBottom": f"1px solid {T['border']}20"})
                for label, value in stats
            ]
            return html.Table(
                html.Tbody(rows),
                style={
                    "width": "100%",
                    "fontFamily": "'IBM Plex Mono', monospace",
                    "fontSize": "12px",
                    "color": T["text_primary"],
                    "borderCollapse": "collapse",
                },
            )

        # Fallback: mock trade history
        trades = _mock_trades()[:12]
        rows   = []
        for t in trades:
            side_color = T["success"] if t["side"] == "BUY" else T["danger"]
            pnl_color  = T["success"] if t["pnl"] >= 0 else T["danger"]
            rows.append(html.Tr([
                html.Td(t["dt"].strftime("%m/%d %H:%M"),
                        style={"color": T["text_dim"], "fontSize": "10px"}),
                html.Td(html.Span(t["ticker"],
                        style={"color": T["accent"], "fontWeight": "600",
                               "letterSpacing": "1px"})),
                html.Td(html.Span(t["side"], style={
                    "background":   rgba(side_color, 0.12),
                    "border":       f"1px solid {side_color}40",
                    "color":        side_color,
                    "fontSize":     "9px",
                    "fontWeight":   "700",
                    "letterSpacing":"1px",
                    "padding":      "2px 6px",
                    "borderRadius": "3px",
                })),
                html.Td(f"{t['qty']:,}",        style={"textAlign": "right"}),
                html.Td(f"${t['price']:,.2f}",  style={"textAlign": "right",
                        "color": T["text_secondary"]}),
                html.Td(f"{'+' if t['pnl']>=0 else ''}${abs(t['pnl']):,.0f}",
                        style={"textAlign": "right", "color": pnl_color,
                               "fontWeight": "600"}),
            ], style={"borderBottom": f"1px solid {T['border']}20"}))

        header = html.Tr([
            html.Th(h, style={
                "color": T["text_secondary"], "fontSize": "9px",
                "letterSpacing": "1.5px", "textTransform": "uppercase",
                "padding": "6px 6px",
                "textAlign": "right" if i > 2 else "left",
                "borderBottom": f"1px solid {T['border']}",
            })
            for i, h in enumerate(["TIME", "TICKER", "SIDE", "QTY", "PRICE", "P&L"])
        ])
        return html.Table([
            html.Thead(header),
            html.Tbody(rows),
        ], style={
            "width": "100%",
            "fontFamily": "'IBM Plex Mono', monospace",
            "fontSize": "12px",
            "color": T["text_primary"],
            "borderCollapse": "collapse",
        })
