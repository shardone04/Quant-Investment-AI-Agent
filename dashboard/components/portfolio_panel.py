from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import dash
from dash import dcc, html, Input, Output, dash_table
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dashboard.components.shared import (
    T, NumpyEncoder, card, section_title, kpi_card, apply_base_layout, rgba
)

# ── Mock data helpers ─────────────────────────────────────────────────────────

def _mock_pnl_series(days: int = 252) -> pd.DataFrame:
    np.random.seed(42)
    dates  = pd.date_range(end=datetime.today(), periods=days, freq="B")
    rets   = np.random.normal(0.0008, 0.012, days)
    cum    = (1 + rets).cumprod()
    dd     = cum / np.maximum.accumulate(cum) - 1
    return pd.DataFrame({"date": dates, "cumret": cum - 1, "drawdown": dd, "ret": rets})


def _mock_positions() -> list[dict]:
    tickers = ["AAPL","MSFT","NVDA","AMZN","GOOGL","META","TSLA","AVGO","JPM","V"]
    np.random.seed(7)
    rows = []
    for tkr in tickers:
        qty   = int(np.random.randint(10, 500))
        avg   = round(np.random.uniform(80, 600), 2)
        cur   = round(avg * (1 + np.random.normal(0.05, 0.15)), 2)
        pnl   = round((cur - avg) * qty, 2)
        pnl_p = round((cur - avg) / avg * 100, 2)
        weight= round(np.random.uniform(2, 15), 2)
        rows.append({"ticker": tkr, "qty": qty, "avg_cost": avg,
                     "price": cur, "pnl": pnl, "pnl_pct": pnl_p, "weight": weight})
    total_w = sum(r["weight"] for r in rows)
    for r in rows:
        r["weight"] = round(r["weight"] / total_w * 100, 2)
    return rows


# ── Layout ────────────────────────────────────────────────────────────────────

def create_portfolio_panel() -> html.Div:
    return html.Div([
        # KPI row
        html.Div([
            kpi_card("Total NAV",     "$2,847,392",  "+$23,841 today", True,  "fa-vault",         T["accent"]),
            kpi_card("Total Return",  "+18.47%",     "+2.3% MoM",      True,  "fa-arrow-trend-up",T["success"]),
            kpi_card("Sharpe Ratio",  "1.84",        "vs 1.21 bench",  True,  "fa-bolt",          T["accent2"]),
            kpi_card("Max Drawdown",  "-7.32%",      "Current: -1.2%", True,  "fa-arrow-trend-down", T["warning"]),
            kpi_card("Active Pos.",   "10 / 15",     "5 slots free",   True,  "fa-layer-group",   T["accent"]),
            kpi_card("Beta",          "0.73",        "Low market exp.", True, "fa-wave-square",   T["accent2"]),
        ], style={"display": "grid", "gridTemplateColumns": "repeat(6, 1fr)",
                  "gap": "12px", "marginBottom": "16px"}),

        # Row 2: cumulative return chart + allocation donut
        html.Div([
            card([
                section_title("Cumulative P&L", "fa-chart-area", T["accent"]),
                dcc.Graph(id="port-pnl-chart",
                          config={"displayModeBar": False},
                          style={"height": "280px"}),
            ], style={"flex": "2"}),

            card([
                section_title("Allocation", "fa-chart-pie", T["accent2"]),
                dcc.Graph(id="port-alloc-chart",
                          config={"displayModeBar": False},
                          style={"height": "280px"}),
            ], style={"flex": "1"}),
        ], style={"display": "flex", "gap": "14px", "marginBottom": "16px"}),

        # Row 3: positions table
        card([
            section_title("Positions", "fa-table-list", T["accent"]),
            html.Div(id="port-positions-table"),
        ]),
    ], id="portfolio-panel")


# ── Callbacks ─────────────────────────────────────────────────────────────────

def register_portfolio_callbacks(app: dash.Dash):

    @app.callback(
        Output("port-pnl-chart", "figure"),
        Input("interval-30s", "n_intervals"),
    )
    def update_pnl_chart(n):
        df = _mock_pnl_series()

        fig = go.Figure()

        # Filled area under cumret
        fig.add_trace(go.Scatter(
            x=df["date"], y=df["cumret"] * 100,
            mode="lines", name="Portfolio",
            line=dict(color=T["accent"], width=2),
            fill="tozeroy",
            fillcolor=rgba(T["accent"], 0.08),
        ))

        # Benchmark (SPY ~10% annual)
        spy = np.linspace(0, 10, len(df))
        fig.add_trace(go.Scatter(
            x=df["date"], y=spy,
            mode="lines", name="SPY",
            line=dict(color=T["text_secondary"], width=1, dash="dot"),
        ))

        # Drawdown on secondary y
        fig.add_trace(go.Scatter(
            x=df["date"], y=df["drawdown"] * 100,
            mode="lines", name="Drawdown",
            line=dict(color=T["danger"], width=1),
            yaxis="y2", fill="tozeroy",
            fillcolor=rgba(T["danger"], 0.05),
        ))

        apply_base_layout(fig, title="Cumulative Return (%)")
        fig.update_layout(
            yaxis2=dict(overlaying="y", side="right", showgrid=False,
                        tickfont=dict(size=9, color=T["danger"]),
                        ticksuffix="%"),
            yaxis=dict(ticksuffix="%", gridcolor=T["grid"]),
            hovermode="x unified",
        )
        return fig

    @app.callback(
        Output("port-alloc-chart", "figure"),
        Input("interval-30s", "n_intervals"),
    )
    def update_alloc(n):
        positions = _mock_positions()
        labels  = [p["ticker"] for p in positions]
        weights = [p["weight"] for p in positions]

        colors = [
            T["accent"], T["accent2"], T["accent3"], T["warning"],
            "#ff6b9d", "#c77dff", "#48cae4", "#ffd166", "#06d6a0", "#ef476f"
        ]

        fig = go.Figure(go.Pie(
            labels=labels, values=weights,
            hole=0.65,
            marker=dict(colors=colors[:len(labels)],
                        line=dict(color=T["bg_primary"], width=2)),
            textfont=dict(size=10, color=T["text_primary"]),
            textposition="inside",
            hovertemplate="<b>%{label}</b><br>Weight: %{value:.1f}%<extra></extra>",
        ))
        apply_base_layout(fig)
        fig.update_layout(
            showlegend=True,
            legend=dict(font=dict(size=9), orientation="v",
                        x=1.0, y=0.5, xanchor="left"),
            annotations=[dict(
                text=f"<b>10</b><br><span style='font-size:9px'>Positions</span>",
                x=0.5, y=0.5, showarrow=False, align="center",
                font=dict(color=T["text_primary"], size=13),
            )],
        )
        return fig

    @app.callback(
        Output("port-positions-table", "children"),
        Input("interval-30s", "n_intervals"),
    )
    def update_positions(n):
        positions = _mock_positions()
        rows = []
        for p in positions:
            pnl_color = T["success"] if p["pnl"] >= 0 else T["danger"]
            pnl_sign  = "+" if p["pnl"] >= 0 else ""
            rows.append(html.Tr([
                html.Td(html.Span(p["ticker"], style={"color": T["accent"],
                        "fontWeight": "600", "letterSpacing": "1px"})),
                html.Td(f"{p['qty']:,}", style={"textAlign": "right"}),
                html.Td(f"${p['avg_cost']:,.2f}", style={"textAlign": "right",
                        "color": T["text_secondary"]}),
                html.Td(f"${p['price']:,.2f}", style={"textAlign": "right"}),
                html.Td(f"{pnl_sign}${abs(p['pnl']):,.0f}",
                        style={"textAlign": "right", "color": pnl_color, "fontWeight": "600"}),
                html.Td(
                    html.Span(f"{'+' if p['pnl_pct']>=0 else ''}{p['pnl_pct']:.2f}%",
                              style={"color": pnl_color,
                                     "background": rgba(pnl_color, 0.1),
                                     "padding": "2px 8px", "borderRadius": "3px",
                                     "fontSize": "11px"}),
                    style={"textAlign": "right"}
                ),
                html.Td([
                    html.Div(style={
                        "height": "6px", "borderRadius": "3px",
                        "background": f"linear-gradient(90deg, {T['accent2']} 0%, {T['accent']})",
                        "width": f"{min(p['weight']*4, 100)}%",
                        "display": "inline-block", "verticalAlign": "middle",
                        "marginRight": "6px",
                    }),
                    html.Span(f"{p['weight']:.1f}%", style={"fontSize": "10px",
                              "color": T["text_secondary"]}),
                ], style={"display": "flex", "alignItems": "center"}),
            ], style={"borderBottom": f"1px solid {T['border']}20",
                      "transition": "background 0.2s"}))

        header = html.Tr([
            html.Th(h, style={"color": T["text_secondary"], "fontSize": "9px",
                               "letterSpacing": "1.5px", "fontWeight": "600",
                               "textTransform": "uppercase",
                               "padding": "8px 6px", "textAlign": "right" if i > 0 else "left",
                               "borderBottom": f"1px solid {T['border']}"})
            for i, h in enumerate(["TICKER","QTY","AVG COST","LAST","P&L","P&L %","WEIGHT"])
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
