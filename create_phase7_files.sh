#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

mkdir -p "dashboard/components"

cat > "dashboard/app.py" << 'EOF_DASHBOARD_APP_PY'
from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import dash
from dash import dcc, html, Input, Output, State, callback_context
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings("ignore")

# ── NumpyEncoder ──────────────────────────────────────────────────────────────
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, pd.Timestamp):
            return obj.isoformat()
        if isinstance(obj, datetime):
            return obj.isoformat()
        return super().default(obj)

# ── Theme Constants ───────────────────────────────────────────────────────────
THEME = {
    "bg_primary":    "#0a0e1a",
    "bg_card":       "#1a1f35",
    "bg_card2":      "#141828",
    "accent":        "#00d4ff",
    "accent2":       "#7b61ff",
    "accent3":       "#00ff88",
    "danger":        "#ff4d6d",
    "warning":       "#ffb830",
    "success":       "#00ff88",
    "text_primary":  "#e8eaf6",
    "text_secondary":"#8892b0",
    "border":        "#2a3050",
    "grid":          "#1e2440",
}

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="'IBM Plex Mono', 'Courier New', monospace", color=THEME["text_primary"]),
    xaxis=dict(gridcolor=THEME["grid"], zerolinecolor=THEME["border"], tickfont=dict(size=10)),
    yaxis=dict(gridcolor=THEME["grid"], zerolinecolor=THEME["border"], tickfont=dict(size=10)),
    margin=dict(l=40, r=20, t=35, b=30),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10)),
    hoverlabel=dict(bgcolor=THEME["bg_card2"], bordercolor=THEME["border"],
                    font=dict(family="'IBM Plex Mono', monospace", color=THEME["text_primary"])),
)

# ── App Init ──────────────────────────────────────────────────────────────────
app = dash.Dash(
    __name__,
    external_stylesheets=[
        dbc.themes.CYBORG,
        "https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@300;400;500;600&family=Orbitron:wght@700;900&display=swap",
        "https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css",
    ],
    title="QuantAI Dashboard",
    update_title=None,
    suppress_callback_exceptions=True,
)
server = app.server

# ── Import Panels ─────────────────────────────────────────────────────────────
from dashboard.components.portfolio_panel  import create_portfolio_panel,  register_portfolio_callbacks
from dashboard.components.strategy_panel   import create_strategy_panel,   register_strategy_callbacks
from dashboard.components.risk_panel       import create_risk_panel,        register_risk_callbacks
from dashboard.components.performance_panel import create_performance_panel, register_performance_callbacks
from dashboard.components.ai_panel         import create_ai_panel,          register_ai_callbacks

# ── Header ────────────────────────────────────────────────────────────────────
def create_header():
    return html.Div([
        # Left: logo + title
        html.Div([
            html.Div([
                html.I(className="fa-solid fa-chart-line",
                       style={"color": THEME["accent"], "fontSize": "22px", "marginRight": "10px"}),
                html.Span("QUANT", style={"color": THEME["accent"],
                          "fontFamily": "Orbitron", "fontSize": "20px", "fontWeight": "900",
                          "letterSpacing": "4px"}),
                html.Span("AI", style={"color": THEME["accent2"],
                          "fontFamily": "Orbitron", "fontSize": "20px", "fontWeight": "900",
                          "letterSpacing": "4px", "marginLeft": "2px"}),
                html.Span(" DASHBOARD", style={"color": THEME["text_secondary"],
                          "fontFamily": "Orbitron", "fontSize": "12px", "fontWeight": "700",
                          "letterSpacing": "3px", "marginLeft": "8px", "opacity": "0.7"}),
            ], style={"display": "flex", "alignItems": "center"}),
        ], style={"flex": "1"}),

        # Center: status badges
        html.Div([
            _status_badge("LIVE", THEME["success"], "fa-circle"),
            _status_badge("CLAUDE AI", THEME["accent"], "fa-robot"),
            _status_badge("PHASE 7", THEME["accent2"], "fa-layer-group"),
        ], style={"display": "flex", "gap": "12px", "alignItems": "center"}),

        # Right: clock + refresh
        html.Div([
            html.Div(id="header-clock",
                     style={"fontFamily": "'IBM Plex Mono', monospace", "fontSize": "13px",
                            "color": THEME["text_secondary"], "letterSpacing": "2px"}),
            html.Div([
                html.I(className="fa-solid fa-arrows-rotate",
                       style={"color": THEME["accent"], "fontSize": "12px", "marginRight": "5px"}),
                html.Span("AUTO REFRESH 30s", style={"fontSize": "10px",
                          "color": THEME["text_secondary"], "letterSpacing": "1px"}),
            ], style={"display": "flex", "alignItems": "center"}),
        ], style={"display": "flex", "flexDirection": "column",
                  "alignItems": "flex-end", "gap": "4px"}),
    ], style={
        "display": "flex", "alignItems": "center", "justifyContent": "space-between",
        "padding": "14px 28px",
        "background": f"linear-gradient(90deg, {THEME['bg_card']} 0%, #0f1526 100%)",
        "borderBottom": f"1px solid {THEME['border']}",
        "boxShadow": f"0 4px 30px rgba(0,212,255,0.05)",
        "position": "sticky", "top": "0", "zIndex": "1000",
    })


def _status_badge(label, color, icon):
    return html.Div([
        html.I(className=f"fa-solid {icon}",
               style={"fontSize": "8px", "color": color, "marginRight": "5px",
                      "animation": "pulse 2s infinite"}),
        html.Span(label, style={"fontSize": "10px", "color": color,
                                "fontFamily": "'IBM Plex Mono', monospace",
                                "letterSpacing": "1.5px", "fontWeight": "600"}),
    ], style={
        "display": "flex", "alignItems": "center",
        "padding": "4px 10px",
        "background": f"rgba({_hex_to_rgb(color)}, 0.1)",
        "border": f"1px solid {color}40",
        "borderRadius": "3px",
    })


def _hex_to_rgb(hex_color: str) -> str:
    h = hex_color.lstrip("#")
    return ", ".join(str(int(h[i:i+2], 16)) for i in (0, 2, 4))


# ── Nav Tabs ──────────────────────────────────────────────────────────────────
def create_nav_tabs():
    tabs = [
        ("portfolio",   "fa-briefcase",     "PORTFOLIO"),
        ("strategy",    "fa-brain",         "STRATEGY"),
        ("risk",        "fa-shield-halved", "RISK"),
        ("performance", "fa-chart-bar",     "PERFORMANCE"),
        ("ai",          "fa-robot",         "AI INSIGHTS"),
    ]
    return html.Div([
        html.Div([
            html.Button([
                html.I(className=f"fa-solid {icon}",
                       style={"marginRight": "7px", "fontSize": "12px"}),
                html.Span(label, style={"letterSpacing": "1.5px", "fontSize": "11px"}),
            ],
            id=f"tab-{key}",
            n_clicks=0,
            style=_tab_style(key == "portfolio"),
            ) for key, icon, label in tabs
        ], style={"display": "flex", "gap": "2px", "alignItems": "center"}),
    ], style={
        "padding": "10px 28px",
        "background": THEME["bg_card2"],
        "borderBottom": f"1px solid {THEME['border']}",
    })


def _tab_style(active: bool = False) -> dict:
    return {
        "padding": "8px 18px",
        "fontFamily": "'IBM Plex Mono', monospace",
        "fontWeight": "600",
        "fontSize": "11px",
        "letterSpacing": "1.5px",
        "color": THEME["accent"] if active else THEME["text_secondary"],
        "background": f"rgba(0,212,255,0.08)" if active else "transparent",
        "border": f"1px solid {THEME['accent']}60" if active else f"1px solid transparent",
        "borderRadius": "4px",
        "cursor": "pointer",
        "transition": "all 0.2s ease",
    }


# ── Layout ────────────────────────────────────────────────────────────────────
app.layout = html.Div([
    # Global intervals
    dcc.Interval(id="interval-30s",  interval=30_000,  n_intervals=0),
    dcc.Interval(id="interval-1s",   interval=1_000,   n_intervals=0),
    dcc.Store(id="active-tab-store", data="portfolio"),

    # Inline global CSS
    html.Style("""
        @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.3} }
        @keyframes glow  { 0%,100%{box-shadow:0 0 5px rgba(0,212,255,0.3)}
                           50%{box-shadow:0 0 20px rgba(0,212,255,0.6)} }
        @keyframes scanline { 0%{transform:translateY(-100%)} 100%{transform:translateY(100vh)} }
        ::-webkit-scrollbar { width:6px; height:6px; }
        ::-webkit-scrollbar-track { background:#0a0e1a; }
        ::-webkit-scrollbar-thumb { background:#2a3050; border-radius:3px; }
        ::-webkit-scrollbar-thumb:hover { background:#00d4ff40; }
        * { box-sizing: border-box; }
        body { background-color: #0a0e1a !important; margin:0; }
        .tab-active { color: #00d4ff !important; }
    """),

    create_header(),
    create_nav_tabs(),

    # Main content area
    html.Div(id="main-content", style={
        "padding": "20px 28px",
        "background": THEME["bg_primary"],
        "minHeight": "calc(100vh - 120px)",
    }),

], style={"background": THEME["bg_primary"], "minHeight": "100vh",
          "fontFamily": "'IBM Plex Mono', monospace"})


# ── Callbacks ─────────────────────────────────────────────────────────────────
@app.callback(Output("header-clock", "children"),
              Input("interval-1s", "n_intervals"))
def update_clock(n):
    now = datetime.now()
    return now.strftime("%Y-%m-%d  %H:%M:%S")


@app.callback(
    Output("active-tab-store", "data"),
    [Input(f"tab-{k}", "n_clicks") for k in ["portfolio","strategy","risk","performance","ai"]],
    State("active-tab-store", "data"),
    prevent_initial_call=True,
)
def switch_tab(*args):
    ctx = callback_context
    if not ctx.triggered:
        return "portfolio"
    btn_id = ctx.triggered[0]["prop_id"].split(".")[0]
    return btn_id.replace("tab-", "")


@app.callback(Output("main-content", "children"),
              Input("active-tab-store", "data"))
def render_tab(tab):
    panels = {
        "portfolio":   create_portfolio_panel,
        "strategy":    create_strategy_panel,
        "risk":        create_risk_panel,
        "performance": create_performance_panel,
        "ai":          create_ai_panel,
    }
    return panels.get(tab, create_portfolio_panel)()


# Register all panel callbacks
register_portfolio_callbacks(app)
register_strategy_callbacks(app)
register_risk_callbacks(app)
register_performance_callbacks(app)
register_ai_callbacks(app)


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=8050)
EOF_DASHBOARD_APP_PY

cat > "dashboard/components/shared.py" << 'EOF_DASHBOARD_COMPONENTS_SHARED_PY'
from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import json
import numpy as np
import pandas as pd
from datetime import datetime
from dash import html
import plotly.graph_objects as go

# ── NumpyEncoder ──────────────────────────────────────────────────────────────
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):   return int(obj)
        if isinstance(obj, np.floating):  return float(obj)
        if isinstance(obj, np.ndarray):   return obj.tolist()
        if isinstance(obj, pd.Timestamp): return obj.isoformat()
        if isinstance(obj, datetime):     return obj.isoformat()
        return super().default(obj)


# ── Theme ─────────────────────────────────────────────────────────────────────
T = {
    "bg_primary":    "#0a0e1a",
    "bg_card":       "#1a1f35",
    "bg_card2":      "#141828",
    "bg_card3":      "#0f1424",
    "accent":        "#00d4ff",
    "accent2":       "#7b61ff",
    "accent3":       "#00ff88",
    "danger":        "#ff4d6d",
    "warning":       "#ffb830",
    "success":       "#00ff88",
    "text_primary":  "#e8eaf6",
    "text_secondary":"#8892b0",
    "text_dim":      "#4a5280",
    "border":        "#2a3050",
    "grid":          "#1e2440",
}

BASE_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="'IBM Plex Mono', 'Courier New', monospace", color=T["text_primary"], size=11),
    xaxis=dict(gridcolor=T["grid"], zerolinecolor=T["border"],
               tickfont=dict(size=9, color=T["text_secondary"])),
    yaxis=dict(gridcolor=T["grid"], zerolinecolor=T["border"],
               tickfont=dict(size=9, color=T["text_secondary"])),
    margin=dict(l=42, r=18, t=36, b=28),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=9), orientation="h",
                y=1.05, x=0),
    hoverlabel=dict(bgcolor=T["bg_card2"], bordercolor=T["border"],
                    font=dict(family="'IBM Plex Mono', monospace", color=T["text_primary"])),
    colorway=[T["accent"], T["accent2"], T["accent3"], T["warning"], T["danger"]],
)


# ── UI Helpers ────────────────────────────────────────────────────────────────
def card(children, style: dict | None = None, **kwargs):
    """Styled dark card container."""
    base = {
        "background": T["bg_card"],
        "border": f"1px solid {T['border']}",
        "borderRadius": "6px",
        "padding": "16px",
        "boxShadow": "0 4px 24px rgba(0,0,0,0.4)",
    }
    if style:
        base.update(style)
    return html.Div(children, style=base, **kwargs)


def section_title(text: str, icon: str = "", color: str | None = None) -> html.Div:
    color = color or T["accent"]
    return html.Div([
        html.I(className=f"fa-solid {icon}",
               style={"color": color, "marginRight": "8px", "fontSize": "12px"}) if icon else None,
        html.Span(text, style={
            "fontFamily": "'IBM Plex Mono', monospace",
            "fontSize": "11px", "fontWeight": "600",
            "letterSpacing": "2px", "color": color, "textTransform": "uppercase",
        }),
        html.Div(style={
            "flex": "1", "height": "1px", "marginLeft": "12px",
            "background": f"linear-gradient(90deg, {color}40 0%, transparent 100%)",
        }),
    ], style={"display": "flex", "alignItems": "center", "marginBottom": "14px"})


def kpi_card(label: str, value: str, delta: str = "", delta_pos: bool = True,
             icon: str = "", color: str | None = None, style: dict | None = None) -> html.Div:
    color = color or T["accent"]
    delta_color = T["success"] if delta_pos else T["danger"]
    return html.Div([
        html.Div([
            html.I(className=f"fa-solid {icon}",
                   style={"color": color, "fontSize": "14px", "opacity": "0.8"}) if icon else None,
            html.Span(label, style={"fontSize": "9px", "color": T["text_secondary"],
                                    "letterSpacing": "1.5px", "textTransform": "uppercase",
                                    "marginLeft": "6px" if icon else "0"}),
        ], style={"display": "flex", "alignItems": "center", "marginBottom": "8px"}),
        html.Div(value, style={
            "fontSize": "22px", "fontWeight": "600", "color": T["text_primary"],
            "letterSpacing": "-0.5px", "lineHeight": "1",
        }),
        html.Div(delta, style={
            "fontSize": "11px", "color": delta_color, "marginTop": "4px",
            "fontWeight": "500",
        }) if delta else None,
    ], style={
        "background": T["bg_card"], "border": f"1px solid {T['border']}",
        "borderTop": f"2px solid {color}",
        "borderRadius": "6px", "padding": "14px 16px",
        **(style or {}),
    })


def apply_base_layout(fig: go.Figure, title: str = "", **overrides) -> go.Figure:
    layout = dict(**BASE_LAYOUT)
    layout.update(overrides)
    if title:
        layout["title"] = dict(text=title, font=dict(size=12, color=T["text_secondary"]),
                               x=0.0, xanchor="left")
    fig.update_layout(**layout)
    return fig


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))


def rgba(hex_color: str, alpha: float) -> str:
    r, g, b = hex_to_rgb(hex_color)
    return f"rgba({r},{g},{b},{alpha})"
EOF_DASHBOARD_COMPONENTS_SHARED_PY

cat > "dashboard/components/portfolio_panel.py" << 'EOF_DASHBOARD_COMPONENTS_PORTFOLIO_PANEL_PY'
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
EOF_DASHBOARD_COMPONENTS_PORTFOLIO_PANEL_PY

cat > "dashboard/components/strategy_panel.py" << 'EOF_DASHBOARD_COMPONENTS_STRATEGY_PANEL_PY'
from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import dash
from dash import dcc, html, Input, Output
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dashboard.components.shared import (
    T, NumpyEncoder, card, section_title, kpi_card, apply_base_layout, rgba
)

# ── Mock data ─────────────────────────────────────────────────────────────────

STRATEGIES = ["Momentum", "Mean Rev", "Factor", "ML/DL", "Ensemble"]

REGIMES = {
    "Bull":     {"color": T["success"],  "icon": "fa-arrow-trend-up",  "desc": "Risk-On"},
    "Bear":     {"color": T["danger"],   "icon": "fa-arrow-trend-down", "desc": "Defensive"},
    "Sideways": {"color": T["warning"],  "icon": "fa-arrows-left-right","desc": "Neutral"},
    "Crisis":   {"color": "#ff2d55",     "icon": "fa-triangle-exclamation","desc": "Hedge"},
}

def _mock_strategy_data() -> dict:
    np.random.seed(int(datetime.now().second / 5))
    signals  = np.clip(np.random.normal(0.6, 0.2, len(STRATEGIES)), 0, 1).tolist()
    weights  = np.abs(np.random.normal(0.2, 0.1, len(STRATEGIES)))
    weights /= weights.sum()
    regime_conf = np.abs(np.random.normal(0.5, 0.2, len(REGIMES)))
    regime_conf /= regime_conf.sum()
    current_regime = np.random.choice(list(REGIMES.keys()),
                                       p=[0.45, 0.25, 0.20, 0.10])
    history = []
    for i in range(60):
        r = np.random.choice(list(REGIMES.keys()), p=[0.45, 0.25, 0.20, 0.10])
        history.append({
            "date": datetime.now() - timedelta(days=60 - i),
            "regime": r,
            "confidence": round(np.random.uniform(0.5, 0.95), 2),
        })
    return {
        "signals": signals,
        "weights": weights.tolist(),
        "regime": current_regime,
        "regime_conf": regime_conf.tolist(),
        "history": history,
    }


# ── Layout ────────────────────────────────────────────────────────────────────

def create_strategy_panel() -> html.Div:
    return html.Div([
        # Row 1: signal gauges + weights
        html.Div([
            card([
                section_title("Strategy Signal Strength", "fa-gauge-high", T["accent"]),
                dcc.Graph(id="strat-signals-chart",
                          config={"displayModeBar": False},
                          style={"height": "260px"}),
            ], style={"flex": "3"}),

            card([
                section_title("Claude AI Weights", "fa-robot", T["accent2"]),
                dcc.Graph(id="strat-weights-chart",
                          config={"displayModeBar": False},
                          style={"height": "260px"}),
            ], style={"flex": "2"}),
        ], style={"display": "flex", "gap": "14px", "marginBottom": "16px"}),

        # Row 2: regime display + confidence bars
        html.Div([
            card([
                section_title("Market Regime", "fa-globe", T["warning"]),
                html.Div(id="strat-regime-display"),
            ], style={"flex": "1"}),

            card([
                section_title("Regime Confidence", "fa-chart-bar", T["accent"]),
                dcc.Graph(id="strat-regime-conf-chart",
                          config={"displayModeBar": False},
                          style={"height": "200px"}),
            ], style={"flex": "2"}),

            card([
                section_title("Regime History (60d)", "fa-calendar-days", T["accent2"]),
                dcc.Graph(id="strat-regime-history",
                          config={"displayModeBar": False},
                          style={"height": "200px"}),
            ], style={"flex": "2"}),
        ], style={"display": "flex", "gap": "14px"}),
    ], id="strategy-panel")


# ── Callbacks ─────────────────────────────────────────────────────────────────

def register_strategy_callbacks(app: dash.Dash):

    @app.callback(
        Output("strat-signals-chart", "figure"),
        Input("interval-30s", "n_intervals"),
    )
    def update_signals(n):
        data = _mock_strategy_data()
        signals = data["signals"]

        colors = [T["accent"], T["accent2"], T["accent3"], T["warning"], "#c77dff"]

        fig = go.Figure()
        for i, (name, sig, col) in enumerate(zip(STRATEGIES, signals, colors)):
            # Gauge indicator
            fig.add_trace(go.Indicator(
                mode="gauge+number",
                value=round(sig * 100, 1),
                title=dict(text=name, font=dict(size=10, color=T["text_secondary"])),
                number=dict(suffix="%", font=dict(size=14, color=col)),
                gauge=dict(
                    axis=dict(range=[0, 100], tickwidth=1,
                              tickcolor=T["border"], tickfont=dict(size=8)),
                    bar=dict(color=col, thickness=0.6),
                    bgcolor=T["bg_card3"],
                    bordercolor=T["border"], borderwidth=1,
                    steps=[
                        dict(range=[0, 33],  color=rgba(T["danger"], 0.15)),
                        dict(range=[33, 66], color=rgba(T["warning"], 0.1)),
                        dict(range=[66, 100],color=rgba(T["success"], 0.1)),
                    ],
                    threshold=dict(
                        line=dict(color=col, width=2),
                        thickness=0.85, value=sig * 100,
                    ),
                ),
                domain=dict(x=[i / len(STRATEGIES), (i + 0.9) / len(STRATEGIES)],
                            y=[0, 1]),
            ))

        apply_base_layout(fig)
        fig.update_layout(margin=dict(l=10, r=10, t=30, b=10))
        return fig

    @app.callback(
        Output("strat-weights-chart", "figure"),
        Input("interval-30s", "n_intervals"),
    )
    def update_weights(n):
        data    = _mock_strategy_data()
        weights = data["weights"]
        colors  = [T["accent"], T["accent2"], T["accent3"], T["warning"], "#c77dff"]

        fig = go.Figure(go.Pie(
            labels=STRATEGIES, values=[round(w * 100, 1) for w in weights],
            hole=0.5,
            marker=dict(colors=colors, line=dict(color=T["bg_primary"], width=2)),
            textfont=dict(size=10),
            textposition="inside",
            hovertemplate="<b>%{label}</b><br>Weight: %{value:.1f}%<extra></extra>",
        ))
        apply_base_layout(fig)
        fig.update_layout(
            annotations=[dict(
                text="AI<br>Weights", x=0.5, y=0.5, showarrow=False,
                font=dict(size=12, color=T["text_primary"]), align="center",
            )],
            legend=dict(orientation="v", x=1.0, y=0.5, xanchor="left", font=dict(size=9)),
        )
        return fig

    @app.callback(
        Output("strat-regime-display", "children"),
        Input("interval-30s", "n_intervals"),
    )
    def update_regime(n):
        data   = _mock_strategy_data()
        regime = data["regime"]
        info   = REGIMES[regime]
        color  = info["color"]

        return html.Div([
            # Big regime indicator
            html.Div([
                html.I(className=f"fa-solid {info['icon']}",
                       style={"fontSize": "36px", "color": color,
                              "filter": f"drop-shadow(0 0 12px {color})"}),
            ], style={"textAlign": "center", "marginBottom": "12px", "marginTop": "10px"}),

            html.Div(regime.upper(), style={
                "fontFamily": "Orbitron, monospace", "fontSize": "28px",
                "fontWeight": "900", "color": color,
                "textAlign": "center", "letterSpacing": "4px",
                "textShadow": f"0 0 20px {color}60",
            }),

            html.Div(info["desc"], style={
                "textAlign": "center", "color": T["text_secondary"],
                "fontSize": "11px", "letterSpacing": "2px",
                "marginTop": "6px",
            }),

            html.Div(style={
                "height": "3px", "borderRadius": "2px",
                "background": f"linear-gradient(90deg, transparent, {color}, transparent)",
                "margin": "16px 0",
                "animation": "glow 2s infinite",
            }),

            # Mode action
            html.Div([
                html.Span("ACTION:", style={"color": T["text_dim"], "fontSize": "9px",
                          "letterSpacing": "2px", "fontWeight": "600"}),
                html.Span(
                    {"Bull": "LONG BIAS", "Bear": "SHORT/HEDGE",
                     "Sideways": "MARKET NEUTRAL", "Crisis": "CASH/GOLD"}[regime],
                    style={"color": color, "fontSize": "11px", "fontWeight": "600",
                           "marginLeft": "8px", "letterSpacing": "1px"}
                ),
            ], style={"display": "flex", "alignItems": "center",
                      "background": rgba(color, 0.08),
                      "border": f"1px solid {color}30",
                      "borderRadius": "4px", "padding": "8px 12px"}),
        ], style={"padding": "4px"})

    @app.callback(
        Output("strat-regime-conf-chart", "figure"),
        Input("interval-30s", "n_intervals"),
    )
    def update_regime_conf(n):
        data      = _mock_strategy_data()
        regimes   = list(REGIMES.keys())
        conf      = data["regime_conf"]
        colors    = [REGIMES[r]["color"] for r in regimes]

        fig = go.Figure(go.Bar(
            x=regimes, y=[round(c * 100, 1) for c in conf],
            marker=dict(
                color=[rgba(c, 0.7) for c in colors],
                line=dict(color=colors, width=1.5),
            ),
            text=[f"{c*100:.1f}%" for c in conf],
            textposition="outside",
            textfont=dict(size=10, color=T["text_secondary"]),
            hovertemplate="<b>%{x}</b><br>Confidence: %{y:.1f}%<extra></extra>",
        ))
        apply_base_layout(fig)
        fig.update_layout(
            yaxis=dict(range=[0, 65], ticksuffix="%"),
            bargap=0.3,
        )
        return fig

    @app.callback(
        Output("strat-regime-history", "figure"),
        Input("interval-30s", "n_intervals"),
    )
    def update_regime_history(n):
        data    = _mock_strategy_data()
        history = data["history"]
        dates   = [h["date"] for h in history]
        regimes = [h["regime"] for h in history]
        confs   = [h["confidence"] for h in history]

        regime_num = {"Bull": 3, "Sideways": 2, "Bear": 1, "Crisis": 0}
        colors_map  = {r: REGIMES[r]["color"] for r in REGIMES}

        fig = go.Figure()
        for regime, num in regime_num.items():
            mask = [r == regime for r in regimes]
            idx  = [i for i, m in enumerate(mask) if m]
            fig.add_trace(go.Scatter(
                x=[dates[i] for i in idx],
                y=[num for _ in idx],
                mode="markers",
                name=regime,
                marker=dict(color=colors_map[regime], size=8,
                            symbol="square", opacity=0.8),
                hovertemplate=f"<b>{regime}</b><br>%{{x|%Y-%m-%d}}<extra></extra>",
            ))

        apply_base_layout(fig)
        fig.update_layout(
            yaxis=dict(
                tickvals=[0, 1, 2, 3],
                ticktext=["Crisis", "Bear", "Sideways", "Bull"],
                showgrid=False,
            ),
            showlegend=False,
        )
        return fig
EOF_DASHBOARD_COMPONENTS_STRATEGY_PANEL_PY

cat > "dashboard/components/risk_panel.py" << 'EOF_DASHBOARD_COMPONENTS_RISK_PANEL_PY'
from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import dash
from dash import dcc, html, Input, Output
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dashboard.components.shared import (
    T, NumpyEncoder, card, section_title, kpi_card, apply_base_layout, rgba
)

# ── Mock data ─────────────────────────────────────────────────────────────────

def _mock_risk_data(days: int = 252) -> dict:
    np.random.seed(42)
    dates  = pd.date_range(end=datetime.today(), periods=days, freq="B")
    rets   = np.random.normal(0.0008, 0.012, days)
    cum    = (1 + rets).cumprod()
    peak   = np.maximum.accumulate(cum)
    dd     = (cum - peak) / peak
    var95  = float(np.percentile(rets, 5))
    var99  = float(np.percentile(rets, 1))
    cvar95 = float(rets[rets <= var95].mean())
    return {
        "dates":    dates, "rets": rets, "cum": cum, "drawdown": dd,
        "var95":    var95,  "var99": var99,  "cvar95": cvar95,
        "current_dd": float(dd[-1]),
        "max_dd":     float(dd.min()),
        "leverage":   1.23,
        "gross_exp":  1.35,
        "net_exp":    0.82,
        "beta":       0.73,
        "vol_ann":    float(rets.std() * np.sqrt(252)),
    }

RISK_ALERTS = [
    {"time": "14:32:15", "level": "WARN",  "color": "#ffb830",
     "msg": "NVDA position exceeds 15% concentration limit"},
    {"time": "13:58:02", "level": "INFO",  "color": "#00d4ff",
     "msg": "Rebalancing triggered — momentum drift +2.3%"},
    {"time": "11:20:44", "level": "OK",    "color": "#00ff88",
     "msg": "Daily VaR within tolerance (0.82% < 1.5%)"},
    {"time": "09:31:00", "level": "WARN",  "color": "#ffb830",
     "msg": "High correlation detected: AAPL↔MSFT (0.91)"},
    {"time": "09:30:01", "level": "INFO",  "color": "#00d4ff",
     "msg": "Market open — strategy signals refreshed"},
]


# ── Layout ────────────────────────────────────────────────────────────────────

def create_risk_panel() -> html.Div:
    return html.Div([
        # KPI row
        html.Div([
            kpi_card("1-Day VaR (95%)",  "0.82%",  "Normal range",  True,  "fa-shield",       T["warning"]),
            kpi_card("CVaR (95%)",       "1.24%",  "Tail risk",     False, "fa-skull",         T["danger"]),
            kpi_card("Ann. Volatility",  "12.4%",  "Low vol regime",True,  "fa-wave-square",   T["accent2"]),
            kpi_card("Leverage",         "1.23x",  "Target: ≤1.5x", True,  "fa-scale-balanced",T["accent"]),
            kpi_card("Beta",             "0.73",   "Market neutral", True, "fa-arrows-rotate", T["accent2"]),
            kpi_card("Gross Exposure",   "135%",   "Net: 82%",      True,  "fa-chart-line",    T["accent"]),
        ], style={"display": "grid", "gridTemplateColumns": "repeat(6, 1fr)",
                  "gap": "12px", "marginBottom": "16px"}),

        # Row 2: VaR gauges + MDD chart
        html.Div([
            card([
                section_title("VaR / CVaR Gauges", "fa-gauge", T["warning"]),
                dcc.Graph(id="risk-var-gauge",
                          config={"displayModeBar": False},
                          style={"height": "240px"}),
            ], style={"flex": "1"}),

            card([
                section_title("Drawdown History", "fa-chart-area", T["danger"]),
                dcc.Graph(id="risk-dd-chart",
                          config={"displayModeBar": False},
                          style={"height": "240px"}),
            ], style={"flex": "2"}),
        ], style={"display": "flex", "gap": "14px", "marginBottom": "16px"}),

        # Row 3: exposure meter + alerts
        html.Div([
            card([
                section_title("Leverage & Exposure", "fa-scale-unbalanced", T["accent2"]),
                dcc.Graph(id="risk-exposure-chart",
                          config={"displayModeBar": False},
                          style={"height": "220px"}),
            ], style={"flex": "1"}),

            card([
                section_title("Risk Alerts", "fa-bell", T["danger"]),
                html.Div(id="risk-alerts-table"),
            ], style={"flex": "2"}),
        ], style={"display": "flex", "gap": "14px"}),
    ], id="risk-panel")


# ── Callbacks ─────────────────────────────────────────────────────────────────

def register_risk_callbacks(app: dash.Dash):

    @app.callback(
        Output("risk-var-gauge", "figure"),
        Input("interval-30s", "n_intervals"),
    )
    def update_var_gauge(n):
        data = _mock_risk_data()

        fig = make_subplots(rows=1, cols=2,
                            specs=[[{"type": "indicator"}, {"type": "indicator"}]])

        # VaR 95
        fig.add_trace(go.Indicator(
            mode="gauge+number+delta",
            value=abs(data["var95"]) * 100,
            title=dict(text="VaR 95%", font=dict(size=11, color=T["text_secondary"])),
            number=dict(suffix="%", font=dict(size=18, color=T["warning"]),
                        valueformat=".2f"),
            delta=dict(reference=1.5, valueformat=".2f", suffix="%",
                       decreasing=dict(color=T["success"]),
                       increasing=dict(color=T["danger"])),
            gauge=dict(
                axis=dict(range=[0, 3], tickwidth=1, tickfont=dict(size=8)),
                bar=dict(color=T["warning"], thickness=0.65),
                bgcolor=T["bg_card3"], bordercolor=T["border"],
                steps=[
                    dict(range=[0, 1],   color=rgba(T["success"], 0.15)),
                    dict(range=[1, 2],   color=rgba(T["warning"], 0.15)),
                    dict(range=[2, 3],   color=rgba(T["danger"],  0.15)),
                ],
                threshold=dict(line=dict(color=T["danger"], width=2),
                               thickness=0.85, value=1.5),
            ),
        ), row=1, col=1)

        # CVaR 95
        fig.add_trace(go.Indicator(
            mode="gauge+number+delta",
            value=abs(data["cvar95"]) * 100,
            title=dict(text="CVaR 95%", font=dict(size=11, color=T["text_secondary"])),
            number=dict(suffix="%", font=dict(size=18, color=T["danger"]),
                        valueformat=".2f"),
            delta=dict(reference=2.5, valueformat=".2f", suffix="%",
                       decreasing=dict(color=T["success"]),
                       increasing=dict(color=T["danger"])),
            gauge=dict(
                axis=dict(range=[0, 5], tickwidth=1, tickfont=dict(size=8)),
                bar=dict(color=T["danger"], thickness=0.65),
                bgcolor=T["bg_card3"], bordercolor=T["border"],
                steps=[
                    dict(range=[0, 1.5], color=rgba(T["success"], 0.15)),
                    dict(range=[1.5, 3], color=rgba(T["warning"], 0.15)),
                    dict(range=[3, 5],   color=rgba(T["danger"],  0.15)),
                ],
                threshold=dict(line=dict(color=T["danger"], width=2),
                               thickness=0.85, value=2.5),
            ),
        ), row=1, col=2)

        apply_base_layout(fig)
        fig.update_layout(margin=dict(l=20, r=20, t=20, b=20))
        return fig

    @app.callback(
        Output("risk-dd-chart", "figure"),
        Input("interval-30s", "n_intervals"),
    )
    def update_dd_chart(n):
        data = _mock_risk_data()

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=data["dates"], y=data["drawdown"] * 100,
            mode="lines", name="Drawdown",
            line=dict(color=T["danger"], width=1.5),
            fill="tozeroy", fillcolor=rgba(T["danger"], 0.12),
            hovertemplate="%{x|%Y-%m-%d}<br>DD: %{y:.2f}%<extra></extra>",
        ))
        # Current DD annotation
        cur_dd = data["current_dd"] * 100
        fig.add_hline(y=cur_dd, line=dict(color=T["warning"], dash="dot", width=1),
                      annotation_text=f"Current: {cur_dd:.1f}%",
                      annotation_font=dict(color=T["warning"], size=10))
        # Max DD line
        max_dd = data["max_dd"] * 100
        fig.add_hline(y=max_dd, line=dict(color=T["danger"], dash="dash", width=1),
                      annotation_text=f"Max: {max_dd:.1f}%",
                      annotation_font=dict(color=T["danger"], size=10))

        apply_base_layout(fig, title="Drawdown (%)")
        fig.update_layout(
            yaxis=dict(ticksuffix="%", range=[min(max_dd * 1.2, -10), 1]),
            showlegend=False,
        )
        return fig

    @app.callback(
        Output("risk-exposure-chart", "figure"),
        Input("interval-30s", "n_intervals"),
    )
    def update_exposure(n):
        data  = _mock_risk_data()
        items = {
            "Leverage":     (data["leverage"],  1.5,  T["accent"]),
            "Gross Exp":    (data["gross_exp"], 1.5,  T["accent2"]),
            "Net Exp":      (data["net_exp"],   1.0,  T["accent3"]),
            "Beta":         (data["beta"],      1.0,  T["warning"]),
            "Ann. Vol (%)": (data["vol_ann"]*100, 20, T["danger"]),
        }

        fig = go.Figure()
        for i, (name, (val, limit, color)) in enumerate(items.items()):
            pct = min(val / limit, 1.5)
            fig.add_trace(go.Bar(
                x=[val], y=[name],
                orientation="h",
                marker=dict(color=rgba(color, 0.7),
                            line=dict(color=color, width=1.5)),
                name=name,
                text=[f"{val:.2f}"],
                textposition="outside",
                textfont=dict(size=10, color=T["text_secondary"]),
                width=0.5,
                hovertemplate=f"<b>{name}</b>: {{x:.2f}}<br>Limit: {limit}<extra></extra>",
            ))
            # Limit line
            fig.add_vline(x=limit,
                          line=dict(color=rgba(color, 0.5), dash="dash", width=1))

        apply_base_layout(fig)
        fig.update_layout(
            showlegend=False,
            barmode="overlay",
            xaxis=dict(range=[0, 2.2]),
        )
        return fig

    @app.callback(
        Output("risk-alerts-table", "children"),
        Input("interval-30s", "n_intervals"),
    )
    def update_alerts(n):
        rows = []
        for alert in RISK_ALERTS:
            color = alert["color"]
            rows.append(html.Div([
                # Level badge
                html.Span(alert["level"], style={
                    "background": rgba(color, 0.15),
                    "border": f"1px solid {color}50",
                    "color": color,
                    "fontSize": "9px", "fontWeight": "700",
                    "letterSpacing": "1px", "padding": "2px 7px",
                    "borderRadius": "3px", "minWidth": "40px",
                    "textAlign": "center",
                }),
                html.Span(alert["time"], style={
                    "color": T["text_dim"], "fontSize": "10px",
                    "fontFamily": "'IBM Plex Mono', monospace",
                    "minWidth": "70px", "marginLeft": "8px",
                }),
                html.Span(alert["msg"], style={
                    "color": T["text_secondary"], "fontSize": "11px",
                    "flex": "1", "marginLeft": "8px",
                }),
                # Indicator dot
                html.Div(style={
                    "width": "6px", "height": "6px",
                    "borderRadius": "50%", "background": color,
                    "boxShadow": f"0 0 6px {color}",
                }),
            ], style={
                "display": "flex", "alignItems": "center",
                "padding": "10px 8px",
                "borderBottom": f"1px solid {T['border']}30",
                "borderLeft": f"3px solid {color}",
                "marginBottom": "4px",
                "background": rgba(color, 0.04),
                "borderRadius": "0 4px 4px 0",
            }))

        return html.Div(rows)
EOF_DASHBOARD_COMPONENTS_RISK_PANEL_PY

cat > "dashboard/components/performance_panel.py" << 'EOF_DASHBOARD_COMPONENTS_PERFORMANCE_PANEL_PY'
from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import dash
from dash import dcc, html, Input, Output
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dashboard.components.shared import (
    T, NumpyEncoder, card, section_title, kpi_card, apply_base_layout, rgba
)

# ── Mock data ─────────────────────────────────────────────────────────────────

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

    # Monthly returns
    monthly = (df.set_index("date")["ret"]
                 .resample("ME").apply(lambda x: (1 + x).prod() - 1))

    # Pivot heatmap
    hm = monthly.reset_index()
    hm.columns = ["date", "ret"]
    hm["year"]  = hm["date"].dt.year
    hm["month"] = hm["date"].dt.month
    pivot = hm.pivot(index="year", columns="month", values="ret")

    # Yearly returns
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
        tkr    = np.random.choice(tickers)
        side   = np.random.choice(["BUY", "SELL"])
        qty    = int(np.random.randint(10, 300))
        price  = round(np.random.uniform(80, 600), 2)
        pnl    = round(np.random.normal(500, 2000), 0)
        dt     = datetime.now() - timedelta(days=np.random.randint(0, 30),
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
        # KPI row
        html.Div([
            kpi_card("Ann. Return",    "24.7%",  "3Y CAGR",       True,  "fa-percent",       T["success"]),
            kpi_card("Sharpe",         "1.84",   "vs 0.93 SPY",   True,  "fa-bolt",          T["accent"]),
            kpi_card("Sortino",        "2.31",   "Downside adj.", True,  "fa-shield",        T["accent2"]),
            kpi_card("Alpha (ann.)",   "+11.3%", "vs SPY bench",  True,  "fa-star",          T["accent3"]),
            kpi_card("Win Rate",       "58.4%",  "3.2:1 payoff",  True,  "fa-trophy",        T["warning"]),
            kpi_card("Avg Trade P&L",  "+$847",  "120 trades",    True,  "fa-hand-holding-dollar", T["accent"]),
        ], style={"display": "grid", "gridTemplateColumns": "repeat(6, 1fr)",
                  "gap": "12px", "marginBottom": "16px"}),

        # Row 2: cumret line + yearly bars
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

        # Row 3: monthly heatmap + trade history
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

    @app.callback(
        Output("perf-cumret-chart", "figure"),
        Input("interval-30s", "n_intervals"),
    )
    def update_cumret(n):
        data = _mock_perf_data()
        fig  = go.Figure()

        fig.add_trace(go.Scatter(
            x=data["dates"], y=data["port_cum"] * 100,
            mode="lines", name="Portfolio",
            line=dict(color=T["accent"], width=2),
            fill="tozeroy", fillcolor=rgba(T["accent"], 0.07),
            hovertemplate="%{x|%Y-%m-%d}<br>Portfolio: %{y:.1f}%<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=data["dates"], y=data["spy_cum"] * 100,
            mode="lines", name="SPY",
            line=dict(color=T["text_secondary"], width=1.5, dash="dot"),
            hovertemplate="%{x|%Y-%m-%d}<br>SPY: %{y:.1f}%<extra></extra>",
        ))

        # Shade outperformance
        fig.add_trace(go.Scatter(
            x=list(data["dates"]) + list(data["dates"])[::-1],
            y=list(data["port_cum"] * 100) + list(data["spy_cum"] * 100)[::-1],
            fill="toself", fillcolor=rgba(T["success"], 0.05),
            line=dict(color="rgba(0,0,0,0)"),
            name="Alpha",
            hoverinfo="skip",
        ))

        apply_base_layout(fig, title="Cumulative Return (%)")
        fig.update_layout(
            yaxis=dict(ticksuffix="%"),
            hovermode="x unified",
        )
        return fig

    @app.callback(
        Output("perf-yearly-chart", "figure"),
        Input("interval-30s", "n_intervals"),
    )
    def update_yearly(n):
        data   = _mock_perf_data()
        yearly = data["yearly"]
        years  = [str(y.year) for y in yearly.index]
        vals   = yearly.values * 100
        colors = [T["success"] if v >= 0 else T["danger"] for v in vals]

        fig = go.Figure(go.Bar(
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
        apply_base_layout(fig, title="Annual Return (%)")
        fig.update_layout(yaxis=dict(ticksuffix="%"), bargap=0.25)
        return fig

    @app.callback(
        Output("perf-heatmap-chart", "figure"),
        Input("interval-30s", "n_intervals"),
    )
    def update_heatmap(n):
        data  = _mock_perf_data()
        pivot = data["pivot"]

        z     = pivot.values * 100
        years = [str(y) for y in pivot.index]
        months_labels = [MONTHS[m-1] for m in pivot.columns]

        text = [[f"{v:+.1f}%" if not np.isnan(v) else "" for v in row] for row in z]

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

    @app.callback(
        Output("perf-trades-table", "children"),
        Input("interval-30s", "n_intervals"),
    )
    def update_trades(n):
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
                    "background": rgba(side_color, 0.12),
                    "border": f"1px solid {side_color}40",
                    "color": side_color, "fontSize": "9px",
                    "fontWeight": "700", "letterSpacing": "1px",
                    "padding": "2px 6px", "borderRadius": "3px",
                })),
                html.Td(f"{t['qty']:,}", style={"textAlign": "right"}),
                html.Td(f"${t['price']:,.2f}", style={"textAlign": "right",
                        "color": T["text_secondary"]}),
                html.Td(f"{'+' if t['pnl']>=0 else ''}${abs(t['pnl']):,.0f}",
                        style={"textAlign": "right", "color": pnl_color,
                               "fontWeight": "600"}),
            ], style={"borderBottom": f"1px solid {T['border']}20"}))

        header = html.Tr([
            html.Th(h, style={"color": T["text_secondary"], "fontSize": "9px",
                               "letterSpacing": "1.5px", "textTransform": "uppercase",
                               "padding": "6px 6px", "textAlign": "right" if i > 2 else "left",
                               "borderBottom": f"1px solid {T['border']}"})
            for i, h in enumerate(["TIME", "TICKER", "SIDE", "QTY", "PRICE", "P&L"])
        ])

        return html.Table([
            html.Thead(header),
            html.Tbody(rows),
        ], style={
            "width": "100%",
            "fontFamily": "'IBM Plex Mono', monospace",
            "fontSize": "12px", "color": T["text_primary"],
            "borderCollapse": "collapse",
        })
EOF_DASHBOARD_COMPONENTS_PERFORMANCE_PANEL_PY

cat > "dashboard/components/ai_panel.py" << 'EOF_DASHBOARD_COMPONENTS_AI_PANEL_PY'
from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import dash
from dash import dcc, html, Input, Output
import plotly.graph_objects as go

from dashboard.components.shared import (
    T, NumpyEncoder, card, section_title, kpi_card, apply_base_layout, rgba
)

# ── Mock AI data ──────────────────────────────────────────────────────────────

AI_ANALYSIS = {
    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "regime":    "Bull (45% conf.)",
    "market_summary": (
        "Current market environment shows persistent momentum across large-cap tech with "
        "positive breadth signals. Fed pause narrative supporting risk assets. "
        "SPY holding above 200-DMA. Yield curve steepening cautiously. "
        "VIX at 14.2 — complacency zone; tail risk hedges warranted."
    ),
    "strategy_rationale": (
        "Ensemble weighting shifted +8% toward Momentum factor as MACD cross-signals "
        "validated across 7 of 10 watchlist names. Mean-reversion weight reduced "
        "following reduced overnight gap frequency. ML model (XGBoost) showing "
        "0.72 directional accuracy over 20-day rolling window — above threshold."
    ),
    "rebalance": {
        "next_date":  (datetime.now() + timedelta(days=3)).strftime("%Y-%m-%d"),
        "trigger":    "Scheduled + Momentum Drift",
        "actions": [
            {"action": "ADD",    "ticker": "NVDA",  "reason": "Momentum breakout — RS rank #1"},
            {"action": "TRIM",   "ticker": "META",  "reason": "Position > 12% — concentration cap"},
            {"action": "CLOSE",  "ticker": "TSLA",  "reason": "Mean-rev signal reversed — stop hit"},
            {"action": "ADD",    "ticker": "AVGO",  "reason": "Factor screen: Q+M+V composite top decile"},
        ],
    },
    "anomalies": [
        {"level": "HIGH",   "color": T["danger"],  "icon": "fa-triangle-exclamation",
         "msg": "Unusual options activity detected in NVDA (Put/Call ratio 0.28)"},
        {"level": "MEDIUM", "color": T["warning"], "icon": "fa-magnifying-glass-chart",
         "msg": "AAPL–MSFT correlation spike: 0.91 (7-day) vs 0.61 (90-day norm)"},
        {"level": "LOW",    "color": T["accent"],  "icon": "fa-circle-info",
         "msg": "Sector rotation signal: Tech→Healthcare breadth shift +3.2%"},
        {"level": "LOW",    "color": T["accent"],  "icon": "fa-circle-info",
         "msg": "Volume anomaly: SPY traded 1.4x avg volume on down-tick day"},
    ],
    "confidence_scores": {
        "Market Analysis":    0.82,
        "Strategy Selection": 0.76,
        "Risk Assessment":    0.88,
        "Trade Timing":       0.61,
        "Regime Detection":   0.73,
    },
}

# Action color map
ACTION_COLORS = {
    "ADD":   T["success"],
    "TRIM":  T["warning"],
    "CLOSE": T["danger"],
    "HOLD":  T["text_secondary"],
}


# ── Layout ────────────────────────────────────────────────────────────────────

def create_ai_panel() -> html.Div:
    return html.Div([
        # Header with AI status
        html.Div([
            html.Div([
                html.I(className="fa-solid fa-robot",
                       style={"color": T["accent2"], "fontSize": "18px",
                              "filter": f"drop-shadow(0 0 8px {T['accent2']})"}),
                html.Div([
                    html.Span("CLAUDE AI", style={"fontFamily": "Orbitron, monospace",
                              "fontSize": "13px", "fontWeight": "700",
                              "color": T["accent2"], "letterSpacing": "3px"}),
                    html.Span(" ORCHESTRATOR", style={"color": T["text_secondary"],
                              "fontSize": "10px", "letterSpacing": "2px"}),
                ], style={"marginLeft": "10px"}),
            ], style={"display": "flex", "alignItems": "center"}),

            html.Div([
                html.Div(style={"width": "8px", "height": "8px", "borderRadius": "50%",
                                "background": T["success"],
                                "boxShadow": f"0 0 8px {T['success']}",
                                "animation": "pulse 1.5s infinite"}),
                html.Span("ACTIVE", style={"color": T["success"], "fontSize": "10px",
                          "fontWeight": "700", "letterSpacing": "2px", "marginLeft": "6px"}),
                html.Span(f"  ·  Last update: {AI_ANALYSIS['timestamp']}",
                          style={"color": T["text_dim"], "fontSize": "10px",
                                 "marginLeft": "8px"}),
            ], style={"display": "flex", "alignItems": "center"}),
        ], style={
            "display": "flex", "justifyContent": "space-between", "alignItems": "center",
            "padding": "14px 20px",
            "background": f"linear-gradient(90deg, {rgba(T['accent2'], 0.08)}, {rgba(T['accent'], 0.04)})",
            "border": f"1px solid {T['accent2']}30",
            "borderRadius": "6px", "marginBottom": "16px",
        }),

        # Row 1: market analysis + confidence
        html.Div([
            card([
                section_title("Market Analysis", "fa-magnifying-glass-chart", T["accent"]),
                html.Div(id="ai-market-text"),
            ], style={"flex": "3"}),

            card([
                section_title("AI Confidence Scores", "fa-brain", T["accent2"]),
                dcc.Graph(id="ai-confidence-chart",
                          config={"displayModeBar": False},
                          style={"height": "220px"}),
            ], style={"flex": "2"}),
        ], style={"display": "flex", "gap": "14px", "marginBottom": "16px"}),

        # Row 2: strategy rationale + rebalancing
        html.Div([
            card([
                section_title("Strategy Selection Rationale", "fa-gears", T["accent2"]),
                html.Div(id="ai-rationale-text"),
            ], style={"flex": "2"}),

            card([
                section_title("Next Rebalancing", "fa-calendar-plus", T["warning"]),
                html.Div(id="ai-rebalance-panel"),
            ], style={"flex": "2"}),
        ], style={"display": "flex", "gap": "14px", "marginBottom": "16px"}),

        # Row 3: anomaly detection
        card([
            section_title("Anomaly Detection", "fa-radar", T["danger"]),
            html.Div(id="ai-anomaly-panel"),
        ]),
    ], id="ai-panel")


# ── Callbacks ─────────────────────────────────────────────────────────────────

def register_ai_callbacks(app: dash.Dash):

    @app.callback(
        Output("ai-market-text", "children"),
        Input("interval-30s", "n_intervals"),
    )
    def update_market_text(n):
        return html.Div([
            # Regime badge
            html.Div([
                html.Span("REGIME:", style={"color": T["text_dim"], "fontSize": "9px",
                          "letterSpacing": "2px", "fontWeight": "600"}),
                html.Span(AI_ANALYSIS["regime"], style={
                    "color": T["success"], "fontSize": "11px", "fontWeight": "700",
                    "marginLeft": "8px", "letterSpacing": "1px",
                    "background": rgba(T["success"], 0.1),
                    "padding": "2px 10px", "borderRadius": "3px",
                }),
            ], style={"display": "flex", "alignItems": "center", "marginBottom": "14px"}),

            # Analysis text
            html.Div(AI_ANALYSIS["market_summary"], style={
                "color": T["text_secondary"], "fontSize": "12px", "lineHeight": "1.8",
                "padding": "14px", "background": T["bg_card3"],
                "border": f"1px solid {T['border']}",
                "borderLeft": f"3px solid {T['accent']}",
                "borderRadius": "0 4px 4px 0",
                "fontFamily": "Georgia, serif",
                "letterSpacing": "0.3px",
            }),

            # Timestamp
            html.Div(f"Generated: {AI_ANALYSIS['timestamp']}",
                     style={"color": T["text_dim"], "fontSize": "9px",
                            "marginTop": "8px", "textAlign": "right", "letterSpacing": "1px"}),
        ])

    @app.callback(
        Output("ai-confidence-chart", "figure"),
        Input("interval-30s", "n_intervals"),
    )
    def update_confidence(n):
        scores = AI_ANALYSIS["confidence_scores"]
        labels = list(scores.keys())
        vals   = [v * 100 for v in scores.values()]
        colors = [
            T["success"] if v >= 75 else T["warning"] if v >= 60 else T["danger"]
            for v in vals
        ]

        fig = go.Figure(go.Bar(
            x=vals, y=labels,
            orientation="h",
            marker=dict(
                color=[rgba(c, 0.65) for c in colors],
                line=dict(color=colors, width=1.5),
            ),
            text=[f"{v:.0f}%" for v in vals],
            textposition="outside",
            textfont=dict(size=10, color=T["text_secondary"]),
            hovertemplate="<b>%{y}</b><br>Confidence: %{x:.0f}%<extra></extra>",
        ))

        fig.add_vline(x=70, line=dict(color=T["warning"], dash="dash", width=1),
                      annotation_text="Threshold",
                      annotation_font=dict(size=9, color=T["warning"]))

        apply_base_layout(fig)
        fig.update_layout(
            xaxis=dict(range=[0, 110], ticksuffix="%"),
            showlegend=False,
            bargap=0.25,
        )
        return fig

    @app.callback(
        Output("ai-rationale-text", "children"),
        Input("interval-30s", "n_intervals"),
    )
    def update_rationale(n):
        return html.Div([
            html.Div(AI_ANALYSIS["strategy_rationale"], style={
                "color": T["text_secondary"], "fontSize": "12px", "lineHeight": "1.8",
                "padding": "14px", "background": T["bg_card3"],
                "border": f"1px solid {T['border']}",
                "borderLeft": f"3px solid {T['accent2']}",
                "borderRadius": "0 4px 4px 0",
                "fontFamily": "Georgia, serif",
                "letterSpacing": "0.3px",
            }),
        ])

    @app.callback(
        Output("ai-rebalance-panel", "children"),
        Input("interval-30s", "n_intervals"),
    )
    def update_rebalance(n):
        rb = AI_ANALYSIS["rebalance"]
        action_rows = []
        for act in rb["actions"]:
            color = ACTION_COLORS.get(act["action"], T["text_secondary"])
            action_rows.append(html.Div([
                html.Span(act["action"], style={
                    "background": rgba(color, 0.12),
                    "border": f"1px solid {color}50",
                    "color": color, "fontSize": "9px", "fontWeight": "700",
                    "letterSpacing": "1.5px", "padding": "2px 8px",
                    "borderRadius": "3px", "minWidth": "48px", "textAlign": "center",
                }),
                html.Span(act["ticker"], style={
                    "color": T["accent"], "fontWeight": "700",
                    "fontSize": "12px", "marginLeft": "10px", "minWidth": "40px",
                    "letterSpacing": "1px",
                }),
                html.Span(act["reason"], style={
                    "color": T["text_secondary"], "fontSize": "11px",
                    "marginLeft": "10px", "flex": "1",
                }),
            ], style={
                "display": "flex", "alignItems": "center",
                "padding": "8px 10px",
                "borderBottom": f"1px solid {T['border']}20",
                "borderLeft": f"2px solid {color}40",
                "marginBottom": "4px",
                "background": rgba(color, 0.03),
                "borderRadius": "0 4px 4px 0",
            }))

        return html.Div([
            # Date + trigger
            html.Div([
                html.Div([
                    html.I(className="fa-solid fa-calendar-check",
                           style={"color": T["warning"], "marginRight": "6px"}),
                    html.Span(rb["next_date"], style={
                        "color": T["warning"], "fontSize": "14px", "fontWeight": "700",
                        "letterSpacing": "1px",
                    }),
                ], style={"display": "flex", "alignItems": "center"}),
                html.Div([
                    html.Span("TRIGGER: ", style={"color": T["text_dim"], "fontSize": "9px",
                              "letterSpacing": "1.5px"}),
                    html.Span(rb["trigger"], style={"color": T["text_secondary"],
                              "fontSize": "10px", "fontWeight": "600"}),
                ]),
            ], style={
                "display": "flex", "justifyContent": "space-between",
                "alignItems": "center",
                "padding": "10px 12px",
                "background": rgba(T["warning"], 0.06),
                "border": f"1px solid {T['warning']}30",
                "borderRadius": "4px", "marginBottom": "14px",
            }),

            # Action list
            html.Div(action_rows),
        ])

    @app.callback(
        Output("ai-anomaly-panel", "children"),
        Input("interval-30s", "n_intervals"),
    )
    def update_anomalies(n):
        anomalies = AI_ANALYSIS["anomalies"]
        items = []
        for a in anomalies:
            color = a["color"]
            items.append(html.Div([
                # Icon
                html.Div([
                    html.I(className=f"fa-solid {a['icon']}",
                           style={"color": color, "fontSize": "14px"}),
                ], style={
                    "width": "36px", "height": "36px", "borderRadius": "50%",
                    "background": rgba(color, 0.12), "border": f"1px solid {color}40",
                    "display": "flex", "alignItems": "center", "justifyContent": "center",
                    "flexShrink": "0",
                }),
                html.Div([
                    html.Div([
                        html.Span(a["level"], style={
                            "color": color, "fontSize": "9px", "fontWeight": "700",
                            "letterSpacing": "1.5px",
                            "background": rgba(color, 0.1),
                            "padding": "1px 6px", "borderRadius": "2px",
                        }),
                    ], style={"marginBottom": "4px"}),
                    html.Span(a["msg"], style={
                        "color": T["text_secondary"], "fontSize": "12px",
                        "lineHeight": "1.5",
                    }),
                ], style={"marginLeft": "12px", "flex": "1"}),

                # Pulse dot
                html.Div(style={
                    "width": "7px", "height": "7px", "borderRadius": "50%",
                    "background": color, "boxShadow": f"0 0 8px {color}",
                    "animation": "pulse 2s infinite", "flexShrink": "0",
                }),
            ], style={
                "display": "flex", "alignItems": "center",
                "padding": "12px 14px",
                "border": f"1px solid {color}25",
                "borderLeft": f"3px solid {color}",
                "borderRadius": "0 6px 6px 0",
                "background": rgba(color, 0.04),
                "flex": "1 1 calc(50% - 6px)",
                "minWidth": "300px",
            }))

        return html.Div(items, style={
            "display": "flex", "flexWrap": "wrap", "gap": "12px",
        })
EOF_DASHBOARD_COMPONENTS_AI_PANEL_PY

echo "✅ Phase 7 파일 생성 완료!"
