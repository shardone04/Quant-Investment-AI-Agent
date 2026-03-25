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

# ── NumpyEncoder (공통 모듈 사용) ────────────────────────────────────────────
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))
from utils.common import NumpyEncoder  # noqa: F401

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
from dashboard.components.performance_panel import (
    create_performance_panel, register_performance_callbacks,
    load_latest_backtest_metrics,
)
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


# ── Portfolio Refresh Status Bar ──────────────────────────────────────────────
def _refresh_bar_content(timestamp: str) -> html.Div:
    """포트폴리오 자동 갱신 상태 바 내용."""
    return html.Div([
        # 왼쪽: 아이콘 + 라벨
        html.Div([
            html.I(className="fa-solid fa-rotate",
                   style={"color": THEME["accent"], "fontSize": "11px",
                          "marginRight": "6px", "animation": "spin 2s linear infinite"}),
            html.Span("PORTFOLIO AUTO-REFRESH",
                      style={"color": THEME["text_secondary"], "fontSize": "10px",
                             "letterSpacing": "1.5px", "fontWeight": "600"}),
        ], style={"display": "flex", "alignItems": "center"}),

        # 오른쪽: 타임스탬프
        html.Div([
            html.I(className="fa-solid fa-clock",
                   style={"color": THEME["accent3"], "fontSize": "10px", "marginRight": "5px"}),
            html.Span("LAST UPDATED ",
                      style={"color": THEME["text_secondary"], "fontSize": "10px",
                             "letterSpacing": "1px"}),
            html.Span(timestamp,
                      style={"color": THEME["accent3"], "fontSize": "11px",
                             "fontWeight": "600", "letterSpacing": "2px"}),
            html.Span("  ·  30s INTERVAL",
                      style={"color": THEME["text_secondary"], "fontSize": "9px",
                             "letterSpacing": "1px", "opacity": "0.6"}),
        ], style={"display": "flex", "alignItems": "center"}),
    ], style={
        "display": "flex",
        "alignItems": "center",
        "justifyContent": "space-between",
        "padding": "6px 28px",
        "background": f"linear-gradient(90deg, rgba(0,212,255,0.04) 0%, rgba(0,0,0,0) 100%)",
        "borderBottom": f"1px solid {THEME['border']}",
        "borderTop": f"1px solid rgba(0,212,255,0.08)",
    })


# ── Layout ────────────────────────────────────────────────────────────────────
app.layout = html.Div([
    # Global intervals
    dcc.Interval(id="interval-30s",  interval=30_000,  n_intervals=0),
    dcc.Interval(id="interval-1s",   interval=1_000,   n_intervals=0),
    dcc.Store(id="active-tab-store", data="portfolio"),
    dcc.Store(id="backtest-data-store", data=load_latest_backtest_metrics()),

    create_header(),
    create_nav_tabs(),

    # 포트폴리오 갱신 상태 바 (portfolio 탭 활성 시에만 표시)
    html.Div(id="portfolio-status-bar"),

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
    Output("portfolio-status-bar", "children"),
    Input("interval-30s", "n_intervals"),
    State("active-tab-store", "data"),
)
def update_portfolio_status_bar(n, active_tab):
    """30초마다 포트폴리오 갱신 타임스탬프를 업데이트한다.
    portfolio 탭 외에서는 빈 div를 반환한다.
    """
    if active_tab != "portfolio":
        return None
    ts = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
    return _refresh_bar_content(ts)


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
