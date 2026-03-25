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
