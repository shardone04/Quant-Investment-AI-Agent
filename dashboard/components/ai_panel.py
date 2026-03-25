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
