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
