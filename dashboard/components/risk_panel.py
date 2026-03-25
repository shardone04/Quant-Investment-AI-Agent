from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import json
import logging
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
import dash
from dash import dcc, html, Input, Output
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dashboard.components.shared import (
    T, NumpyEncoder, card, section_title, kpi_card, apply_base_layout, rgba
)

# ── 알람 한도 (RiskManagerConfig 기본값과 동기화) ────────────────────────────
VAR_LIMIT_PCT = 2.0    # 1-Day VaR95 한도 (%)  ← RiskManagerConfig.max_portfolio_var95 * 100
MDD_LIMIT_PCT = 15.0   # MDD 한도 (%)          ← RiskManagerConfig.max_portfolio_mdd * 100

# ── 알람 파일 로거 (대시보드 독립 기록) ───────────────────────────────────────
def _setup_panel_alert_logger() -> logging.Logger:
    log_dir = Path(__file__).resolve().parents[2] / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    lgr = logging.getLogger("quant.risk_alerts")   # risk_manager.py 와 동일 로거 공유
    if lgr.handlers:
        return lgr

    lgr.setLevel(logging.DEBUG)
    lgr.propagate = False
    fh = logging.FileHandler(str(log_dir / "alerts.log"), encoding="utf-8")
    fh.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)-8s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    ))
    lgr.addHandler(fh)
    return lgr

_alert_logger = _setup_panel_alert_logger()

# ── 알람 배너 헬퍼 ────────────────────────────────────────────────────────────

def _var_alarm_banner(var95_pct: float) -> html.Div:
    """VaR 한도 초과 — 빨간 알람 배너."""
    ts = datetime.now().strftime("%H:%M:%S")
    return html.Div([
        # 왼쪽: 아이콘 + 텍스트
        html.Div([
            html.I(className="fa-solid fa-triangle-exclamation",
                   style={"fontSize": "16px", "marginRight": "10px",
                          "animation": "pulse 1s infinite"}),
            html.Div([
                html.Span("VaR LIMIT BREACH",
                          style={"fontWeight": "700", "fontSize": "12px",
                                 "letterSpacing": "2px", "display": "block"}),
                html.Span(
                    f"1-Day VaR95  {var95_pct:.2f}%  exceeds limit  {VAR_LIMIT_PCT:.1f}%"
                    f"  —  ACTION: REDUCE POSITION",
                    style={"fontSize": "11px", "opacity": "0.85"},
                ),
            ]),
        ], style={"display": "flex", "alignItems": "center", "flex": "1"}),

        # 오른쪽: 값 + 타임스탬프
        html.Div([
            html.Span(f"{var95_pct:.2f}%",
                      style={"fontSize": "22px", "fontWeight": "900",
                             "letterSpacing": "1px", "marginRight": "16px"}),
            html.Div([
                html.I(className="fa-solid fa-clock",
                       style={"fontSize": "9px", "marginRight": "4px"}),
                html.Span(ts, style={"fontSize": "10px", "opacity": "0.7",
                                     "letterSpacing": "1px"}),
            ], style={"display": "flex", "alignItems": "center"}),
        ], style={"display": "flex", "flexDirection": "column",
                  "alignItems": "flex-end", "gap": "2px"}),
    ], style={
        "display": "flex", "alignItems": "center", "justifyContent": "space-between",
        "padding": "12px 28px",
        "background": f"linear-gradient(90deg, rgba(255,77,109,0.18) 0%, rgba(255,77,109,0.06) 100%)",
        "borderLeft": f"4px solid {T['danger']}",
        "borderBottom": f"1px solid {T['danger']}50",
        "color": T["danger"],
        "fontFamily": "'IBM Plex Mono', monospace",
        "animation": "pulse-border 1.5s ease-in-out infinite",
        "marginBottom": "2px",
    })


def _mdd_warning_banner(mdd_pct: float) -> html.Div:
    """MDD 15% 초과 — 주황 경고 배너."""
    ts = datetime.now().strftime("%H:%M:%S")
    return html.Div([
        html.Div([
            html.I(className="fa-solid fa-gauge-high",
                   style={"fontSize": "16px", "marginRight": "10px"}),
            html.Div([
                html.Span("MAX DRAWDOWN WARNING",
                          style={"fontWeight": "700", "fontSize": "12px",
                                 "letterSpacing": "2px", "display": "block"}),
                html.Span(
                    f"Current MDD  {mdd_pct:.2f}%  exceeds threshold  {MDD_LIMIT_PCT:.1f}%"
                    f"  —  ACTION: HALT TRADING",
                    style={"fontSize": "11px", "opacity": "0.85"},
                ),
            ]),
        ], style={"display": "flex", "alignItems": "center", "flex": "1"}),

        html.Div([
            html.Span(f"{mdd_pct:.2f}%",
                      style={"fontSize": "22px", "fontWeight": "900",
                             "letterSpacing": "1px", "marginRight": "16px"}),
            html.Div([
                html.I(className="fa-solid fa-clock",
                       style={"fontSize": "9px", "marginRight": "4px"}),
                html.Span(ts, style={"fontSize": "10px", "opacity": "0.7",
                                     "letterSpacing": "1px"}),
            ], style={"display": "flex", "alignItems": "center"}),
        ], style={"display": "flex", "flexDirection": "column",
                  "alignItems": "flex-end", "gap": "2px"}),
    ], style={
        "display": "flex", "alignItems": "center", "justifyContent": "space-between",
        "padding": "12px 28px",
        "background": f"linear-gradient(90deg, rgba(255,184,48,0.15) 0%, rgba(255,184,48,0.04) 100%)",
        "borderLeft": f"4px solid {T['warning']}",
        "borderBottom": f"1px solid {T['warning']}50",
        "color": T["warning"],
        "fontFamily": "'IBM Plex Mono', monospace",
        "marginBottom": "2px",
    })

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
        # ── 동적 알람 배너 영역 (VaR 초과 / MDD 초과) ────────────────────────
        html.Div(id="risk-alarm-banners"),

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

    # ── 알람 배너: VaR 초과 / MDD 초과 감지 후 배너 + 파일 로그 ──────────────
    @app.callback(
        Output("risk-alarm-banners", "children"),
        Input("interval-30s", "n_intervals"),
    )
    def update_alarm_banners(n):
        data      = _mock_risk_data()
        banners   = []
        var95_pct = abs(data["var95"]) * 100        # e.g. 1.89
        mdd_pct   = abs(data["max_dd"]) * 100       # e.g. 9.3

        if var95_pct > VAR_LIMIT_PCT:
            banners.append(_var_alarm_banner(var95_pct))
            _alert_logger.error(
                f"DASHBOARD | VAR_BREACH | VaR95={var95_pct:.3f}% "
                f"> limit={VAR_LIMIT_PCT:.1f}% | action=REDUCE_POSITION"
            )

        if mdd_pct > MDD_LIMIT_PCT:
            banners.append(_mdd_warning_banner(mdd_pct))
            _alert_logger.critical(
                f"DASHBOARD | MDD_BREACH | MDD={mdd_pct:.2f}% "
                f"> limit={MDD_LIMIT_PCT:.1f}% | action=HALT_TRADING"
            )

        return banners or None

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
        data      = _mock_risk_data()
        var95_pct = abs(data["var95"]) * 100
        mdd_pct   = abs(data["max_dd"]) * 100
        ts_now    = datetime.now().strftime("%H:%M:%S")

        # ── 동적 알람: 한도 초과 항목을 목록 최상단에 삽입 ──────────────────
        dynamic: list[dict] = []
        if var95_pct > VAR_LIMIT_PCT:
            dynamic.append({
                "time": ts_now, "level": "CRIT",
                "color": T["danger"],
                "msg":  (f"VaR95 {var95_pct:.2f}% exceeds limit "
                         f"{VAR_LIMIT_PCT:.1f}% — REDUCE POSITION"),
            })
        if mdd_pct > MDD_LIMIT_PCT:
            dynamic.append({
                "time": ts_now, "level": "WARN",
                "color": T["warning"],
                "msg":  (f"Max Drawdown {mdd_pct:.2f}% exceeds "
                         f"threshold {MDD_LIMIT_PCT:.1f}% — HALT TRADING"),
            })

        all_alerts = dynamic + list(RISK_ALERTS)

        def _alert_row(alert: dict) -> html.Div:
            color = alert["color"]
            return html.Div([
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
            })

        return html.Div([_alert_row(a) for a in all_alerts])
