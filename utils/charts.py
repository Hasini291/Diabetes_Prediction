"""Plotly charts for risk gauge and predicted probabilities."""
from __future__ import annotations

import plotly.graph_objects as go


def create_risk_gauge(risk_pct: float, predicted_label: str) -> go.Figure:
    """Create a Plotly speedometer gauge showing combined Pre-Diabetic + Diabetic risk %."""
    val = max(0.0, min(100.0, float(risk_pct)))
    if val < 30.0:
        bar_color = "#0F766E"
    elif val < 65.0:
        bar_color = "#D97706"
    else:
        bar_color = "#DC2626"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=val,
            number={"suffix": "%", "valueformat": ".1f", "font": {"size": 34}},
            title={
                "text": f"Combined Risk Score<br><span style='font-size:0.8em;color:#64748B'>{predicted_label}</span>",
                "font": {"size": 15},
            },
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#64748B"},
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "rgba(148,163,184,0.12)",
                "borderwidth": 1,
                "bordercolor": "rgba(148,163,184,0.35)",
                "steps": [
                    {"range": [0, 30], "color": "rgba(15, 118, 110, 0.16)"},
                    {"range": [30, 65], "color": "rgba(217, 119, 6, 0.18)"},
                    {"range": [65, 100], "color": "rgba(220, 38, 38, 0.18)"},
                ],
                "threshold": {
                    "line": {"color": "#0F172A", "width": 3},
                    "thickness": 0.78,
                    "value": val,
                },
            },
        )
    )
    fig.update_layout(
        height=260,
        margin=dict(l=20, r=20, t=52, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="sans-serif"),
    )
    return fig


def create_probability_bar(class_names: list[str], probs: list[float]) -> go.Figure:
    """Create a horizontal Plotly bar chart of class probabilities in percent."""
    color_map = {
        "Non-Diabetic": "#0F766E",
        "Pre-Diabetic": "#D97706",
        "Diabetic": "#DC2626",
    }
    pcts = [float(p) * 100.0 for p in probs]
    colors = [color_map.get(name, "#0F766E") for name in class_names]

    fig = go.Figure(
        go.Bar(
            x=pcts,
            y=class_names,
            orientation="h",
            marker_color=colors,
            text=[f"{p:.1f}%" for p in pcts],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(
        height=205,
        margin=dict(l=10, r=42, t=10, b=28),
        xaxis=dict(range=[0, 108], title="Probability (%)", showgrid=True, gridcolor="rgba(148,163,184,0.2)"),
        yaxis=dict(autorange="reversed"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig
