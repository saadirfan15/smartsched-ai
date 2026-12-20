"""Plotly figures shared by the Generate and Benchmark pages."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

COLORS = ["#7C9CFF", "#F2A541", "#59C3A0", "#E8677A", "#B48EF0", "#5BC0EB"]


def _layout(fig: go.Figure, title: str, x: str, y: str) -> go.Figure:
    fig.update_layout(title=title, xaxis_title=x, yaxis_title=y, height=380, margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0))
    return fig


def ga_convergence(histories: dict[str, pd.DataFrame], metric: str = "penalty") -> go.Figure:
    fig = go.Figure()
    for i, (name, h) in enumerate(histories.items()):
        c = COLORS[i % len(COLORS)]
        fig.add_scatter(x=h["generation"], y=h[f"best_{metric}"], name=f"{name} best", line=dict(color=c, width=3))
        fig.add_scatter(x=h["generation"], y=h[f"avg_{metric}"], name=f"{name} average",
                        line=dict(color=c, dash="dot", width=1.5))
    return _layout(fig, "Genetic Algorithm convergence", "Generation", "Soft penalty" if metric == "penalty" else "Fitness")


def sa_curve(histories: dict[str, pd.DataFrame]) -> go.Figure:
    fig = go.Figure()
    for i, (name, h) in enumerate(histories.items()):
        c = COLORS[i % len(COLORS)]
        fig.add_scatter(x=h["iteration"], y=h["current_penalty"], name=f"{name} current",
                        line=dict(color=c, width=1), opacity=0.55)
        fig.add_scatter(x=h["iteration"], y=h["best_penalty"], name=f"{name} best", line=dict(color=c, width=3))
    return _layout(fig, "Simulated Annealing penalty", "Iteration", "Soft penalty")


def sa_temperature(history: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(x=history["iteration"], y=history["temperature"], name="T = T0·αᵏ", line=dict(color=COLORS[1]))
    return _layout(fig, "Cooling schedule", "Iteration", "Temperature")


def csp_bars(table: pd.DataFrame, metric: str = "time_s", order: list[str] | None = None, log: bool = False) -> go.Figure:
    csp = table[table["stage"] == "CSP"]
    fig = go.Figure()
    for i, ds in enumerate(csp["dataset"].unique()):
        sub = csp[csp["dataset"] == ds].set_index("algorithm")
        if order:
            sub = sub.reindex([o for o in order if o in sub.index])
        text = [("TIMEOUT" if s in ("timeout", "node_limit") else "") for s in sub["status"]]
        fig.add_bar(y=sub.index, x=sub[metric], name=ds, orientation="h", text=text, textposition="outside",
                    marker_color=COLORS[i % len(COLORS)])
    label = {"time_s": "Time (s)", "nodes": "Nodes expanded", "backtracks": "Backtracks"}.get(metric, metric)
    fig = _layout(fig, f"CSP: {label} with vs without heuristics", label, "")
    fig.update_layout(barmode="group", height=420, yaxis=dict(autorange="reversed"))
    if log:
        fig.update_xaxes(type="log")
    return fig
