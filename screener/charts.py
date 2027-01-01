"""Plotly figures with a shared style."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .credit import DISTRESS, GREY, SAFE
from .formatting import number, percent
from .valuation import ValueRange

INK, MUTED, GRID, NEUTRAL = "#e8e8e8", "#9c9c9c", "#2a2a2a", "#8a8a8a"
SURFACE = "#000000"
BLUE, ORANGE, RED = "#338ced", "#e76624", "#dc3c3d"
SERIES = (BLUE, ORANGE, "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263")
ZONE_COLORS = {SAFE: "#0aac23", GREY: "#fbb315", DISTRESS: "#dc3c3d"}


def _style(fig: go.Figure, height: int = 340, **layout) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color=INK, size=13),
        separators=".,", hoverlabel=dict(bgcolor="#141414", font_color=INK),
        legend=dict(orientation="h", y=1.12, x=0), **layout,
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, tickfont_color=MUTED, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, tickfont_color=MUTED, automargin=True)
    return fig


def eps_bridge(before: float, steps: tuple[tuple[str, float], ...], after: float) -> go.Figure:
    steps = tuple((name, v) for name, v in steps if v)  # leave out steps with no effect
    values = [before, *(v for _, v in steps), after]
    fig = go.Figure(go.Waterfall(
        x=["EPS today", *(name.replace(" ", "<br>") for name, _ in steps), "EPS after"],
        y=values,
        measure=["absolute", *["relative"] * len(steps), "total"],
        text=[number(v, 2, sign=0 < i <= len(steps)) for i, v in enumerate(values)],
        textposition="outside", cliponaxis=False,
        increasing_marker_color=BLUE, decreasing_marker_color=RED, totals_marker_color=NEUTRAL,
        connector_line=dict(color=GRID, width=1), width=0.55,
        hovertemplate="%{x}: %{text}<extra></extra>",
    ))
    _style(fig, showlegend=False)
    fig.update_xaxes(tickangle=0, showgrid=False, tickfont_size=11)
    return fig


def sensitivity_heatmap(
    grid: list[list[float]], premiums: list[float], stock_shares: list[float]
) -> go.Figure:
    z = np.array(grid) * 100
    limit = max(float(np.abs(z).max()), 0.1)
    text = [[percent(v / 100, 1, sign=True) for v in row] for row in z]
    # Dark cells get white text.
    ink = [["white" if abs(v) > 0.62 * limit else INK for v in row] for row in z]
    x = [percent(s, 0) for s in stock_shares]
    y = [percent(p, 0) for p in premiums]
    fig = go.Figure(go.Heatmap(
        z=z, x=x, y=y, zmin=-limit, zmax=limit, xgap=2, ygap=2, showscale=False,
        colorscale=[[0, RED], [0.5, "#383838"], [1, BLUE]], customdata=text,
        hovertemplate="Premium %{y}, stock share %{x}<br>EPS effect %{customdata}<extra></extra>",
    ))
    for i, row in enumerate(text):
        for j, label in enumerate(row):
            fig.add_annotation(x=x[j], y=y[i], text=label, showarrow=False,
                               font=dict(color=ink[i][j], size=13))
    _style(fig)
    fig.update_xaxes(title="Share of the price paid in stock", type="category")
    fig.update_yaxes(title="Premium", type="category")
    return fig


def z_scale(score: float, lower: float, upper: float) -> go.Figure:
    low, high = min(0.0, score) - 0.5, max(upper + 1.5, score + 0.5)
    fig = go.Figure()
    for start, end, zone in ((low, lower, DISTRESS), (lower, upper, GREY), (upper, high, SAFE)):
        fig.add_shape(type="rect", x0=start, x1=end, y0=0, y1=1, fillcolor=ZONE_COLORS[zone],
                      opacity=0.3, line_width=0)
        fig.add_annotation(x=(start + end) / 2, y=0.5, text=zone, showarrow=False)
    fig.add_shape(type="line", x0=score, x1=score, y0=-0.1, y1=1.1, line=dict(color=INK, width=3))
    fig.add_annotation(x=score, y=1.1, yanchor="bottom", text=f"<b>{number(score, 2)}</b>",
                       showarrow=False, font_size=16)
    _style(fig, height=130)
    fig.update_yaxes(visible=False, range=[-0.1, 1.7])
    fig.update_xaxes(range=[low, high], showgrid=False, zeroline=False,
                     tickvals=[lower, upper], ticktext=[number(lower, 2), number(upper, 2)])
    return fig


def fan_chart(paths: np.ndarray) -> go.Figure:
    days = np.arange(len(paths))
    p1, p5, p50, p95, p99 = np.percentile(paths, [1, 5, 50, 95, 99], axis=1) * 100
    fig = go.Figure()
    for low, high, name, color in (
        (p1, p99, "98% of paths", "rgba(37,125,224,0.15)"),
        (p5, p95, "90% of paths", "rgba(37,125,224,0.28)"),
    ):
        fig.add_scatter(x=days, y=high, mode="lines", line_width=0, showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=days, y=low, mode="lines", line_width=0, fill="tonexty",
                        fillcolor=color, name=name, customdata=high,
                        hovertemplate="%{y:.1f} to %{customdata:.1f}")
    fig.add_scatter(x=days, y=p50, mode="lines", line=dict(color=BLUE, width=2), name="Median",
                    hovertemplate="%{y:.1f}")
    _style(fig, hovermode="x unified")
    fig.update_xaxes(hoverformat="%d %b %Y", tickformat="%b %Y", nticks=6)
    fig.update_xaxes(title="Trading days")
    fig.update_yaxes(title="Value (start = 100)")
    return fig


def loss_histogram(returns: np.ndarray, var: float, es: float, confidence: float) -> go.Figure:
    counts, edges = np.histogram(returns * 100, bins=80,
                                 range=tuple(np.percentile(returns * 100, [0.05, 99.95])))
    centers = (edges[:-1] + edges[1:]) / 2
    fig = go.Figure(go.Bar(
        x=centers, y=counts / len(returns) * 100, marker_color=BLUE, marker_line_width=0,
        hovertemplate="Return %{x:.1f}%<br>%{y:.2f}% of simulations<extra></extra>",
    ))
    for value, name, anchor, y in ((var, f"VaR {percent(confidence, 0)}", "left", 1.0),
                                   (es, "ES", "right", 1.0)):
        fig.add_vline(x=-value * 100, line=dict(color=INK, width=2,
                                                dash="solid" if name != "ES" else "dot"))
        fig.add_annotation(x=-value * 100, y=y, yref="paper", yanchor="bottom", xanchor=anchor,
                           text=f"{name}: −{percent(value, 1)}", showarrow=False)
    _style(fig, bargap=0.08, showlegend=False)
    fig.update_xaxes(title="Return over the period (%)")
    fig.update_yaxes(title="Share of simulations (%)")
    return fig


def weight_vs_risk(weights: pd.Series, contributions: pd.Series) -> go.Figure:
    order = contributions.sort_values().index
    fig = go.Figure()
    # Plotly draws from the bottom, so risk is added before weight.
    for series, name, color in ((contributions, "Share of risk", ORANGE),
                                (weights, "Weight", BLUE)):
        values = series[order] * 100
        fig.add_bar(y=list(order), x=values, name=name, orientation="h", marker_color=color,
                    text=[percent(v / 100, 0) for v in values], textposition="outside",
                    cliponaxis=False, hovertemplate="%{y}: %{text}<extra>" + name + "</extra>")
    _style(fig, height=110 + 60 * len(order), bargap=0.35, bargroupgap=0.08)
    fig.update_layout(legend_traceorder="reversed")
    longest = max(contributions.max(), weights.max()) * 100
    fig.update_xaxes(visible=False, range=[min(0, contributions.min() * 115), longest * 1.15])
    return fig


def backtest_chart(returns: pd.Series, var: pd.Series) -> go.Figure:
    breaches = returns[returns < -var]
    fig = go.Figure()
    fig.add_scatter(x=returns.index, y=returns * 100, name="Daily return",
                    line=dict(color="#6b6b6b", width=1), hovertemplate="%{y:.2f}%")
    fig.add_scatter(x=var.index, y=-var * 100, name="VaR limit",
                    line=dict(color=BLUE, width=2), hovertemplate="%{y:.2f}%")
    fig.add_scatter(x=breaches.index, y=breaches * 100, name="Breach", mode="markers",
                    marker=dict(color=RED, size=8, line=dict(color=SURFACE, width=2)),
                    hovertemplate="%{y:.2f}%")
    _style(fig, hovermode="x unified")
    fig.update_yaxes(title="Per cent")
    return fig


def pool_loss_chart(
    pool_loss: np.ndarray, probability: np.ndarray, attachment: float
) -> go.Figure:
    hit = pool_loss > attachment + 1e-12
    fig = go.Figure()
    for mask, name, color in ((~hit, "Tranche is safe", BLUE), (hit, "Tranche takes losses", RED)):
        fig.add_bar(x=pool_loss[mask] * 100, y=probability[mask] * 100, name=name,
                    marker_color=color, marker_line_width=0,
                    hovertemplate="Loss %{x:.0f}%<br>Probability %{y:.2f}%<extra></extra>")
    _style(fig, bargap=0.08, barmode="overlay")
    fig.update_xaxes(title="Loss in the whole portfolio (%)", range=[-1, 101])
    fig.update_yaxes(title="Probability (%)")
    return fig


def correlation_chart(
    correlations: list[float], loss_probability: list[float], expected_loss: list[float],
    selected: float,
) -> go.Figure:
    fig = go.Figure()
    for values, name, color in ((loss_probability, "Chance of loss", BLUE),
                                (expected_loss, "Expected loss", ORANGE)):
        fig.add_scatter(x=correlations, y=np.array(values) * 100, name=name, mode="lines",
                        line=dict(color=color, width=2), hovertemplate="%{y:.2f}%")
    fig.add_vline(x=selected, line=dict(color=NEUTRAL, width=1, dash="dot"))
    _style(fig, hovermode="x unified")
    fig.update_xaxes(title="Correlation", hoverformat=".2f")
    fig.update_yaxes(title="Per cent", rangemode="tozero")
    return fig


def collateral_chart(
    falls: np.ndarray, calls: np.ndarray, limits: dict[str, float], selected: float
) -> go.Figure:
    fig = go.Figure(go.Scatter(x=falls * 100, y=calls, mode="lines", name="Collateral call",
                               line=dict(color=BLUE, width=2),
                               hovertemplate="Price fall %{x:.0f}%<br>Collateral %{y:.1f}bn"
                                             "<extra></extra>"))
    for name, value in limits.items():
        fig.add_hline(y=value, line=dict(color=NEUTRAL, width=1, dash="dash"),
                      annotation_text=f"{name}: {number(value, 1)}",
                      annotation_position="top left", annotation_font_color=INK)
    marked = float(np.interp(selected, falls, calls))
    fig.add_scatter(x=[selected * 100], y=[marked], mode="markers", hoverinfo="skip",
                    marker=dict(color=BLUE, size=10, line=dict(color=SURFACE, width=2)))
    _style(fig, showlegend=False)
    fig.update_xaxes(title="Price fall of the insured security (%)")
    fig.update_yaxes(title="Billions", rangemode="tozero")
    return fig


def football_field(ranges: list[ValueRange], price: float, offer: float | None) -> go.Figure:
    ranges = list(reversed(ranges))  # Plotly draws from the bottom
    names = [r.method for r in ranges]
    fig = go.Figure(go.Bar(
        y=names, x=[r.high - r.low for r in ranges], base=[r.low for r in ranges],
        orientation="h", marker_color=BLUE, width=0.45, showlegend=False,
        customdata=[[number(r.low, 1), number(r.mid, 1), number(r.high, 1)] for r in ranges],
        hovertemplate="%{y}<br>%{customdata[0]} to %{customdata[2]}, "
                      "middle %{customdata[1]}<extra></extra>"))
    fig.add_scatter(y=names, x=[r.mid for r in ranges], mode="markers", hoverinfo="skip",
                    showlegend=False, marker=dict(symbol="line-ns", size=20,
                                                  line=dict(color="white", width=3)))
    for r in ranges:
        for value, anchor in ((r.low, "right"), (r.high, "left")):
            fig.add_annotation(x=value, y=r.method, text=number(value, 0), showarrow=False,
                               xanchor=anchor, xshift=-4 if anchor == "right" else 4)
    lines = [(price, "Price", "solid")] + ([(offer, "Bid", "dot")] if offer else [])
    for value, name, dash in lines:
        fig.add_vline(x=value, line=dict(color=INK, width=1.5, dash=dash))
        fig.add_annotation(x=value, y=1, yref="paper", yanchor="bottom", showarrow=False,
                           xanchor="right" if name == "Price" else "left",
                           text=f"{name} {number(value, 0)}")
    _style(fig, height=90 + 52 * len(ranges))
    low = min([r.low for r in ranges] + [price])
    high = max([r.high for r in ranges] + [offer or price])
    pad = (high - low) * 0.1
    fig.update_xaxes(title="Value per share", range=[low - pad, high + pad])
    return fig


def score_bars(categories: dict[str, float | None]) -> go.Figure:
    shown = [(name, value) for name, value in reversed(categories.items()) if value is not None]
    fig = go.Figure(go.Bar(
        y=[n for n, _ in shown], x=[v for _, v in shown], orientation="h", width=0.5,
        marker_color=BLUE, text=[number(v) for _, v in shown], textposition="outside",
        cliponaxis=False, hovertemplate="%{y}: %{text} of 100<extra></extra>"))
    _style(fig, height=70 + 36 * len(shown), showlegend=False)
    fig.update_xaxes(range=[0, 108], tickvals=[0, 50, 100])
    return fig


def price_lines(prices: pd.DataFrame, names: dict[str, str], unit: str, height: int = 340) -> go.Figure:
    """One line per series. Color follows the place in the list, so the company is always first."""
    fig = go.Figure()
    for i, column in enumerate(prices):
        series = prices[column].dropna()
        fig.add_scatter(x=series.index, y=series, name=names.get(column, column), mode="lines",
                        line=dict(color=SERIES[i % len(SERIES)], width=2),
                        hovertemplate="%{y:,.1f}")
    _style(fig, height=height, hovermode="x unified", showlegend=len(prices.columns) > 1)
    fig.update_yaxes(title=unit)
    if len(prices.columns) > 3:  # many names take several lines on a phone
        fig.update_layout(legend=dict(y=-0.25, yanchor="top"))
    fig.update_xaxes(hoverformat="%d %b %Y", tickformat="%b %Y", nticks=6)
    return fig


def yield_curves(curves: dict[str, pd.Series], height: int = 340) -> go.Figure:
    fig = go.Figure()
    for i, (name, points) in enumerate(curves.items()):
        fig.add_scatter(x=list(points.index), y=points * 100, name=name, mode="lines+markers",
                        line=dict(color=SERIES[i], width=2), marker=dict(size=7),
                        hovertemplate="%{x:.3g} years: %{y:.2f}%")
    _style(fig, height=height)
    fig.update_xaxes(title="Maturity (years)", type="log", tickvals=[0.25, 0.5, 1, 2, 3, 5, 10, 30],
                     ticktext=["3m", "6m", "1", "2", "3", "5", "10", "30"])
    fig.update_yaxes(title="Per cent")
    return fig


def sentiment_bars(dates: list, scores: list[float], titles: list[str]) -> go.Figure:
    """One bar per week, above zero when the news is positive."""
    fig = go.Figure(go.Bar(x=dates, y=scores, customdata=titles,
                           marker_color=[BLUE if s >= 0 else RED for s in scores],
                           hovertemplate="Week of %{x|%d %b %Y}: %{y:.2f}<br>%{customdata}"
                                         "<extra></extra>"))
    _style(fig, height=220, showlegend=False)
    fig.update_xaxes(tickformat="%b %Y", nticks=6)
    fig.update_yaxes(range=[-1, 1], tickvals=[-1, 0, 1], ticktext=["Negative", "Neutral", "Positive"])
    return fig


def value_heatmap(grid: list[list[float]], x: list[str], y: list[str], x_title: str, y_title: str,
                  center: float, show, hover: str) -> go.Figure:
    """Table where color shows the distance from `center`: blue above, red below."""
    z = np.array(grid) - center
    limit = max(float(np.abs(z).max()), 1e-9)
    fig = go.Figure(go.Heatmap(
        z=z, x=x, y=y, zmin=-limit, zmax=limit, xgap=2, ygap=2, showscale=False,
        colorscale=[[0, RED], [0.5, "#383838"], [1, BLUE]],
        text=[[show(v) for v in row] for row in grid], texttemplate="%{text}",
        textfont=dict(color="white", size=13), hovertemplate=hover + "<extra></extra>"))
    _style(fig, height=110 + 42 * len(y))
    fig.update_xaxes(title=x_title, type="category")
    fig.update_yaxes(title=y_title, type="category")
    return fig


def risk_return(
    frontier: pd.DataFrame, assets: pd.DataFrame, portfolios: dict[str, tuple[float, float]]
) -> go.Figure:
    """Risk against expected return: the frontier, the stocks and the portfolios compared."""
    fig = go.Figure()
    fig.add_scatter(x=frontier["volatility"] * 100, y=frontier["return"] * 100, mode="lines",
                    name="Best possible", line=dict(color=NEUTRAL, width=2), hoverinfo="skip")
    hover = "%{text}<br>Risk %{x:.1f}%<br>Return %{y:.1f}%<extra></extra>"
    # Alternate labels above and below, so neighbours do not cover each other.
    assets = assets.sort_values("volatility")
    places = ["top center" if i % 2 else "bottom center" for i in range(len(assets))]
    fig.add_scatter(x=assets["volatility"] * 100, y=assets["return"] * 100, mode="markers+text",
                    name="Stocks", text=list(assets.index), textposition=places,
                    textfont=dict(color=MUTED, size=11), cliponaxis=False,
                    marker=dict(color=MUTED, size=8), hovertemplate=hover)
    for (name, (x, y)), color in zip(portfolios.items(), SERIES):
        fig.add_scatter(x=[x * 100], y=[y * 100], mode="markers", name=name, text=[name],
                        marker=dict(color=color, size=14, line=dict(color=SURFACE, width=2)),
                        hovertemplate=hover)
    _style(fig, height=380)
    fig.update_xaxes(title="Volatility (%)")
    fig.update_yaxes(title="Expected return (%)")
    return fig
