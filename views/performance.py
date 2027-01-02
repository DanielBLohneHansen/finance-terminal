"""Performance: return, largest fall and Sharpe ratio for the strategies in the app, side by side."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from portfolio_optimizer.metrics import realized_metrics
from screener import charts, risk
from screener.formatting import number, percent
from screener.yahoo import DataError
from terminal import prediction

from .common import active, chart, home_index, load_closes, load_volume, metrics, symbol_name
from .machine_learning import run_models
from .optimise import NAMES, WINDOW, walk_forward
from .portfolio import history, portfolio_fields

MODEL = "logistic"


def _series(held: dict[str, float], goal: str, cap: float, rate: float, threshold: float,
            cost: float) -> tuple[pd.DataFrame, list[str]]:
    """Daily returns per strategy on shared days, and what had to be left out."""
    company, found, missing = active(), {}, []
    returns = history(list(held), "10y")
    found["Your portfolio"] = risk.portfolio_returns(returns, pd.Series(held)[returns.columns].to_numpy())
    if len(held) >= 2 and len(returns) > WINDOW + 60:
        # No lower limit than what makes it possible to place all the money.
        limit = max(cap, 1 / len(held))
        found[f"Optimized: {NAMES[goal]}"] = walk_forward(returns, rate, limit, cost).returns[goal]
    else:
        missing.append("The optimizer needs two stocks and more than three years of shared prices.")
    try:
        result = run_models(load_volume(company.ticker))
        found[f"ML signal: {company.name}"] = prediction.strategy_returns(
            result.returns, result.probability[MODEL], threshold, cost)
        found[company.name] = result.returns
    except (ValueError, DataError) as error:
        missing.append(f"ML signal: {error}")
    try:
        index = home_index(company.ticker)
        found[symbol_name(index)] = load_closes([index])[index].dropna().pct_change().dropna()
    except DataError as error:
        missing.append(str(error))
    return pd.DataFrame(found).dropna(), missing


def render() -> None:
    held = portfolio_fields()
    if held is None:
        return
    a, b, c, d, e, f, shown_at = st.columns([3, 2, 2, 2, 2, 2, 3])
    goal = a.selectbox("Optimizer target", list(NAMES), format_func=NAMES.get, key="perf_goal")
    cap = b.slider("Max per stock (%)", 10, 100, 40, 5, key="perf_cap") / 100
    threshold = c.slider("ML says up from (%)", 40, 60, 50, 1, key="perf_threshold") / 100
    cost = d.slider("Trading cost (%)", 0.0, 0.5, 0.1, 0.05, key="perf_cost") / 100
    rate = e.slider("Risk-free rate (%)", 0.0, 8.0, 4.0, 0.25, key="perf_rate") / 100
    years = f.slider("Years back", 1, 5, 3, key="perf_years")
    try:
        returns, missing = _series(held, goal, cap, rate, threshold, cost)
    except DataError as error:
        st.error(str(error))
        return
    if not returns.empty:
        returns = returns.loc[returns.index[-1] - pd.DateOffset(years=years):]
    if len(returns) < 60:
        st.info("Too little shared price history to compare.")
        return
    shown = shown_at.selectbox("Strategy in the numbers", list(returns), key="perf_shown")
    figures = {s: realized_metrics(returns[s], rate) for s in returns}
    growth = (1 + returns).cumprod()
    best = figures[shown]
    metrics([
        ("Cumulative return", percent(float(growth[shown].iloc[-1] - 1), sign=True)),
        ("Largest fall", percent(best["max_drawdown"])), ("Sharpe ratio", number(best["sharpe"], 2)),
        ("Return per year", percent(best["annual_return"], sign=True)),
    ])
    short = {s: s.split(":")[0] for s in returns}
    drawing, numbers = st.tabs(["Charts", "All strategies"])
    left, right = drawing.columns(2)
    left.markdown("**Cumulative return (start = 100)**")
    chart(left, charts.price_lines(growth * 100, short, "Value"))
    right.markdown("**Fall from the previous peak (%)**")
    fall = (growth / growth.cummax().clip(lower=1) - 1) * 100
    chart(right, charts.price_lines(fall, short, "Per cent"))
    numbers.dataframe(pd.DataFrame([{
        "Strategy": s, "Cumulative return": percent(float(growth[s].iloc[-1] - 1)),
        "Return per year": percent(f["annual_return"]), "Volatility": percent(f["volatility"]),
        "Largest fall": percent(f["max_drawdown"]), "Sharpe": number(f["sharpe"], 2),
        "Sortino": number(f["sortino"], 2)} for s, f in figures.items()]), hide_index=True, row_height=28)
    for reason in missing:
        numbers.caption(reason)
    numbers.caption(f"{returns.index[0]:%d %b %Y}–{returns.index[-1]:%d %b %Y}, only days when all have "
               "prices. The optimizer and the ML model only use data from before each day, and pay the "
               "trading cost. Your portfolio is held at the same weights without cost. Portfolios are "
               "in NOK, the stock and the index in their own currency. If you move the sliders until "
               "the past looks good, the result says little about the future.")
