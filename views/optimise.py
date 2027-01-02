"""Optimization: proposes weights, explains them and tests the methods on unseen data."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import streamlit as st

from portfolio_optimizer import backtest, explain, metrics, optimize, score
from screener import charts
from screener.formatting import DASH, number, percent
from screener.yahoo import DataError
from terminal import local_ai

from . import holdings
from .common import chart, markdown_safe, percent_input, risk_free
from .common import metrics as show_metrics

WINDOW = 756    # trading days in the estimates, three years
NAMES = {
    "blend": "Blend of methods", "max_sharpe": "Max Sharpe", "min_volatility": "Minimum risk",
    "risk_parity": "Risk parity", "hrp": "Hierarchical risk parity",
    "max_diversification": "Max diversification", "min_cvar": "Minimum tail loss",
    "equal_weight": "Equal weight",
}
GOALS = {
    "blend": "The average of the six methods below, so an error in one counts less.",
    "max_sharpe": "Highest expected return per unit of risk.",
    "min_volatility": "Smallest possible swings.",
    "risk_parity": "Every stock accounts for the same share of the risk.",
    "hrp": "Groups stocks that are alike, and spreads the risk between the groups.",
    "max_diversification": "Stocks that move as independently of each other as possible.",
    "min_cvar": "Smallest possible loss on the 5% worst days.",
    "equal_weight": "The same amount in every stock.",
}


@st.cache_data(ttl=3600, max_entries=20, show_spinner="Testing the methods …")
def walk_forward(returns: pd.DataFrame, rate: float, cap: float,
                 cost: float = 0.001) -> backtest.Backtest:
    return backtest.walk_forward(returns, WINDOW, rf=rate, max_weight=cap, cost_bps=cost * 10_000)


def render(held: dict[str, float], returns: pd.DataFrame) -> None:
    count = len(held)
    if count < 2:
        st.info("Optimization needs at least two stocks.")
        return
    if len(returns) < 120:
        st.error("Too little shared price history to optimize.")
        return
    try:
        base, source = risk_free("NOK", 0.25)
    except DataError as error:
        base, source = 0.04, f"Set to 4%. {error}"
    a, b, c = st.columns([2, 1, 1])
    strategy = a.selectbox("Target", list(NAMES), format_func=NAMES.get, key="strategy")
    lowest = float(np.ceil(100 / count))
    cap = percent_input(b, "Max per stock (%)", max(40.0, lowest), f"cap_{count}", low=lowest,
                        step=5.0)
    rate = percent_input(c, "Risk-free rate (%)", round(base * 100, 2), "rf_portfolio", low=-2.0,
                         high=30.0, step=0.1, help=source)

    est = optimize.estimate(returns.tail(WINDOW))
    if strategy == "max_sharpe" and est.mu.max() <= rate:
        st.info("None of the stocks is expected to beat the risk-free rate, so this goal cannot be used. "
                "Choose Minimum risk, for example.")
        return
    proposal = optimize.optimize(est, strategy, rate, cap)
    own = pd.Series(held)[est.mu.index]
    equal = optimize.optimize(est, "equal_weight", rate, cap)
    figures = {name: metrics.portfolio_metrics(w, est, rate)
               for name, w in (("Proposal", proposal), ("Yours", own), ("Equal weight", equal))}
    now, new = figures["Yours"], figures["Proposal"]
    show_metrics([
        (label, f"{show(now[key])} → {show(new[key])}") for label, key, show in (
            ("Expected return", "return", percent), ("Volatility", "volatility", percent),
            ("Sharpe ratio", "sharpe", lambda x: number(x, 2)),
            ("Equals this many equal positions", "effective_holdings", lambda x: number(x, 1)))])
    st.caption(f"{GOALS[strategy]} The figures show your portfolio → the proposal. Expected return builds on the last three "
               "years and is very uncertain. Risk is easier to estimate.")

    weights, tested_tab, why = st.tabs(["Proposed weights", "Would it have worked?",
                                        "Why these weights?"])
    assets = metrics.asset_breakdown(proposal, est, rate, cap)
    left, right = weights.columns(2)
    left.dataframe(pd.DataFrame([{
        "Stock": holdings.name(t), "Now": percent(own[t]), "Proposal": percent(r["weight"]),
        "Change (NOK)": number((r["weight"] - own[t]) * holdings.value(), sign=True),
        "Share of risk": percent(r["risk_share"], 0)} for t, r in assets.iterrows()]),
        hide_index=True, row_height=28)
    left.button("Use the proposal", key="btn_use_weights", type="primary",
                on_click=holdings.set_weights, args=(proposal.to_dict(),))
    right.markdown("**Risk and expected return**")
    singles = pd.DataFrame({"volatility": np.sqrt(np.diag(est.cov)), "return": est.mu})
    same = np.allclose(own, equal, atol=1e-3)  # avoid two points on top of each other
    chart(right, charts.risk_return(
        optimize.efficient_frontier(est, cap), singles.rename(index=holdings.name),
        {name: (f["volatility"], f["return"]) for name, f in figures.items()
         if not (same and name == "Equal weight")}))

    with tested_tab:
        tested = _test(returns, strategy, rate, cap)
    with why:
        _explain(explain.build_facts(strategy, new, assets, rate, cap, figures["Equal weight"],
                                     tested))


def _test(returns: pd.DataFrame, strategy: str, rate: float, cap: float) -> dict | None:
    """The methods traded forward in time. Returns the numbers the explanation may use."""
    if len(returns) < WINDOW + 252:
        st.info("The test needs at least four years of shared prices.")
        return None
    test = walk_forward(returns, rate, cap)
    realized = test.summary(rate)
    points = score.score(realized, score.load_score_config())
    gap = metrics.sharpe_difference(test.returns, "equal_weight", rate)
    shown = list(dict.fromkeys([strategy, "equal_weight"]))
    left, right = st.columns([2, 3])
    left.markdown("**Value of NOK 100, after trading costs**")
    chart(left, charts.price_lines((1 + test.returns[shown]).cumprod() * 100, NAMES, "NOK"))
    right.markdown("**Total score per method**")
    right.dataframe(pd.DataFrame([{
        "Method": NAMES[s], "Score": number(points.loc[s, "total"]),
        "Sharpe": number(realized.loc[s, "sharpe"], 2),
        "Against equal weight (95%)": DASH if s == "equal_weight" else
        f"{number(gap.loc[s, 'low'], 2, sign=True)} to {number(gap.loc[s, 'high'], 2, sign=True)}",
        "Per year": percent(realized.loc[s, "annual_return"]),
        "Largest fall": percent(realized.loc[s, "max_drawdown"]),
        "Turnover": percent(realized.loc[s, "turnover"], 0)} for s in points.index]),
        hide_index=True, row_height=28)
    certain = [NAMES[s] for s in gap.index if s != "equal_weight" and gap.loc[s, "low"] > 0]
    verdict = ("No method beats equal weight with statistical certainty here." if not certain
               else f"Certainly better than equal weight here: {', '.join(certain)}.")
    st.write(f"**{verdict}**")
    st.caption(f"Tested {test.returns.index[0]:%b %Y}–{test.returns.index[-1]:%b %Y}. Every quarter "
               "the methods only see the three years before. The cost is 0.1% of what is "
               "traded, and today's risk-free rate is used for the whole period. The interval is for "
               "the difference in Sharpe ratio. The score weights are in `portfolio_optimizer/score.toml`.")
    both = realized.join(points["total"])
    return {"strategies": {s: both.loc[s].to_dict() for s in shown},
            "difference": gap.loc[strategy].to_dict()}


def _explain(facts: dict) -> None:
    key = f"explained_{hash(str(facts))}"
    models = local_ai.installed_models()
    if models and st.button("Explain with local AI", key="btn_explain"):
        model = local_ai.MODEL if local_ai.MODEL in models else models[0]
        with st.spinner("The model is writing …"):
            st.session_state[key] = explain.explain(facts, model=model)
    result = st.session_state.get(key) or explain.explain(facts, use_ai=False)
    if result.note:
        st.caption(markdown_safe(result.note))
    if result.unsupported:
        st.warning("These numbers are not found in the calculations: " + ", ".join(result.unsupported))
    # The model's answer is not trusted: no images, hidden links or HTML.
    text = re.sub(r"([\[\]<>$])", r"\\\1", result.text) if result.source == "ai" else result.text
    st.markdown(text)
    st.caption("Written by a local language model from the numbers above." if result.source == "ai"
               else "Written with fixed rules from the numbers above.")
