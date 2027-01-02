"""SPO: a return model trained on how good the portfolio becomes, against one trained on forecast error."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from portfolio_optimizer import backtest, decision, metrics
from screener import charts
from screener.formatting import DASH, number, percent
from screener.yahoo import DataError

from . import holdings
from .common import chart, percent_input, risk_free
from .common import metrics as show_metrics
from .optimise import WINDOW

NAMES = {"spo": "SPO", "two_stage": "Two-stage", "equal_weight": "Equal weight"}
MOST_STOCKS = 12  # training time grows with the number of stocks
HOW = """
1. **Same start.** Both models see the same four facts about each stock: the return last year and last
   month, the volatility and the fall from the top. Both are linear, and both portfolios balance return
   against risk in the same way.
2. **Two-stage** learns to forecast returns with the smallest possible error. Then it builds the portfolio.
   It works just as hard on errors that never change the portfolio.
3. **SPO** (Smart Predict-then-Optimize) is trained on the *decision loss*: how much worse the portfolio did
   than the best one in hindsight. An error only counts if it leads to a worse portfolio.
4. **The trick.** The decision loss jumps and cannot be minimized directly. SPO+ replaces it with a smooth
   upper limit, from Elmachtoub and Grigas (*Management Science*, 2022).
5. **No look-ahead.** Every quarter the models train only on quarters that were already over.

How hard the models are held back was chosen on US stocks up to 2010. Two-stage ended up held back so hard that
it is close to the portfolio with the lowest risk. In the full test on three markets, `studies/decision.md`, SPO
did not beat two-stage or equal weight. On invented stocks with a real pattern it did find it.
"""


@st.cache_data(ttl=3600, max_entries=20, show_spinner="Training on past decisions …")
def learn(returns: pd.DataFrame, cap: float):
    """The test on unseen data, the decision quality, and the coefficients and weights today."""
    learner = decision.Learner(returns, cap)
    test = backtest.walk_forward(returns, WINDOW, max_weight=cap, strategies=tuple(NAMES),
                                 learner=learner)
    quality = decision.quality(learner.log)
    today = pd.DataFrame({m: learner.weights(len(returns), m) for m in decision.METHODS})
    return test, quality, pd.DataFrame(learner.theta, index=list(decision.FEATURES)), today


def render(held: dict[str, float], returns: pd.DataFrame) -> None:
    count = len(held)
    if not 3 <= count <= MOST_STOCKS:
        st.info(f"SPO needs between 3 and {MOST_STOCKS} stocks.")
        return
    if len(returns) < WINDOW + 252:
        st.info("SPO needs at least four years of shared prices.")
        return
    try:
        base, source = risk_free("NOK", 0.25)
    except DataError as error:
        base, source = 0.04, f"Set to 4%. {error}"
    a, b = st.columns(2)
    lowest = float(np.ceil(100 / count))
    cap = percent_input(a, "Max per stock (%)", max(40.0, lowest), f"spo_cap_{count}", low=lowest, step=5.0)
    rate = percent_input(b, "Risk-free rate (%)", round(base * 100, 2), "spo_rate", low=-2.0, high=30.0,
                         step=0.1, help=source)
    test, quality, learned, today = learn(returns, cap)
    realized = test.summary(rate)
    gap = metrics.sharpe_difference(test.returns, "two_stage", rate).loc["spo"]
    equal = metrics.sharpe_difference(test.returns, "equal_weight", rate).loc["spo"]
    show_metrics([
        *((f"Sharpe, {NAMES[s]}", number(realized.loc[s, "sharpe"], 2)) for s in NAMES),
        ("Decision loss, SPO", percent(quality.loc["spo", "regret"], 2)),
        ("Decision loss, two-stage", percent(quality.loc["two_stage", "regret"], 2))])
    st.info(f"**SPO {_verdict(gap)} two-stage, and {_verdict(equal)} equal weight.** The difference in "
            f"Sharpe ratio is {_interval(gap)} and {_interval(equal)} (95% interval).")

    tested, now, regimes, how = st.tabs(["Test on unseen data", "Weights today",
                                         "Rising and falling markets", "How it works"])
    left, right = tested.columns([2, 3])
    left.markdown("**Value of NOK 100, after trading costs**")
    chart(left, charts.price_lines((1 + test.returns).cumprod() * 100, NAMES, "NOK"))
    right.markdown("**Result per method**")
    right.dataframe(pd.DataFrame([{
        "Method": NAMES[s], "Per year": percent(r["annual_return"]), "Volatility": percent(r["volatility"]),
        "Sharpe": number(r["sharpe"], 2), "CVaR 95%, one day": percent(r["cvar"]),
        "Largest fall": percent(r["max_drawdown"]), "Turnover": percent(r["turnover"], 0)}
        for s, r in realized.iterrows()]), hide_index=True, row_height=28)
    right.dataframe(pd.DataFrame([{
        "Per unseen quarter": NAMES[m], "Decision loss": percent(q["regret"], 2),
        "Forecast error": percent(q["error"]), "Return ranking": number(q["ranking"], 2)}
        for m, q in quality.iterrows()]), hide_index=True, row_height=28)
    right.caption(f"{test.returns.index[0]:%b %Y}–{test.returns.index[-1]:%b %Y}, trading cost 0.1%. Decision "
                  "loss is how much worse the portfolio did than the best one in hindsight, after a charge for "
                  "risk. Return ranking is the correlation between forecast and actual order: 0 is guessing.")

    left, right = now.columns(2)
    own = pd.Series(held)[today.index]
    left.dataframe(pd.DataFrame([{
        "Stock": holdings.name(t), "Now": percent(own[t]),
        **{NAMES[m]: percent(today.loc[t, m]) for m in decision.METHODS}} for t in today.index]),
        hide_index=True, row_height=28)
    left.button("Use the SPO weights", key="btn_use_spo", type="primary", on_click=holdings.set_weights,
                args=(today["spo"].to_dict(),))
    right.markdown("**What the models have learned**")
    right.dataframe(pd.DataFrame([{
        "Fact about the stock": decision.FEATURES[f],
        **{NAMES[m]: percent(learned.loc[f, m], 1, sign=True) for m in decision.METHODS}}
        for f in learned.index]), hide_index=True, row_height=28)
    right.caption("Extra expected return per year for a stock that is one standard deviation above the others. "
                  "SPO chooses the numbers that gave good portfolios, so they are not honest return forecasts.")

    table = decision.by_regime(test.returns)
    regimes.dataframe(pd.DataFrame([{
        "Market": regime, "Quarters": number(r["quarters"]),
        **{NAMES[s]: percent(r[s], 1, sign=True) for s in NAMES}} for regime, r in table.iterrows()]),
        hide_index=True, row_height=28, placeholder=DASH)
    regimes.caption("Average return per quarter. A quarter is rising or falling when equal weight moved more "
                    "than 5%. The quarters are sorted after the fact: nobody knows the market in advance.")
    how.markdown(HOW)


def _verdict(gap: pd.Series) -> str:
    return "beats" if gap["low"] > 0 else "loses to" if gap["high"] < 0 else "is not certainly different from"


def _interval(gap: pd.Series) -> str:
    return f"{number(gap['low'], 2, sign=True)} to {number(gap['high'], 2, sign=True)}"
