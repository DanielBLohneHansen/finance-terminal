"""Portfolio: optimization, risk and the companies in it."""

import numpy as np
import pandas as pd
import streamlit as st

from screener import charts, demo, risk
from screener.formatting import DASH, multiple, number, percent
from screener.signals import pending_deal, scan_news
from screener.yahoo import DataError
from terminal import sentiment

from . import holdings, learning, multiples, optimise
from .common import (
    cached_prices, chart, go_to, is_live, load_many, load_news_many, pick_tickers, read_sentiment,
    today, z_label,
)


def history(tickers: list[str], period: str) -> pd.DataFrame:
    """Daily returns in NOK."""
    prices = cached_prices(tickers, period) if is_live() else demo.price_history(tickers, 1500)
    return prices.pct_change().dropna()


def portfolio_fields() -> dict[str, float] | None:
    """Fields for stocks, weights and value."""
    left, middle, right = st.columns([6, 1.5, 2], vertical_alignment="bottom")
    with left:
        tickers = pick_tickers("Stocks in the portfolio", "portfolio", holdings.LIVE_DEFAULT,
                               holdings.DEMO_DEFAULT)
    right.number_input("Portfolio value (NOK)", 1_000, value=1_000_000, step=100_000,
                       key="portfolio_value")
    if not tickers:
        st.info("Choose at least one stock.")
        return None
    with middle.popover("Weights", width="stretch"):
        columns = st.columns(2)
    for i, t in enumerate(tickers):
        st.session_state.setdefault(holdings.weight_key(t), round(100 / len(tickers), 1))
        columns[i % 2].number_input(f"{holdings.name(t)} (%)", 0.0, 100.0, step=5.0,
                                    key=holdings.weight_key(t), format="%g")
    held = holdings.weights()
    if not held:
        st.error("At least one weight must be above zero.")
        return None
    if abs(sum(st.session_state[holdings.weight_key(t)] for t in tickers) - 100) > 0.5:
        columns[0].caption("The weights are scaled to 100%.")
    return held


def _companies(held: dict[str, float]) -> None:
    """Total score, credit and news per stock, weighted into one number for the portfolio."""
    found = load_many(list(held))
    companies = {t: c for t, c in found.items() if not isinstance(c, str)}
    for ticker, problem in found.items():
        if isinstance(problem, str):
            st.warning(f"{ticker}: {problem}")
    news = load_news_many(list(companies.values()))
    rows, scored = [], []
    for ticker, company in companies.items():
        items = news[ticker] or []
        score = multiples.company_score(company).total
        mood = sentiment.overall(read_sentiment(items), today())
        if score is not None:
            scored.append((held[ticker], score))
        rows.append({
            "Company": company.name, "Weight": percent(held[ticker]), "Total score": number(score),
            "P/E": multiple(company.pe), 'Altman Z"': z_label(company),
            "News": DASH if mood is None else sentiment.describe(mood),
            "Alert": "⚠ Possible deal" if pending_deal(scan_news(items), today()) else ""})
    if scored:
        covered = sum(w for w, _ in scored)
        st.metric("Total score for the portfolio", f"{sum(w * s for w, s in scored) / covered:.0f} of 100")
    st.dataframe(pd.DataFrame(rows), hide_index=True, row_height=28)
    st.caption("The total score is the average of the companies, weighted as the portfolio. An alert means "
               "that the company may be part of a deal. Run the numbers in MA.")
    with st.container(horizontal=True):
        for ticker, company in companies.items():
            st.button(f"{company.name} ›", key=f"btn_open_{ticker}", type="tertiary",
                      on_click=_open, args=(ticker,))


def _open(ticker: str) -> None:
    st.session_state.ticker = ticker
    go_to("DES")


def render() -> None:
    held = portfolio_fields()
    if held is None:
        return
    view = st.segmented_control("Show", ["Optimization", "SPO", "Risk", "Companies"], default="Optimization",
                                key="portfolio_view", label_visibility="collapsed") or "Optimization"
    try:
        if view == "Optimization":
            optimise.render(held, history(list(held), "10y"))
        elif view == "SPO":
            learning.render(held, history(list(held), "10y"))
        elif view == "Risk":
            _risk(held)
        else:
            _companies(held)
    except DataError as error:
        st.error(str(error))


def _risk(held: dict[str, float]) -> None:
    a, b, c = st.columns(3)
    confidence = a.selectbox("Confidence level", [0.95, 0.99], key="confidence",
                             format_func=lambda x: percent(x, 0))
    horizon = b.selectbox("Horizon (trading days)", [1, 10, 21, 63, 252], index=1,
                          key="horizon")
    fat_tails = c.selectbox("Distribution in Monte Carlo", [True, False], key="fat_tails",
                            format_func=lambda x: "Student-t" if x else "Normal")

    returns = history(list(held), "3y")
    weights, value = np.array(list(held.values())), holdings.value()
    names = {t: holdings.name(t) for t in held}
    if len(returns) < 60:
        st.error("Too little shared price history to calculate risk.")
        return
    portfolio = risk.portfolio_returns(returns, weights)
    simulation = risk.monte_carlo(returns, weights, confidence, horizon, fat_tails=fat_tails)
    estimates = {
        "Historical": risk.historical_var(portfolio, confidence, horizon),
        "Parametric": risk.parametric_var(portfolio, confidence, horizon),
        "EWMA": risk.ewma_var(portfolio, confidence, horizon),
        "Monte Carlo": simulation.risk,
    }
    st.write(f"**With {percent(confidence, 0)} probability the portfolio loses no more than "
             f"{number(simulation.risk.var * value)} over {horizon} trading days** "
             "(Monte Carlo).")
    loss, paths, origin = st.tabs(["Value at risk", "Simulation", "Sources and backtest"])
    loss.dataframe(pd.DataFrame(
        [(name, percent(e.var), number(e.var * value), percent(e.es), number(e.es * value))
         for name, e in estimates.items()],
        columns=["Method", "VaR", "VaR (amount)", "Expected Shortfall", "ES (amount)"]),
        hide_index=True, row_height=28)
    loss.caption("EWMA puts most weight on recent weeks. If it is higher than the others, the "
               "market has recently become rougher. The largest peak-to-trough fall in the last three "
               f"years is {percent(risk.max_drawdown(portfolio))}."
               + (" Prices in other currencies are converted to NOK." if is_live() else ""))

    left, right = paths.columns(2)
    left.markdown("**Simulated outcomes** (10,000 paths)")
    chart(left, charts.loss_histogram(
        simulation.terminal_returns, simulation.risk.var, simulation.risk.es, confidence))
    if horizon > 1:
        right.markdown("**Portfolio value over time**")
        chart(right, charts.fan_chart(simulation.paths))

    left, right = origin.columns(2)
    left.markdown("**Where does the risk come from?**")
    chart(left, charts.weight_vs_risk(
        pd.Series(weights, index=returns.columns).rename(names),
        risk.risk_contributions(returns, weights).rename(names)))
    right.markdown("**Backtest of one-day VaR**")
    if len(portfolio) <= 300:
        right.info("Needs more than 300 days of history.")
        return
    method = right.radio("Method", ["historical", "ewma"], horizontal=True, key="backtest",
                         format_func={"historical": "Historical", "ewma": "EWMA"}.get,
                         label_visibility="collapsed")
    test = risk.backtest_var(portfolio, confidence, method=method)
    chart(right, charts.backtest_chart(test.returns, test.var))
    count = "right" if test.p_value > 0.05 else "wrong"
    text = (f"{test.exceptions} breaches in {test.observations} days, expected "
            f"{number(test.expected, 0)}. The number looks {count} (Kupiec, p = "
            f"{number(test.p_value, 2)}).")
    if test.independence_p is not None:
        spread = ("are spread out" if test.independence_p > 0.05 else "cluster, so the model "
                  "reacts too late")
        text += f" The breaches {spread} (Christoffersen, p = {number(test.independence_p, 2)})."
    right.caption(text)
