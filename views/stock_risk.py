"""Risk in one stock: market, tail and credit."""

import pandas as pd
import streamlit as st

from screener import charts, risk
from screener.credit import merton
from screener.formatting import number, percent
from screener.yahoo import DataError

from .common import active, attempt, chart, home_index, load_closes, metrics, symbol_name, z_label
from .dcf import estimate_beta

SHOCKS = (-0.10, -0.20, -0.35)


def render() -> None:
    company = active()
    index = home_index(company.ticker)
    prices = load_closes([company.ticker, index])
    returns = prices[company.ticker].dropna().pct_change().dropna().iloc[-756:]
    if len(returns) < 60:
        st.info("Too little price history to calculate risk.")
        return
    try:
        beta, reason = estimate_beta(company), None
    except (ValueError, DataError) as error:
        beta, reason = None, str(error)
    now = float(risk.ewma_volatility(returns).iloc[-1]) * risk.TRADING_DAYS**0.5
    credit, _ = attempt(lambda: merton(company))
    metrics([
        ("Volatility, 3 years", percent(returns.std() * risk.TRADING_DAYS**0.5)),
        ("Volatility now (EWMA)", percent(now)),
        ("Beta, measured", number(beta.raw, 2) if beta else "–"),
        ("Largest fall, 3 years", percent(risk.max_drawdown(returns))),
        ("VaR 95%, one day", percent(risk.historical_var(returns, 0.95).var)),
        ("VaR 99%, one day", percent(risk.historical_var(returns, 0.99).var)),
        ("Altman Z\"", z_label(company)),
        ("Distance to default", f"{number(credit.distance_to_default, 1)} σ" if credit else "–"),
    ])
    if reason:
        st.caption(reason)
    left, right = st.columns(2)
    left.markdown("**Fall from the previous peak (%)**")
    both = prices.dropna().iloc[-757:]
    fall = (both / both.cummax() - 1) * 100
    chart(left, charts.price_lines(fall, {company.ticker: company.name,
                                          index: symbol_name(index)}, "Per cent"))
    right.markdown("**What happens if the market falls?**")
    if beta:
        high, low = beta.raw + 1.96 * beta.error, beta.raw - 1.96 * beta.error
        right.dataframe(pd.DataFrame(
            [(percent(s, 0), percent(max(s * beta.raw, -1), 0),
              f"{percent(max(s * high, -1), 0)} to {percent(max(s * low, -1), 0)}")
             for s in SHOCKS],
            columns=[f"Fall in {symbol_name(index)}", "Expected fall in the stock", "95% interval"]),
            hide_index=True, row_height=28)
        right.caption("Calculated from beta. The interval covers the uncertainty in beta, and the company's "
                      "own news comes on top.")
    st.caption("VaR 95% is the loss that was only exceeded on 1 of 20 days. More on credit is "
               "in DES, and portfolios with Monte Carlo in PORT.")
