"""Price chart, with comparison to other stocks and indices."""

import pandas as pd
import streamlit as st

from screener import charts, demo
from screener.formatting import number, percent
from terminal import market

from .common import (
    DEMO_INDEX, active, chart, home_index, is_live, load_closes, symbol_name,
    typed_tickers,
)


def draw(container, symbols: list[str], period: str, height: int, currency: str) -> pd.DataFrame:
    """Draw the price. With several series, all start at 100."""
    prices = market.window(load_closes(symbols), market.PERIODS[period])
    shown = market.rebase(prices) if len(symbols) > 1 else prices.dropna()
    chart(container, charts.price_lines(shown, {s: symbol_name(s) for s in symbols},
                                        "Start = 100" if len(symbols) > 1 else currency, height))
    return shown


def render() -> None:
    company = active()
    left, right = st.columns([3, 2])
    if is_live():
        options = list(market.INDICES)
        chosen = left.multiselect("Compare with indices", options,
                                  [home_index(company.ticker)], format_func=symbol_name,
                                  key="graph_indices", max_selections=4)
        extra = right.text_input("Compare with stocks (tickers, separated by commas)", "",
                                 key="graph_stocks", placeholder="AKRBP.OL, SHEL.L",
                                 max_chars=300)
        chosen += typed_tickers(extra)
    else:
        chosen = left.multiselect("Compare with", [DEMO_INDEX, *demo.COMPANIES], [DEMO_INDEX],
                                  format_func=symbol_name, key="graph_demo", max_selections=7)
    symbols = list(dict.fromkeys([company.ticker, *chosen]))[:8]
    period = st.segmented_control("Period", list(market.PERIODS), default="1Y",
                                  key="graph_period") or "1Y"
    shown = draw(st, symbols, period, 460, company.currency)

    returns = shown.pct_change().dropna()
    st.dataframe(pd.DataFrame([{
        "Name": company.name if s == company.ticker else symbol_name(s),
        "Return": percent(shown[s].iloc[-1] / shown[s].iloc[0] - 1, 1, sign=True),
        "Volatility, annual": percent(returns[s].std() * 252**0.5),
        "Largest fall": percent((shown[s] / shown[s].cummax() - 1).min()),
        "Correlation": number(returns[s].corr(returns[company.ticker]), 2),
    } for s in symbols]), hide_index=True)
    st.caption("Prices are adjusted for dividends and splits, in each series' own currency. "
               "The correlation is with the company.")
