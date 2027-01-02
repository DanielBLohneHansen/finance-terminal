"""Price chart, with comparison to other stocks and indices."""

import pandas as pd
import streamlit as st

from screener import charts, demo
from screener.formatting import number, percent
from terminal import market

from . import search
from .common import (
    DEMO_INDEX, active, chart, home_index, is_live, load_closes, symbol_name,
)


def draw(container, symbols: list[str], period: str, currency: str) -> pd.DataFrame:
    """Draw the price. With several series, all start at 100."""
    prices = market.window(load_closes(symbols), market.PERIODS[period])
    shown = market.rebase(prices) if len(symbols) > 1 else prices.dropna()
    chart(container, charts.price_lines(shown, {s: symbol_name(s) for s in symbols},
                                        "Start = 100" if len(symbols) > 1 else currency), "stretch")
    return shown


def render() -> None:
    company = active()
    left, right, third = st.columns([3, 3, 2], vertical_alignment="bottom")
    if is_live():
        options = list(market.INDICES)
        chosen = left.multiselect("Compare with indices", options,
                                  [home_index(company.ticker)], format_func=symbol_name,
                                  key="graph_indices", max_selections=4)
        chosen += search.pick_many(right, "Compare with stocks", "graph_stocks", [], limit=6)
    else:
        chosen = left.multiselect("Compare with", [DEMO_INDEX, *demo.COMPANIES], [DEMO_INDEX],
                                  format_func=symbol_name, key="graph_demo", max_selections=7)
    symbols = list(dict.fromkeys([company.ticker, *chosen]))[:8]
    period = third.segmented_control("Period", list(market.PERIODS), default="1Y",
                                  key="graph_period") or "1Y"
    drawing, numbers = st.tabs(["Chart", "Numbers"])
    shown = draw(drawing, symbols, period, company.currency)

    with numbers:
        returns = shown.pct_change().dropna()
        st.dataframe(pd.DataFrame([{
            "Name": company.name if s == company.ticker else symbol_name(s),
            "Return": percent(shown[s].iloc[-1] / shown[s].iloc[0] - 1, 1, sign=True),
            "Volatility, annual": percent(returns[s].std() * 252**0.5),
            "Largest fall": percent((shown[s] / shown[s].cummax() - 1).min()),
            "Correlation": number(returns[s].corr(returns[company.ticker]), 2),
        } for s in symbols]), hide_index=True, row_height=28)
        st.caption("Prices are adjusted for dividends and splits, in each series' own currency. "
                   "The correlation is with the company.")
