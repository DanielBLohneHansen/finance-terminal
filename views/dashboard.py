"""The front page: four panels for news, yields, price and multiples."""

from collections.abc import Callable

import streamlit as st

from screener import charts
from screener.formatting import number, percent
from screener.yahoo import DataError
from terminal import market, sentiment
from terminal.rates import CURVES

from . import graph, multiples, world_rates
from .common import (
    active, chart, go_to, home_index, load_news, markdown_safe, read_sentiment, today,
)

ARROWS = {"Positive": ":green[▲]", "Negative": ":red[▼]", "Neutral": "●"}


def _panel(container, title: str, codes: dict[str, str]):
    """The frame of one panel, with links to its pages."""
    panel = container.container(border=True, key=f"panel_{title}")
    with panel:
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f"**:orange[{title}]**")
            for code, name in codes.items():
                st.button(f"{code} ›", key=f"btn_{title}_{code}", help=name, type="tertiary",
                          on_click=go_to, args=(code,))
    return panel


def _fill(panel, content: Callable) -> None:
    """A source that is down only stops its own panel."""
    with panel:
        try:
            content()
        except (ValueError, DataError) as error:
            st.info(str(error))


def _news() -> None:
    readings = read_sentiment(load_news(active()))
    score = sentiment.overall(readings, today())
    if score is None:
        st.info("No news found.")
        return
    label = sentiment.describe(score)
    st.markdown(f"Sentiment: {ARROWS[label]} **{label}** ({number(score, 2, sign=True)})")
    for r in readings[:8]:
        title = markdown_safe(r.item.title)
        if r.item.url:
            title = f"[{title}]({r.item.url})"
        st.markdown(f"{ARROWS[r.label]} {r.item.published:%d %b} {title}")


def _rates() -> None:
    curves, problems = world_rates.load_all()
    if curves:
        left, right = st.columns([3, 2])
        chart(left, charts.yield_curves({CURVES[c]: k.latest for c, k in curves.items()}, 200))
        right.dataframe(world_rates.table(curves)[["Country", "3M", "10 years", "1 week (bp)"]],
                        hide_index=True, row_height=28)
    for problem in problems:
        st.caption(problem)


def _price() -> None:
    company = active()
    with st.container(horizontal=True):
        period = st.segmented_control("Period", list(market.PERIODS), default="1Y",
                                      key="home_period", label_visibility="collapsed") or "1Y"
        compare = st.toggle("Against index", key="home_compare")
    symbols = [company.ticker] + ([home_index(company.ticker)] if compare else [])
    graph.draw(st, symbols, period, company.currency)


def _multiples() -> None:
    company = active()
    score = multiples.company_score(company)
    if score.total is not None:
        st.markdown(f"Total score: **{number(score.total)} of 100**")
    peers, _ = multiples.load_peers(multiples.default_peers(company))
    table = multiples.table(company, peers)
    st.dataframe(table[["Company", "P/E", "P/E next year", "EV/EBITDA", "P/B"]], hide_index=True, row_height=28)
    st.caption(f"ROIC {percent(company.roic)} · EBIT margin {percent(company.ebit_margin)} · "
               f"Net debt/EBITDA {number(company.net_debt_ebitda, 1)}")


def render() -> None:
    home = st.container(key="home")  # a grid, see views/layout.py
    news = _panel(home, "News", {"CN": "News and reports"})
    rates = _panel(home, "Risk-free rate", {"WB": "Government yields", "YAS": "Bond"})
    price = _panel(home, "Price", {"GP": "Chart", "RISK": "Risk"})
    peers = _panel(home, "Multiples", {"RV": "Multiples", "DCF": "WACC and DCF",
                                       "DES": "Company and credit"})
    # The quickest sources first, so there is something to look at while the rest loads.
    for panel, content in ((price, _price), (rates, _rates), (peers, _multiples), (news, _news)):
        _fill(panel, content)
