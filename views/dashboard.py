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

HEIGHT = 440
ARROWS = {"Positive": ":green[▲]", "Negative": ":red[▼]", "Neutral": "●"}


def _panel(container, title: str, codes: dict[str, str], content: Callable) -> None:
    """One panel. A source that is down only stops its own panel."""
    with container.container(border=True, height=HEIGHT, key=f"panel_{title}"):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f"**:orange[{title}]**")
            for code, name in codes.items():
                st.button(f"{code} ›", key=f"btn_{title}_{code}", help=name, type="tertiary",
                          on_click=go_to, args=(code,))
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
        chart(st, charts.yield_curves({CURVES[c]: k.latest for c, k in curves.items()}, 220))
        st.dataframe(world_rates.table(curves)[["Country", "3M", "10 years", "1 week (bp)"]],
                     hide_index=True)
    for problem in problems:
        st.caption(problem)


def _price() -> None:
    company = active()
    with st.container(horizontal=True):
        period = st.segmented_control("Period", list(market.PERIODS), default="1Y",
                                      key="home_period", label_visibility="collapsed") or "1Y"
        compare = st.toggle("Against index", key="home_compare")
    symbols = [company.ticker] + ([home_index(company.ticker)] if compare else [])
    graph.draw(st, symbols, period, 310, company.currency)


def _multiples() -> None:
    company = active()
    score = multiples.company_score(company)
    if score.total is not None:
        st.markdown(f"Total score: **{number(score.total)} of 100**")
    peers, _ = multiples.load_peers(multiples.default_peers(company))
    table = multiples.table(company, peers)
    st.dataframe(table[["Company", "P/E", "P/E next year", "EV/EBITDA", "P/B"]], hide_index=True)
    st.caption(f"ROIC {percent(company.roic)} · EBIT margin {percent(company.ebit_margin)} · "
               f"Net debt/EBITDA {number(company.net_debt_ebitda, 1)}")


def render() -> None:
    top, bottom = st.columns(2), st.columns(2)
    _panel(top[0], "News", {"CN": "News and reports"}, _news)
    _panel(top[1], "Risk-free rate", {"WB": "Government yields", "YAS": "Bond"}, _rates)
    _panel(bottom[0], "Price", {"GP": "Chart", "RISK": "Risk"}, _price)
    _panel(bottom[1], "Multiples", {"RV": "Multiples", "DCF": "WACC and DCF",
                                    "DES": "Company and credit"}, _multiples)
