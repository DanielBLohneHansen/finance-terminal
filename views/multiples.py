"""Multiples: how is the company priced against similar companies?"""

from statistics import median

import pandas as pd
import streamlit as st

from screener import charts, demo
from screener.formatting import DASH, multiple, number, percent
from screener.models import Company, ratio
from screener.score import measures, total_score
from screener.signals import news_balance, scan_news
from screener.valuation import market_ranges, multiple_ranges
from screener.yahoo import DataError
from terminal import market

from .common import active, chart, is_live, load_many, load_news, pick_tickers, today

MEASURES = {
    "P/E": lambda c: c.pe,
    "P/E next year": lambda c: ratio(c.market_cap, c.net_income_next_year, positive_only=True),
    "EV/EBITDA": lambda c: None if c.is_financial else c.ev_ebitda,
    "EV/Sales": lambda c: None if c.is_financial else c.ev_sales,
    "P/B": lambda c: ratio(c.market_cap, c.equity, positive_only=True),
}


def default_peers(company: Company) -> list[str]:
    if is_live():
        return market.suggested_peers(company.ticker, company.sector)
    return [t for t in demo.COMPANIES if t != company.ticker][:4]


def load_peers(tickers: list[str]) -> tuple[list[Company], list[str]]:
    found = load_many(tickers)
    return ([c for c in found.values() if not isinstance(c, str)],
            [f"{t}: {c}" for t, c in found.items() if isinstance(c, str)])


def table(company: Company, peers: list[Company]) -> pd.DataFrame:
    rows = [{"Company": c.name, **{n: multiple(f(c)) for n, f in MEASURES.items()}}
            for c in (company, *peers)]
    middle = {}
    for name, f in MEASURES.items():
        values = [v for c in peers if (v := f(c)) is not None]
        middle[name] = multiple(median(values)) if len(values) > 1 else DASH
    return pd.DataFrame([*rows, {"Company": "Median, others", **middle}])


def company_score(company: Company):
    """Total score without the EPS effect, which only makes sense in an acquisition."""
    try:
        items = load_news(company)
    except DataError:
        items = []
    balance = news_balance(scan_news(items), today()) if items else None
    return total_score(measures(company, None, balance))


def render() -> None:
    company = active()
    default = default_peers(company)
    tickers = pick_tickers("Peers", f"peers_{company.ticker}",
                           default, default)
    peers, problems = load_peers([t for t in tickers if t != company.ticker])
    for problem in problems:
        st.warning(problem)
    comparison, value, total = st.tabs(["Comparison", "Value per share", "Total score"])
    comparison.dataframe(table(company, peers), hide_index=True, row_height=28)
    comparison.caption("P/E and EV use the last twelve months. Empty fields mean a loss, missing numbers "
               "or a multiple that does not suit the industry.")

    ranges = market_ranges(company) + multiple_ranges(company, peers)
    if ranges and company.price:
        chart(value, charts.football_field(ranges, company.price, None))
        value.caption(f"Value per share in {company.currency} if the stock were priced like the others. The line is the median.")
    else:
        value.info("Too little data.")
    score = company_score(company)
    if score.total is None:
        total.info("Too little data.")
    else:
        total.metric("Of 100 possible", number(score.total))
        chart(total, charts.score_bars(score.categories))
        total.caption(f"Built on {percent(score.coverage, 0)} of the weights. The scales are professional "
                      "judgement and are found in `screener/score.py`.")
