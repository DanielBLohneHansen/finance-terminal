"""Screener: ranks acquisition targets by total score."""

import pandas as pd
import streamlit as st

from screener import charts, demo
from screener.formatting import DASH, number, percent
from screener.merger import EARNINGS_BASES, DealTerms, analyse_deal, on_basis
from screener.models import DEFAULT_TAX
from screener.score import WEIGHTS, measures, total_score
from screener.signals import news_balance, pending_deal, scan_news

from .common import (
    chart, load, load_many, load_news_many, pick_company, pick_tickers, to_currency, today,
    z_label,
)

MIN_COVERAGE = 70  # per cent of the weights
PERCENT_MEASURES = {"EPS change", "ROIC", "EBIT margin", "Revenue growth",
                    "Expected earnings growth"}


def _weights() -> dict[str, float]:
    with st.popover("Weights", width="stretch"):
        columns = [*st.columns(3), *st.columns(3)]
        return {name: column.number_input(name, 0, 100, default, 5, key=f"weight_{name}")
                for column, (name, default) in zip(columns, WEIGHTS.items())}


def render() -> None:
    left, right = st.columns([1, 2])
    with left:
        acquirer_ticker = pick_company("Acquirer", "screen_acquirer", "EQNR.OL", "NFI.DEMO")
    with right:
        candidates = pick_tickers("Candidates", "candidates", ["AKRBP.OL", "VAR.OL", "SUBC.OL", "TGS.OL"],
                                  [t for t in demo.COMPANIES if t != "NFI.DEMO"])
    a, b, c, d = st.columns([3, 3, 2, 2], vertical_alignment="bottom")
    premium = a.slider("Premium (%)", 0, 100, 30, 5, key="screen_premium")
    stock = b.slider("Paid in stock (%), the rest is debt", 0, 100, 50, 10, key="screen_stock")
    basis = c.selectbox("Earnings basis", list(EARNINGS_BASES), index=2, key="screen_basis",
                        format_func=lambda x: EARNINGS_BASES[x][0])
    with d:
        weights = _weights()
    if not sum(weights.values()):
        st.error("At least one weight must be above zero.")
        return
    acquirer = on_basis(load(acquirer_ticker), basis)

    found = load_many([t for t in candidates if t != acquirer_ticker])
    targets = {t: c for t, c in found.items() if not isinstance(c, str)}
    notes = [f"{t}: {c}" for t, c in found.items() if isinstance(c, str)]
    news = load_news_many(list(targets.values()))

    rows, scores = [], {}
    for ticker, company in targets.items():
        target = to_currency(company, acquirer.currency)
        tax = target.tax_rate if target.tax_rate is not None else DEFAULT_TAX
        terms = DealTerms(premium=premium / 100, stock_share=stock / 100,
                          debt_share=1 - stock / 100, target_tax_rate=tax)
        accretion = deal = None
        try:
            deal = analyse_deal(acquirer, on_basis(target, basis), terms)
            accretion = deal.accretion
        except ValueError as error:
            notes.append(f"{ticker}: {error}")
        items = news[ticker]
        found_signals = scan_news(items or [])
        if items is None:
            notes.append(f"{ticker}: news could not be loaded and is left out of the score.")
        balance = news_balance(found_signals, today()) if items else None
        score = total_score(measures(target, accretion, balance), weights)
        scores[target.name] = score
        pending = pending_deal(found_signals, today())
        rows.append({
            "Company": target.name,
            "Total score": score.total,
            "EPS effect (%)": None if accretion is None else accretion * 100,
            "Purchase price": deal.offer_value if deal else None,
            "P/E, chosen basis": on_basis_pe(target, basis),
            "EV/EBITDA": target.ev_ebitda,
            'Altman Z"': z_label(target),
            "Data coverage": score.coverage * 100,
            "Alert": "⚠ Possible deal" if pending else "",
        })
    if rows:
        table = pd.DataFrame(rows)
        # A score on thin data should not rank ahead of the complete ones.
        table["thin"] = table["Data coverage"] < MIN_COVERAGE
        table = table.sort_values(["thin", "Total score"], ascending=[True, False]).drop(columns="thin")
        numeric = table.columns.drop(["Company", 'Altman Z"', "Alert"])
        table[numeric] = table[numeric].astype(float)
        one, whole = (lambda v: number(v, 1)), (lambda v: number(v))
        ranking, behind = st.tabs(["Ranking", "Behind the score"])
        ranking.dataframe(table.style.format({
            "Total score": whole, "Purchase price": whole, "P/E, chosen basis": one, "EV/EBITDA": one,
            "EPS effect (%)": lambda v: number(v, 1, sign=True),
            "Data coverage": lambda v: percent(v / 100, 0),
        }), hide_index=True, row_height=28, placeholder=DASH)
        ranking.caption(f"Total score from 0 to 100. Amounts in millions of {acquirer.currency}. Data coverage is the share of the weights that have "
                   f"numbers, and companies below {MIN_COVERAGE}% are at the bottom. An alert means that the company may be busy with another deal, "
                   "and does not affect the score.")
        with behind:
            _breakdown(scores, list(table["Company"]))
    for note in notes:
        st.warning(note)


def on_basis_pe(target, basis: str) -> float | None:
    try:
        return on_basis(target, basis).pe
    except ValueError:
        return None


def _breakdown(scores: dict, names: list[str]) -> None:
    # The key follows the list, so the choice is reset when the candidates change.
    name = st.selectbox("Company", names, key=f"breakdown_{'_'.join(sorted(names))}")
    score = scores[name]
    left, right = st.columns(2)
    chart(left, charts.score_bars(score.categories))

    def show(measure: str, value: float | None) -> str:
        if value is None:
            return DASH
        if value == float("inf"):
            return "Loss"
        return percent(value) if measure in PERCENT_MEASURES else number(value, 1)

    right.dataframe(pd.DataFrame(
        [(category, measure, show(measure, value), number(points))
         for category, measure, value, points in score.details],
        columns=["Category", "Target", "Value", "Points"]), hide_index=True, row_height=28)
