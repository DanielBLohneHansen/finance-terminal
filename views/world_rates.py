"""Government yields: the risk-free rate in several countries, and the curves behind it."""

import pandas as pd
import streamlit as st

from screener import charts
from screener.formatting import DASH, number, percent
from screener.yahoo import DataError
from terminal.rates import CURVES, MONTHLY, Curve

from .common import cached_ten_year, chart, is_live, load_curve


def basis_points(change: float | None) -> str:
    return DASH if change is None else number(change * 10_000, 0, sign=True)


def load_all() -> tuple[dict[str, Curve], list[str]]:
    """All the curves that could be loaded, and the error messages for the rest."""
    curves, problems = {}, []
    for country in CURVES:
        try:
            curves[country] = load_curve(country)
        except DataError as error:
            problems.append(str(error))
    return curves, problems


def table(curves: dict[str, Curve]) -> pd.DataFrame:
    def at(curve: Curve, years: float) -> str:
        return percent(curve.at(years), 2)

    return pd.DataFrame([{
        "Country": CURVES[c], "3M": at(k, 0.25), "3Y": at(k, 3), "10 years": at(k, 10),
        "1 week (bp)": basis_points(k.change(10, 7)), "1 year (bp)": basis_points(k.change(10, 360)),
        "Date": f"{k.day:%d %b %Y}"} for c, k in curves.items()])


def render() -> None:
    curves, problems = load_all()
    for problem in problems:
        st.warning(problem)
    daily, monthly = st.tabs(["Yield curves", "Other countries"])
    with daily:
        if curves:
            st.dataframe(table(curves), hide_index=True, row_height=28)
            st.caption("The changes are for the ten-year yield, in basis points. 100 basis points is one "
                       "percentage point. Sources: " + ", ".join(k.source for k in curves.values()) + ".")
            left, right = st.columns(2)
            left.markdown("**Yield curves**")
            chart(left, charts.yield_curves({CURVES[c]: k.latest for c, k in curves.items()}))
            right.markdown("**Ten-year yield, last year (%)**")
            history = pd.DataFrame({c: k.history[10.0] * 100 for c, k in curves.items()
                                    if 10.0 in k.history}).sort_index().ffill()
            chart(right, charts.price_lines(history, CURVES, "Per cent"))
            for c, k in curves.items():
                slope = k.at(10) - k.at(3)
                if slope < 0:
                    st.write(f"**{CURVES[c]} has an inverted yield curve:** the ten-year yield is "
                             f"{number(-slope * 10_000)} basis points lower than the three-year yield. "
                             "The market then expects lower rates ahead.")
    with monthly:
        if not is_live():
            st.info("Choose Real companies to see these.")
            return
        rows = []
        for country, name in MONTHLY.items():
            try:
                series = cached_ten_year(country)
                rows.append((name, percent(series.iloc[-1], 2),
                             basis_points(series.iloc[-1] - series.iloc[-13])
                             if len(series) > 12 else DASH, f"{series.index[-1]:%b %Y}"))
            except DataError:
                rows.append((name, DASH, DASH, DASH))
        st.dataframe(pd.DataFrame(rows, columns=["Country", "10 years", "1 year (bp)", "Month"]),
                     hide_index=True, row_height=28)
        st.caption("Monthly averages from the OECD through FRED. They lag by one to two months.")
