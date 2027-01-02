"""Key figures and credit risk for one company."""

import pandas as pd
import streamlit as st

from screener import charts
from screener.credit import altman_z, merton, piotroski
from screener.formatting import DASH, multiple, number, percent

from .common import ZONE_ICONS, active, attempt, chart, metrics

MODEL_NAMES = {"Z": "Z (manufacturing, 1968)", 'Z"': 'Z" (also services, 1995)'}


def render() -> None:
    c = active()
    st.caption(" · ".join(filter(None, [c.sector, f"Amounts in millions of {c.currency}", c.period])))
    forward = None
    if c.market_cap and c.net_income_next_year and c.net_income_next_year > 0:
        forward = c.market_cap / c.net_income_next_year
    metrics([
        ("Price", number(c.price, 2)), ("Market cap", number(c.market_cap)),
        ("P/E last 12 months", multiple(c.pe)), ("P/E next year", multiple(forward)),
        ("Revenue", number(c.revenue)), ("Net income", number(c.net_income)),
        ("EV/EBITDA", multiple(c.ev_ebitda)), ("ROIC", percent(c.roic)),
        ("Net debt/EBITDA", multiple(c.net_debt_ebitda)),
        ("Interest coverage (EBIT)", multiple(c.interest_coverage)),
        ("EBIT margin", percent(c.ebit_margin)), ("Revenue growth", percent(c.revenue_growth)),
    ], per_row=6)

    altman, default_risk, quality = st.tabs(["Altman Z-score", "Merton model", "Piotroski F-score"])
    with altman:
        model = st.radio("Model", MODEL_NAMES, format_func=MODEL_NAMES.get, horizontal=True,
                         key="z_model")
        z, reason = attempt(lambda: altman_z(c, model))
        if z is None:
            st.info(reason)
        else:
            left, right = st.columns([3, 2])
            chart(left, charts.z_scale(z.score, z.lower, z.upper))
            left.write(f"{ZONE_ICONS[z.zone]} **{z.zone}.** Below {number(z.lower, 2)} counts as high "
                       f"bankruptcy risk, above {number(z.upper, 2)} as low.")
            if c.note:
                left.caption(c.note)
            right.dataframe(pd.DataFrame(
                [(label, number(x, 2), number(points, 2)) for label, x, points in z.components],
                columns=["Ratio", "Value", "Contribution to score"]), hide_index=True, row_height=28)

    with default_risk:
        result, reason = attempt(lambda: merton(c))
        if result is None:
            st.info(reason)
        else:
            a, b = st.columns(2)
            a.metric("Distance to default", f"{number(result.distance_to_default, 1)} σ")
            b.metric("Chance of default, 1 year",
                     percent(result.default_probability, 2)
                     if result.default_probability >= 0.0001 else "Below 0.01%")
            st.caption(f"Uses the share price: volatility {percent(c.volatility, 0)}, and assets "
                       f"worth {number(result.asset_value)} against a default point of "
                       f"{number(result.default_point)}. The model often gives too low a probability, "
                       "so the distance is best used to compare companies.")
    with quality:
        tests, reason = attempt(lambda: piotroski(c))
        if tests is None:
            st.info(reason)
        else:
            known = [passed for _, passed in tests if passed is not None]
            st.metric("Tests passed", f"{sum(known)} of {len(known)}")
            marks = {True: "✓ Yes", False: "✗ No", None: DASH}
            st.dataframe(pd.DataFrame([(n, marks[p]) for n, p in tests],
                                      columns=["Test", "Passed"]), hide_index=True, row_height=28)
