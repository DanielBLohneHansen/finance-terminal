"""Bonds: yield, duration, credit spread and the return when yields move."""

import pandas as pd
import streamlit as st

from screener import charts
from screener.credit import merton
from screener.formatting import number, percent
from screener.yahoo import DataError
from terminal import bonds, capital
from terminal.rates import CURVES

from .common import active, attempt, chart, load_curve, metrics, percent_input

SHIFTS = (-0.02, -0.01, 0.0, 0.01, 0.02)


def render() -> None:
    company = active()
    left, right = st.columns([1, 2])
    kind = left.radio("Type", ["Corporate bond", "Government bond"], key="bond_kind",
                      horizontal=True)
    country = right.selectbox("Government curve to compare with", list(CURVES), format_func=CURVES.get,
                              index=list(CURVES).index({"NOK": "NO", "USD": "US"}.get(
                                  company.currency, "EU")), key=f"bond_curve_{company.currency}")
    try:
        curve = load_curve(country)
    except DataError as error:
        st.error(str(error))
        return
    corporate = kind == "Corporate bond"
    rating, _ = attempt(lambda: capital.synthetic_rating(company))
    spread = (rating[1] if rating else capital.UNKNOWN_SPREAD) if corporate else 0.0
    a, b, c, d = st.columns(4)
    years = a.number_input("Years to maturity", 0.1, 50.0, 5.0, 0.5, key="bond_years")
    key = f"{company.ticker if corporate else 'stat'}_{country}"
    fair = curve.at(years) + spread
    coupon = percent_input(b, "Coupon (%)", round(fair * 100, 2), f"coupon_{key}", high=30.0,
                           step=0.25)
    frequency = c.selectbox("Coupons per year", [1, 2, 4], key="bond_frequency")
    price = d.number_input("Clean price (% of par)", 1.0, 300.0, 100.0, 0.25,
                           key=f"price_{key}")
    bond = bonds.Bond(coupon, years, frequency)
    ytm = bonds.yield_to_maturity(bond, price)
    f = bonds.figures(bond, ytm)
    gap = ytm - curve.at(years)
    metrics([
        ("Yield to maturity", percent(ytm, 2)), ("Spread over government", f"{number(gap * 10_000)} bp"),
        ("Modified duration", number(f.modified, 2)), ("Convexity", number(f.convexity, 1)),
        ("Accrued interest", number(bond.accrued, 2)), ("Price with accrued interest", number(f.dirty, 2)),
        ("DV01 per 1m", number(f.dv01 * 10_000, 0)),
        ("Government yield, same maturity", percent(curve.at(years), 2)),
    ])
    st.caption(f"If the yield rises one percentage point, the price falls by about {number(f.modified, 1)}%. "
               f"The government yield is from {curve.source}, {curve.day:%d %b %Y}.")

    left, right = st.columns(2)
    horizons = [h for h in (0.0, 0.5, 1.0, 2.0) if h < years]
    left.markdown("**Total return when the yield moves**")
    grid = [[bonds.holding_return(bond, ytm, s, h) for h in horizons] for s in SHIFTS]
    names = {0.0: "Today", 0.5: "6M", 1.0: "1Y", 2.0: "2 years"}
    chart(left, charts.value_heatmap(
        grid, [names[h] for h in horizons], [f"{number(s * 100, 0, sign=True)} pp" for s in SHIFTS],
        "Time you hold", "Change in yield", 0.0, lambda v: percent(v, 1, sign=True),
        "Yield %{y}, %{x}: %{text}"))
    left.caption("The yield moves at once, and the coupons are reinvested at the new yield.")
    if not corporate:
        return
    right.markdown(f"**Are you paid for the risk in {company.name}?**")
    recovery = percent_input(right, "Recovery rate (%)", 40.0, "recovery", high=95.0,
                             step=5.0)
    default = bonds.implied_default_probability(gap, recovery)
    credit, _ = attempt(lambda: merton(company))
    rows = [("Your spread", f"{number(gap * 10_000)} bp"),
            ("Spread for the estimated rating",
             f"{number(rating[1] * 10_000)} bp ({rating[0]})" if rating else "–"),
            ("Default risk the spread covers, per year", percent(default, 2)),
            ("Default risk from the share price (Merton)",
             percent(credit.default_probability, 2) if credit else "–")]
    right.dataframe(pd.DataFrame(rows, columns=["", "Value"]), hide_index=True, row_height=28)
    if rating:
        verdict = ("more than" if gap > rating[1] + 0.001 else "less than" if gap < rating[1] - 0.001
                   else "about as much as")
        right.write(f"**The bond pays {verdict} the rating implies.**")
    else:
        right.write("The coupon is suggested as for BBB, because the rating cannot be estimated.")
    right.caption("The rating is estimated from the interest coverage, not given by an agency. Type in coupon "
                  "and price yourself: open sources do not have corporate bond prices.")
