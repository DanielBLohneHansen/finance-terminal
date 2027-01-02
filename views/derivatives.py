"""Credit derivatives: correlation in tranches and collateral calls on CDS."""

import numpy as np
import streamlit as st

from screener import charts
from screener.formatting import number, percent
from screener.structured import breaking_point, collateral_call, tranche_risk

from .common import chart, metrics


@st.cache_data(show_spinner=False)
def correlation_curve(pd_: float, attachment: float, names: int, lgd: float):
    correlations = [round(0.05 * i, 2) for i in range(20)]
    results = [tranche_risk(pd_, c, attachment, 1.0, names, lgd) for c in correlations]
    return (correlations, [r.loss_probability for r in results],
            [r.expected_loss for r in results])


def render() -> None:
    st.write("How safe is the top of a loan portfolio, and what happens to the one who "
             "insures it? The example builds on AIG before the financial crisis.")

    correlated, collateral = st.tabs(["Correlation: when losses come together",
                                      "Collateral calls: when the seller runs out of money"])
    with correlated:
        a, b, c, d, e = st.columns(5)
        pd_ = a.number_input("Default rate (%)", 0.1, 99.0, 10.0, 1.0,
                             format="%g", help="Probability per loan over the whole maturity.", key="pd") / 100
        lgd = b.number_input("Loss given default (%)", 1.0, 100.0, 100.0, 5.0, format="%g",
                             help="Thin BBB tranches can lose everything. Ordinary loans often lose 40–60%.", key="lgd") / 100
        names = c.number_input("Number of loans", 10, 500, 100, 10, key="names")
        attachment = d.number_input("Absorbs losses up to (%)", 0.0, 95.0, 30.0, 5.0,
                                    format="%g", key="attachment") / 100
        years = e.number_input("Maturity (years)", 1, 30, 5, key="tranche_years")
        correlation = st.slider("Correlation between the loans", 0.0, 0.95, 0.30, 0.05, key="correlation")

        result = tranche_risk(pd_, correlation, attachment, 1.0, names, lgd)
        independent = tranche_risk(pd_, 0.0, attachment, 1.0, names, lgd)
        metrics([
            ("Chance of loss", percent(result.loss_probability)),
            ("Same, without correlation", percent(independent.loss_probability)),
            ("Expected loss", percent(result.expected_loss, 2)),
            ("Premium that covers the loss, per year", percent(result.fair_premium(years), 2)),
        ])
        left, right = st.columns(2)
        left.markdown("**Possible losses in the portfolio**")
        chart(left, charts.pool_loss_chart(result.pool_loss, result.probability, attachment))
        right.markdown("**Risk in the tranche by correlation**")
        chart(right, charts.correlation_chart(
            *correlation_curve(pd_, attachment, names, lgd), correlation))
        st.caption("The expected loss of the portfolio is the same whatever the correlation. "
                   "What changes is how often the loss reaches the top.")

    with collateral:
        a, b, c, d, e = st.columns(5)
        notional = a.number_input("Insured amount (bn)", 0.0, value=79.0, step=5.0, format="%g", key="notional")
        fall = b.number_input("Price fall (%)", 0.0, 100.0, 45.0, 5.0, format="%g", key="fall") / 100
        cash = c.number_input("Cash (bn)", 0.0, value=1.6, step=1.0, format="%g", key="cds_cash")
        liquid = d.number_input("Investments (bn)", 0.0, value=25.2, step=1.0,
                                format="%g", key="cds_liquid")
        equity = e.number_input("Equity (bn)", 0.0, value=101.7, step=5.0, format="%g", key="cds_equity")
        liquidity = cash + liquid
        call = collateral_call(notional, fall)
        limit = breaking_point(notional, liquidity)
        if call > liquidity:
            share = f" That is {percent(call / equity, 0)} of the equity." if equity else ""
            st.error(f"**The collateral call of {number(call, 1)}bn is larger than the liquidity of "
                     f"{number(liquidity, 1)}bn.**{share}")
        else:
            st.success(f"The liquidity of {number(liquidity, 1)}bn covers the collateral call of "
                       f"{number(call, 1)}bn.")
        left, right = st.columns([3, 2])
        falls = np.linspace(0, 1, 101)
        chart(left, charts.collateral_chart(
            falls, np.array([collateral_call(notional, f) for f in falls]),
            {"Cash": cash, "Cash and investments": liquidity, "Equity": equity}, fall))
        with right:
            st.metric("Liquidity is used up at a price fall of",
                      "Never" if limit is None else percent(limit, 0))
            st.write("Many CDS contracts demand collateral when the price falls, even before any loan has "
                     "defaulted. So a company can run out of money while its equity "
                     "is still positive.")
            st.caption("The starting values are AIG at the end of 2006 and CDS on 79 billion dollars. "
                       "45% matches a price of 55, where the TABX index was in the summer of 2007.")
