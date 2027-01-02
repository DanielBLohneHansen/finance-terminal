"""WACC and DCF: from the risk-free rate to value per share."""

import pandas as pd
import streamlit as st

from screener import charts
from screener.formatting import number, percent
from screener.models import Company
from screener.valuation import discounted_cash_flow, unlevered_cash_flow
from screener.yahoo import DataError
from terminal import capital

from .common import (
    active, attempt, chart, home_index, load_closes, metrics, percent_input, risk_free,
    symbol_name,
)


def estimate_beta(company: Company) -> capital.Beta:
    index = home_index(company.ticker)
    prices = load_closes([company.ticker, index])
    return capital.beta(prices[company.ticker], prices[index])


def wacc_inputs(company: Company) -> capital.CapitalCost | None:
    """The building blocks of the required return. All can be overridden."""
    try:
        base, source = risk_free(company.currency)
    except DataError as error:
        base, source = 0.04, f"Set to 4%. {error}"
    try:
        measured, reason = estimate_beta(company), None
    except (ValueError, DataError) as error:
        measured, reason = None, str(error)
    rating, no_rating = attempt(lambda: capital.synthetic_rating(company))
    t = company.ticker
    a, b, c, d, e = st.columns(5)
    rate = percent_input(a, "Risk-free rate (%)", round(base * 100, 2), f"rf_{t}", low=-2.0,
                         high=30.0, step=0.1, help=source)
    beta = b.number_input("Beta", -1.0, 4.0, round(measured.adjusted, 2) if measured else 1.0,
                          0.05, key=f"beta_{t}")
    premium = percent_input(c, "Equity risk premium (%)", capital.MARKET_PREMIUM * 100, "premium_market",
                            high=15.0, step=0.25, help="5% is the median in PwC's survey of the "
                            "Norwegian market from 2025.")
    spread = percent_input(d, "Credit spread (%)", round((rating[1] if rating else capital.UNKNOWN_SPREAD) * 100, 2),
                           f"spread_{t}", high=30.0, step=0.1)
    tax = percent_input(e, "Tax rate (%)", float(round(capital.tax_suggestion(company) * 100)),
                        f"tax_{t}", high=90.0)
    notes = [f"Risk-free rate: {source}."]
    if measured:
        notes.append(
            f"Beta is measured against {symbol_name(home_index(t))} over {measured.weeks} weeks: "
            f"{number(measured.raw, 2)} (± {number(1.96 * measured.error, 2)}), adjusted towards 1. "
            f"The index explains {percent(measured.r_squared, 0)} of the movements.")
    else:
        notes.append(f"Beta is set to 1. {reason}.")
    notes.append(f"The credit spread matches a rating of {rating[0]} from the interest coverage "
                 "(Damodaran, January 2026)." if rating
                 else f"The credit spread is set as for BBB. {no_rating}.")
    st.caption(" ".join(notes))
    if not company.market_cap or company.debt is None:
        st.info("Lacks market cap or debt to weight the required return.")
        return None
    return capital.capital_cost(rate, beta, premium, rate + spread, tax, company.market_cap,
                                company.debt)


def render() -> None:
    company = active()
    model, required = st.tabs(["DCF", "Required return (WACC)"])
    with required:
        cost = wacc_inputs(company)
    if cost:
        with required:
            metrics([("WACC", percent(cost.wacc)), ("Cost of equity", percent(cost.equity)),
                     ("Cost of debt after tax", percent(cost.debt_after_tax)),
                     ("Share of equity", percent(cost.equity_weight, 0))])
    with model:
        _dcf(company, cost)


def _dcf(company: Company, cost: capital.CapitalCost | None) -> None:
    if company.is_financial:
        st.info("A DCF on free cash flow does not suit banks and other financial companies. Use "
                "P/E and P/B in RV, and the cost of equity instead of WACC.")
        return
    tax = capital.tax_suggestion(company)
    suggested = unlevered_cash_flow(company, tax)
    t = company.ticker
    a, b, c, d = st.columns(4)
    cash_flow = a.number_input(
        f"Free cash flow, millions ({company.currency})", value=float(round(suggested or 0.0)),
        step=100.0, format="%g", key=f"fcf_{t}",
        help="The suggestion is the median of recent years, before interest.")
    growth = percent_input(b, "Growth first year (%)", 3.0, f"growth_{t}", low=-30.0, high=50.0)
    terminal = percent_input(c, "Perpetual growth (%)", 2.0, f"terminal_{t}", low=-2.0, high=4.0,
                             step=0.5)
    use = d.radio("Required return in the DCF", ["WACC above", "Own number"], key=f"wacc_mode_{t}",
                  disabled=cost is None, index=0 if cost else 1)
    wacc = cost.wacc if cost and use == "WACC above" else percent_input(
        d, "Own required return (%)", 9.0, f"own_wacc_{t}", low=3.0, high=30.0, step=0.5)
    if cash_flow <= 0:
        st.info("The DCF is not shown when free cash flow is zero or negative.")
        return
    result, reason = attempt(lambda: capital.forecast(company, cash_flow, growth, wacc, terminal))
    if result is None:
        st.info(reason)
        return
    implied, _ = attempt(lambda: capital.implied_growth(company, cash_flow, wacc, terminal))
    upside = None if not company.price else result.per_share / company.price - 1
    metrics([(f"Value per share ({company.currency})", number(result.per_share, 1)),
             ("Price", number(company.price, 1)), ("Value against price", percent(upside, 0, sign=True)),
             ("Growth the price implies", percent(implied, 1, sign=True))])
    if upside is not None and abs(upside) > 0.5:
        st.info("A large gap to the price usually means that the assumptions differ from the market's, "
                "for example that cash flow is unusually high or low right now. Compare with "
                "the growth the price implies.")
    if result.per_share <= 0:
        st.warning("The debt is larger than the value of the cash flow in this calculation.")
    left, right = st.columns(2)
    left.markdown(f"**Cash flow, millions ({company.currency})**")
    rows = [(f"Year {int(r.year)}", percent(r.growth), number(r.flow), number(r.present))
            for r in result.table.itertuples()]
    rows += [("Terminal value", percent(terminal), "", number(result.terminal)),
             ("Net debt", "", "", number(-result.net_debt))]
    left.dataframe(pd.DataFrame(rows, columns=["", "Growth", "Cash flow", "Present value"]),
                   hide_index=True, row_height=28)
    left.caption(f"{percent(result.terminal_share, 0)} of the value lies after year 5, so perpetual growth "
                 "and the required return matter a lot.")
    right.markdown(f"**Value per share ({company.currency})**")
    rates = [r for r in (wacc - 0.01, wacc - 0.005, wacc, wacc + 0.005, wacc + 0.01)]
    growths = [g for g in (terminal - 0.01, terminal - 0.005, terminal, terminal + 0.005,
                           terminal + 0.01) if g < min(rates) - 0.005]
    if growths:
        grid = [[discounted_cash_flow(company, cash_flow, growth, r, g) for g in growths]
                for r in rates]
        chart(right, charts.value_heatmap(
            grid, [percent(g) for g in growths], [percent(r) for r in rates], "Perpetual growth",
            "Required return", company.price or result.per_share, lambda v: number(v, 0),
            "Required return %{y}, perpetual growth %{x}: %{text}"))
        right.caption("Blue is above today's price, red is below.")
