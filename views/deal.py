"""Acquisition: EPS effect, value creation and the credit profile afterwards."""

import pandas as pd
import streamlit as st

from screener import charts
from screener.formatting import multiple, number, percent
from screener.merger import (
    EARNINGS_BASES, DealResult, DealTerms, analyse_deal, holder_returns, max_premium, on_basis,
    phased_accretion, pro_forma_company, sensitivity, value_test,
)
from screener.models import DEFAULT_TAX, Company
from screener.yahoo import DataError

from . import holdings
from .common import (
    chart, deal_warning, load, load_news, metrics, percent_input, pick_company, to_currency,
    z_label,
)


def pick_basis(companies: list[Company], key: str) -> str:
    """Earnings basis. Only choices that all the companies have numbers for."""
    options = [b for b, (_, field) in EARNINGS_BASES.items()
               if all(getattr(c, field) is not None for c in companies)]
    if not options:
        return "ltm"
    return st.selectbox("Earnings basis", options, index=len(options) - 1,
                        format_func=lambda b: EARNINGS_BASES[b][0], key=key,
                        help="Acquisitions are usually judged on next year's estimate.")


def _terms(target: Company, extra) -> tuple[DealTerms | None, float]:
    a, b, c, d = st.columns(4)
    premium = percent_input(a, "Premium (%)", 30.0, "premium", high=300.0, step=5.0)
    stock = percent_input(b, "Paid in stock (%)", 50.0, "stock", step=5.0)
    debt = percent_input(c, "Financed with debt (%)", 30.0, "debt", step=5.0,
                         help="The rest is paid in cash.")
    synergies = d.number_input("Pre-tax synergies (m/year)", 0.0, value=0.0, step=50.0,
                               format="%g", key="synergies")
    with extra.popover("More assumptions", width="stretch"):
        e, f, g = st.columns(3)
        rate = percent_input(e, "Interest on new debt (%)", 7.0, "rate", high=30.0, step=0.5)
        cash_yield = percent_input(f, "Lost return on cash (%)", 4.0, "cash_yield",
                                   high=30.0, step=0.5)
        wacc = percent_input(g, "Required return, WACC (%)", 9.0, "deal_wacc", low=1.0,
                             high=30.0, step=0.5)
        tax = percent_input(e, "Buyer's tax rate (%)", DEFAULT_TAX * 100, "tax", high=90.0,
                            help="Used for the financing costs.")
        suggested = target.tax_rate if target.tax_rate is not None else DEFAULT_TAX
        target_tax = percent_input(
            f, "Target's tax rate (%)", float(round(suggested * 100)),
            f"target_tax_{target.ticker}", high=94.0,
            help="Used for synergies and amortization. The suggestion is last year's effective rate, "
                 "which is close to 78% for oil companies on the Norwegian shelf.")
        fees = percent_input(g, "Transaction costs (%)", 1.0, "fees", high=10.0, step=0.5)
        intangibles = percent_input(e, "Excess value that is amortized (%)", 20.0, "intangibles", step=5.0)
        years = f.number_input("Amortization period (years)", 1, 40, 10, key="years")
        refinance = g.checkbox("Refinance the target's debt", key="refinance",
                               help="Relevant when the loan agreements have a change of control clause.")
    if stock + debt > 1 + 1e-9:
        st.error("Stock and debt cannot exceed 100% together.")
        return None, wacc
    return DealTerms(premium, stock, debt, synergies, rate, cash_yield, tax, target_tax,
                     refinance, intangibles, years, fees), wacc


def _shareholders(acquirer: Company, target: Company, terms: DealTerms, deal: DealResult,
                  synergy_value: float) -> None:
    """The value the bid moves between the owners, and what it means for your own portfolio."""
    change = holder_returns(acquirer, target, terms, deal, synergy_value)
    held = holdings.weights()
    pairs = [(acquirer, change.acquirer), (target, change.target)]
    owned = [(held[c.ticker], r) for c, r in pairs if c.ticker in held]
    figures = [(f"Owners of {c.name}", percent(r, sign=True)) for c, r in pairs]
    if owned:
        effect = sum(w * r for w, r in owned)
        figures += [("Your portfolio", percent(effect, 2, sign=True)),
                    ("In NOK", number(effect * holdings.value(), sign=True))]
    metrics(figures)
    st.caption("Applies if the bid goes through. Assumes that both stocks are fairly priced before "
               "the bid. If it is paid in stock, the target's owners share both synergies and premium.")
    missing = [c for c, _ in pairs if c.ticker not in held]
    with st.container(horizontal=True):
        for company in missing:
            st.button(f"+ Add {company.name} to the portfolio", key=f"btn_add_{company.ticker}",
                      on_click=holdings.add, args=(company.ticker,))


def render() -> None:
    left, right, choice, extra = st.columns([3, 3, 2, 2], vertical_alignment="bottom")
    with left:
        acquirer_ticker = pick_company("Acquirer", "acquirer", "EQNR.OL", "NFI.DEMO")
    with right:
        target_ticker = pick_company("Target company", "target", "AKRBP.OL", "HVS.DEMO")
    if acquirer_ticker == target_ticker:
        st.info("Choose two different companies.")
        return
    acquirer = load(acquirer_ticker)
    target = to_currency(load(target_ticker), acquirer.currency)
    terms, wacc = _terms(target, extra)
    if terms is None:
        return
    with choice:
        basis = pick_basis([acquirer, target], "deal_basis")
    acquirer, target = on_basis(acquirer, basis), on_basis(target, basis)
    deal = analyse_deal(acquirer, target, terms)
    unit = f"m {acquirer.currency}"

    try:
        deal_warning(target, load_news(target))
    except DataError as error:
        st.caption(f"News is not checked: {error}")

    if deal.accretion is None:
        st.warning("The buyer makes a loss, so a percentage change in EPS is not meaningful. "
                   f"EPS goes from {number(deal.standalone_eps, 2)} "
                   f"to {number(deal.pro_forma_eps, 2)}.")
    else:
        verb = "raises" if deal.eps_change >= 0 else "lowers"
        message = (f"**The acquisition {verb} earnings per share by "
                   f"{percent(abs(deal.accretion))}**, from {number(deal.standalone_eps, 2)} "
                   f"to {number(deal.pro_forma_eps, 2)} {acquirer.currency}.")
        (st.success if deal.eps_change >= 0 else st.error)(message)

    ceiling = max_premium(acquirer, target, terms)
    if ceiling is not None and ceiling >= 0:
        ceiling_text = percent(ceiling, 0)
    else:
        ceiling_text = "None" if deal.eps_change < 0 else "Above 500%"
    value = value_test(target, terms, deal, wacc)
    metrics([
        (f"Purchase price ({unit})", number(deal.offer_value)),
        ("P/E paid / buyer's P/E", f"{multiple(deal.offer_pe)} / {multiple(acquirer.pe)}"),
        (f"Break-even synergies ({unit})", number(max(0.0, deal.breakeven_synergies))),
        ("Highest premium without dilution", ceiling_text),
    ])
    if acquirer.cash is not None and deal.cash_used > acquirer.cash:
        st.warning(f"The cash need of {number(deal.cash_used)} is larger than the buyer's "
                   f"holdings of {number(acquirer.cash)} {unit}.")

    effect, value_tab, owners, credit = st.tabs(["EPS effect", "Value creation", "Your portfolio",
                                                 "Credit profile"])
    left, right = effect.columns(2)
    left.markdown(f"**What drives the change in EPS?** ({acquirer.currency} per share)")
    chart(left, charts.eps_bridge(deal.standalone_eps, deal.bridge, deal.pro_forma_eps))
    right.markdown("**EPS effect by premium and financing**")
    if deal.accretion is None:
        right.info("Not shown when the buyer makes a loss.")
    else:
        premiums = sorted({round(max(0.0, terms.premium + d), 4) for d in (-.2, -.1, 0, .1, .2)})
        stock_shares = [0, 0.25, 0.5, 0.75, 1.0]
        chart(right, charts.sensitivity_heatmap(
            sensitivity(acquirer, target, terms, premiums, stock_shares), premiums, stock_shares))
    if terms.synergies and deal.accretion is not None:
        phased = phased_accretion(acquirer, target, terms)
        effect.caption("With synergies phased in over three years, the EPS effect is " + ", ".join(
            f"{percent(a, sign=True)} in year {i}" for i, a in enumerate(phased, 1)) + ".")

    with value_tab:
        metrics([
            (f"Premium and costs ({unit})", number(value.premium_paid)),
            (f"Present value of synergies ({unit})", number(value.synergy_value)),
            (f"Value for the buyer ({unit})", number(value.value_created, sign=True)),
            ("ROIC / required return", f"{percent(value.roic)} / {percent(wacc)}"),
        ])
        if deal.eps_change >= 0 and value.value_created < 0:
            st.info("EPS rises, but the synergies do not cover the premium. The rise comes from pricing or "
                    "financing, not from value creation.")
        st.caption("Assumes that the target is fairly priced before the bid, and that the synergies last.")

    with owners:
        _shareholders(acquirer, target, terms, deal, value.synergy_value)

    with credit:
        combined = pro_forma_company(acquirer, target, terms, deal)
        rows = {
            "Net debt/EBITDA": lambda c: multiple(c.net_debt_ebitda),
            "Interest coverage (EBIT)": lambda c: multiple(c.interest_coverage),
            'Altman Z"': z_label,
        }
        st.dataframe(pd.DataFrame(
            [(name, f(acquirer), f(target), f(combined)) for name, f in rows.items()],
            columns=["", acquirer.name, target.name, "Combined"]), hide_index=True, row_height=28)
        st.caption(f"The owners of {target.name} get {percent(deal.target_ownership)} of the "
                   "combined company.")
