from dataclasses import replace

import pytest

from screener.demo import COMPANIES
from screener.merger import (
    DealTerms, analyse_deal, holder_returns, max_premium, on_basis, phased_accretion,
    pro_forma_company, sensitivity,
    value_test,
)
from screener.models import Company

A = Company("A", "Acquirer", "Industrials", "NOK", price=20, shares=100, net_income=100, equity=500)
T = Company("T", "Target", "Industrials", "NOK", price=10, shares=50, net_income=50, equity=300)
PLAIN = DealTerms(premium=0.2, stock_share=1, debt_share=0, intangibles_share=0, fees=0)


def test_all_stock_by_hand():
    # Bid 600, 30 new shares: (100 + 50) / 130 = 1.1538 against 1.00
    deal = analyse_deal(A, T, PLAIN)
    assert deal.offer_value == pytest.approx(600)
    assert deal.new_shares == pytest.approx(30)
    assert deal.pro_forma_eps == pytest.approx(150 / 130)
    assert deal.accretion == pytest.approx(150 / 130 - 1)
    assert deal.target_ownership == pytest.approx(30 / 130)


def test_mixed_deal_by_hand():
    terms = DealTerms(premium=0.2, stock_share=0.5, debt_share=0.3, synergies=20, debt_rate=0.10,
                      cash_yield=0.05, tax_rate=0.25, intangibles_share=0.5,
                      amortization_years=10, fees=0.01)
    # Debt 180 -> interest 18. Cash 120 + 6 -> 6.3. Excess value 300 -> amortization 15.
    deal = analyse_deal(A, T, terms)
    assert deal.pro_forma_net_income == pytest.approx(150 + (20 - 18 - 6.3 - 15) * 0.75)
    assert deal.pro_forma_shares == pytest.approx(115)


def test_all_stock_rule_of_thumb():
    """A stock deal is EPS neutral when the P/E paid equals the buyer's P/E (here 20)."""
    neutral = replace(PLAIN, premium=1.0)
    assert analyse_deal(A, T, neutral).accretion == pytest.approx(0)
    assert max_premium(A, T, PLAIN) == pytest.approx(1.0)


def test_breakeven_synergies_give_zero_effect():
    a, t = COMPANIES["NFI.DEMO"], COMPANIES["FJD.DEMO"]
    terms = DealTerms()
    needed = analyse_deal(a, t, terms).breakeven_synergies
    assert analyse_deal(a, t, replace(terms, synergies=needed)).accretion == pytest.approx(0)


def test_bridge_sums_to_eps_change():
    deal = analyse_deal(COMPANIES["NFI.DEMO"], COMPANIES["HVS.DEMO"], DealTerms(synergies=100))
    assert sum(v for _, v in deal.bridge) == pytest.approx(deal.eps_change)


def test_pro_forma_balance_sheet_balances():
    a, t = COMPANIES["NFI.DEMO"], COMPANIES["VID.DEMO"]
    terms = DealTerms()
    p = pro_forma_company(a, t, terms, analyse_deal(a, t, terms))
    assert p.total_assets - p.total_liabilities == pytest.approx(p.equity)


def test_sensitivity_matches_base_case():
    terms = DealTerms(premium=0.3, stock_share=0.5, debt_share=0.3)
    grid = sensitivity(A, T, terms, [0.3], [0.5, 1.0])
    assert grid[0][0] == pytest.approx(analyse_deal(A, T, terms).accretion)


def test_loss_making_acquirer_has_no_percentage():
    assert analyse_deal(replace(A, net_income=-10), T, PLAIN).accretion is None


def test_invalid_input():
    with pytest.raises(ValueError):
        DealTerms(stock_share=0.8, debt_share=0.3)
    with pytest.raises(ValueError, match="currency"):
        analyse_deal(A, replace(T, currency="USD"), PLAIN)
    with pytest.raises(ValueError, match="lacks"):
        analyse_deal(A, replace(T, net_income=None), PLAIN)


def test_separate_tax_rates_and_refinancing():
    target = replace(T, debt=200, interest_expense=6)
    terms = replace(PLAIN, synergies=100, tax_rate=0.2, target_tax_rate=0.78, debt_rate=0.08,
                    refinance_target_debt=True)
    # Synergies 100 * 0.22 = 22. Refinancing (200 * 8% - 6) * 0.8 = 8.
    deal = analyse_deal(A, target, terms)
    assert deal.pro_forma_net_income == pytest.approx(150 + 22 - 8)
    needed = replace(terms, premium=2.0)
    breakeven = analyse_deal(A, target, needed).breakeven_synergies
    assert analyse_deal(A, target, replace(needed, synergies=breakeven)).accretion == (
        pytest.approx(0))


def test_earnings_basis():
    assert on_basis(replace(A, net_income_next_year=120), "next_year").net_income == 120
    with pytest.raises(ValueError, match="estimate next year"):
        on_basis(A, "next_year")


def test_phased_synergies_end_at_full_effect():
    terms = replace(PLAIN, synergies=30)
    phased = phased_accretion(A, T, terms)
    assert phased == sorted(phased)
    assert phased[-1] == pytest.approx(analyse_deal(A, T, terms).accretion)


def test_value_test_by_hand():
    target = replace(T, ebit=70, debt=100, cash=40)
    terms = replace(PLAIN, synergies=20, tax_rate=0.25, fees=0.01)
    deal = analyse_deal(A, target, terms)
    result = value_test(target, terms, deal, wacc=0.10)
    # Premium 100 + fee 6. Synergies after tax 15 per year: 5, 10, and then 15 forever.
    assert result.premium_paid == pytest.approx(106)
    assert result.synergy_value == pytest.approx(5 / 1.1 + 10 / 1.21 + 15 / 0.1 / 1.21)
    # (70 + 20) * 0,75 / (600 + 6 + 100 - 40)
    assert result.roic == pytest.approx(67.5 / 666)


@pytest.mark.parametrize("stock", [0.0, 0.5, 1.0])
def test_bid_only_moves_value_between_the_owners(stock):
    buyer, target = COMPANIES["NFI.DEMO"], COMPANIES["HVS.DEMO"]
    terms = DealTerms(stock_share=stock, debt_share=0, fees=0.01)
    deal = analyse_deal(buyer, target, terms)
    change = holder_returns(buyer, target, terms, deal, synergy_value=900)
    total = change.acquirer * buyer.market_cap + change.target * target.market_cap
    assert total == pytest.approx(900 - deal.fees)
    if stock == 0:  # in cash, the target's owners get exactly the premium
        assert change.target == pytest.approx(terms.premium)

