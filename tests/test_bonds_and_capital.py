from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from screener.demo import COMPANIES
from screener.valuation import discounted_cash_flow
from terminal import bonds, capital
from terminal.bonds import Bond

NFI = COMPANIES["NFI.DEMO"]


def test_par_bond_yields_its_coupon():
    assert bonds.yield_to_maturity(Bond(0.05, 7, 2), 100) == pytest.approx(0.05)


def test_zero_coupon_bond_has_known_answers():
    bond = Bond(0.0, 10)
    f = bonds.figures(bond, 0.04)
    assert f.dirty == pytest.approx(100 / 1.04**10)
    assert f.macaulay == pytest.approx(10)
    assert f.modified == pytest.approx(10 / 1.04)
    assert f.convexity == pytest.approx(110 / 1.04**2)


@pytest.mark.parametrize("bond", [Bond(0.04, 5), Bond(0.06, 3.3, 2), Bond(0.02, 0.4, 4)])
def test_risk_figures_match_repricing(bond):
    y, h = 0.05, 1e-4
    up, mid, down = (bonds.dirty_price(bond, y + d) for d in (h, 0, -h))
    f = bonds.figures(bond, y)
    assert f.modified == pytest.approx((down - up) / (2 * h * mid), rel=1e-5)
    assert f.convexity == pytest.approx((up + down - 2 * mid) / (h**2 * mid), rel=1e-3)
    assert f.dv01 == pytest.approx((down - up) / 2, rel=1e-5)
    assert bonds.yield_to_maturity(bond, f.clean) == pytest.approx(y)


def test_accrued_interest_halfway_through_the_period():
    assert Bond(0.06, 2.5).accrued == pytest.approx(3.0)
    assert Bond(0.06, 2.0).accrued == pytest.approx(0.0)


def test_holding_return_is_the_yield_when_rates_stand_still():
    bond = Bond(0.03, 6)
    assert bonds.holding_return(bond, 0.05, 0.0, 1.0) == pytest.approx(0.05)
    assert bonds.holding_return(bond, 0.05, 0.0, 2.0) == pytest.approx(1.05**2 - 1)
    assert bonds.holding_return(bond, 0.05, 0.01, 0.0) < 0


def test_impossible_bonds_are_rejected():
    for bad in ({"coupon": 0.05, "years": 0}, {"coupon": -0.01, "years": 5}):
        with pytest.raises(ValueError):
            Bond(**bad)
    with pytest.raises(ValueError):
        bonds.yield_to_maturity(Bond(0.05, 5), 0)


def test_spread_covers_expected_loss():
    chance = bonds.implied_default_probability(0.03, 0.4)
    assert -np.log(1 - chance) * 0.6 == pytest.approx(0.03)


def test_beta_recovers_a_known_value():
    rng = np.random.default_rng(1)
    days = pd.bdate_range("2022-01-03", periods=1000)
    market, own = rng.normal(0, 0.01, 1000), rng.normal(0, 0.005, 1000)
    index = pd.Series(100 * np.exp(np.cumsum(market)), days)
    stock = pd.Series(50 * np.exp(np.cumsum(1.3 * market + own)), days)
    b = capital.beta(stock, index)
    assert abs(b.raw - 1.3) < 3 * b.error
    assert b.adjusted == pytest.approx(2 / 3 * b.raw + 1 / 3)
    with pytest.raises(ValueError):
        capital.beta(stock[:100], index[:100])


def test_wacc_by_hand():
    c = capital.capital_cost(0.04, 1.2, 0.05, 0.06, 0.22, 750, 250)
    assert c.equity == pytest.approx(0.10)
    assert c.wacc == pytest.approx(0.75 * 0.10 + 0.25 * 0.06 * 0.78)


def test_rating_follows_interest_cover():
    def rating(cover):
        return capital.synthetic_rating(replace(NFI, ebit=cover * 100.0, interest_expense=100.0))

    assert rating(10)[0] == "AAA"
    assert rating(2.6)[0] == "BBB"
    assert rating(-1)[0] == "D"
    spreads = [rating(c)[1] for c in (10, 5, 2.6, 1.3, 0.5)]
    assert spreads == sorted(spreads)
    with pytest.raises(ValueError):
        capital.synthetic_rating(COMPANIES["SKB.DEMO"])


def test_forecast_rows_add_up_to_the_share_value():
    f = capital.forecast(NFI, 5000, 0.05, 0.09, 0.02)
    equity = f.table["present"].sum() + f.terminal - f.net_debt
    assert equity / NFI.shares == pytest.approx(f.per_share)


def test_implied_growth_reproduces_the_price():
    g = capital.implied_growth(NFI, 5000, 0.09, 0.02)
    assert discounted_cash_flow(NFI, 5000, g, 0.09, 0.02) == pytest.approx(NFI.price)
