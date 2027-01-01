import math
from dataclasses import replace
from statistics import NormalDist

import pytest

from screener.credit import DISTRESS, GREY, SAFE, altman_z, f_score, merton, piotroski
from screener.demo import COMPANIES
from screener.models import AnnualFigures, Company

C = Company("C", "Test", "Industrials", "NOK", price=6, shares=100, revenue=1500, ebit=100,
            total_assets=1000, current_assets=400, current_liabilities=200,
            total_liabilities=500, retained_earnings=300, equity=500)


def test_z_by_hand():
    # 1,2*0,2 + 1,4*0,3 + 3,3*0,1 + 0,6*1,2 + 1,0*1,5
    z = altman_z(C)
    assert z.score == pytest.approx(0.24 + 0.42 + 0.33 + 0.72 + 1.5)
    assert z.zone == SAFE


def test_z_double_prime_by_hand():
    # 6,56*0,2 + 3,26*0,3 + 6,72*0,1 + 1,05*1,0
    z = altman_z(C, 'Z"')
    assert z.score == pytest.approx(1.312 + 0.978 + 0.672 + 1.05)
    assert len(z.components) == 4


def test_zones():
    assert altman_z(replace(C, revenue=500)).zone == GREY       # 2,21
    assert altman_z(replace(C, revenue=50)).zone == DISTRESS    # 1,76


def test_rejects_banks_and_missing_data():
    with pytest.raises(ValueError, match="financial companies"):
        altman_z(COMPANIES["SKB.DEMO"])
    with pytest.raises(ValueError, match="EBIT"):
        altman_z(replace(C, ebit=None))


def test_merton_solves_both_equations():
    company = replace(C, debt=800, current_debt=200, volatility=0.4)
    m = merton(company, risk_free=0.03)
    assert m.default_point == 500  # 200 + half of 600
    cdf = NormalDist().cdf
    d1 = (math.log(m.asset_value / 500) + 0.03 + m.asset_volatility**2 / 2) / m.asset_volatility
    equity = m.asset_value * cdf(d1) - 500 * math.exp(-0.03) * cdf(d1 - m.asset_volatility)
    assert equity == pytest.approx(600)
    assert cdf(d1) * m.asset_volatility * m.asset_value / 600 == pytest.approx(0.4)


def test_merton_risk_rises_with_debt_and_volatility():
    base = merton(replace(C, debt=800, volatility=0.4)).default_probability
    assert merton(replace(C, debt=1600, volatility=0.4)).default_probability > base
    assert merton(replace(C, debt=800, volatility=0.7)).default_probability > base
    with pytest.raises(ValueError, match="debt"):
        merton(replace(C, debt=0, volatility=0.4))


def test_piotroski():
    before = AnnualFigures(50, 60, 1000, 300, 400, 200, 100, 300, 900)
    better = AnnualFigures(80, 90, 1000, 250, 450, 200, 100, 350, 1000)
    assert f_score(replace(C, annual=(better, before))) == (9, 9)
    worse = AnnualFigures(-10, -20, 1000, 350, 350, 200, 120, 250, 850)
    assert f_score(replace(C, annual=(worse, before))) == (0, 9)
    unknown = replace(better, gross_profit=None)
    tests = dict(piotroski(replace(C, annual=(unknown, before))))
    assert tests["Higher gross margin"] is None
