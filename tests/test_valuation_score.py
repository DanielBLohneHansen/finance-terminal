from dataclasses import replace

import pytest

from screener.demo import COMPANIES
from screener.models import Company
from screener.score import SCALES, WEIGHTS, measures, points, total_score
from screener.valuation import discounted_cash_flow, multiple_ranges

C = Company("C", "Test", "Industrials", "NOK", price=10, shares=100, revenue=800, ebitda=100,
            net_income=50, debt=300, cash=100)


def test_dcf_matches_perpetuity():
    # Constant growth: 100 * 1.02 / (0.10 - 0.02) = 1275, minus net debt 200, divided by 100
    assert discounted_cash_flow(C, 100, 0.02, 0.10, 0.02) == pytest.approx(10.75)
    with pytest.raises(ValueError):
        discounted_cash_flow(C, 100, 0.02, 0.02, 0.02)


def test_multiples_use_the_median_peer():
    peers = [replace(C, price=p) for p in (8, 10, 18)]  # EV/EBITDA 10, 12 and 20
    ranges = {r.method.split(",")[0]: r for r in multiple_ranges(C, peers)}
    assert ranges["EV/EBITDA"].mid == pytest.approx(10)
    assert ranges["EV/EBITDA"].high == pytest.approx(18)
    assert multiple_ranges(C, peers[:1]) == []


def test_points_are_clipped_and_can_be_reversed():
    assert points(0.05, 0, 0.1) == pytest.approx(50)
    assert points(16, 16, 4) == 0
    assert points(2, 16, 4) == 100


def test_total_score_ignores_missing_categories():
    best = {key: full for key, (_, full) in SCALES.items()}
    assert total_score(best).total == 100
    only_price = {k: v for k, v in best.items() if k[0] == "Valuation"}
    score = total_score(only_price)
    assert score.total == 100
    assert score.coverage == pytest.approx(WEIGHTS["Valuation"] / sum(WEIGHTS.values()))
    assert total_score({}).total is None


def test_weights_change_the_score():
    values = measures(COMPANIES["FJD.DEMO"], accretion=-0.2)
    weights = dict.fromkeys(WEIGHTS, 0)
    assert total_score(values, weights | {"EPS effect": 1}).total == 0
    assert total_score(values, weights | {"Credit": 1}).total > 80


def test_losses_score_zero_and_banks_skip_credit():
    loss = total_score(measures(COMPANIES["TIN.DEMO"]))
    assert {m: p for _, m, _, p in loss.details}["P/E"] == 0
    assert total_score(measures(COMPANIES["SKB.DEMO"])).categories["Credit"] is None
