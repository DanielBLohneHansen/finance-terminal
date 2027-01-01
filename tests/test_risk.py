import numpy as np
import pandas as pd
import pytest

from screener import risk
from screener.demo import price_history

RETURNS = price_history(["NFI.DEMO", "FJD.DEMO", "SKB.DEMO"]).pct_change().dropna()
WEIGHTS = np.array([0.5, 0.3, 0.2])


def test_historical_var_is_the_empirical_quantile():
    r = pd.Series(np.arange(-50, 51) / 1000)
    estimate = risk.historical_var(r, 0.95)
    assert estimate.var == pytest.approx(0.045)
    assert estimate.es == pytest.approx(0.0475)


def test_parametric_var_uses_known_quantile():
    r = pd.Series([-0.01, 0.01] * 500)
    assert risk.parametric_var(r, 0.99).var == pytest.approx(2.3263 * r.std(), rel=1e-4)
    assert risk.parametric_var(r, 0.99, 10).var == pytest.approx(
        risk.parametric_var(r, 0.99).var * 10**0.5)


def test_normal_monte_carlo_converges_to_parametric():
    simulated = risk.monte_carlo(RETURNS, WEIGHTS, 0.95, 1, 200_000, fat_tails=False)
    exact = risk.parametric_var(risk.portfolio_returns(RETURNS, WEIGHTS), 0.95)
    assert simulated.risk.var == pytest.approx(exact.var, rel=0.02)
    assert simulated.risk.es == pytest.approx(exact.es, rel=0.02)


def test_fat_tails_keep_volatility_but_raise_tail_risk():
    normal = risk.monte_carlo(RETURNS, WEIGHTS, 0.99, 1, 200_000, fat_tails=False)
    fat = risk.monte_carlo(RETURNS, WEIGHTS, 0.99, 1, 200_000, fat_tails=True)
    assert fat.terminal_returns.std() == pytest.approx(normal.terminal_returns.std(), rel=0.03)
    assert fat.risk.es > normal.risk.es


def test_simulation_is_reproducible():
    a = risk.monte_carlo(RETURNS, WEIGHTS, 0.95, 5, 500)
    b = risk.monte_carlo(RETURNS, WEIGHTS, 0.95, 5, 500)
    assert np.array_equal(a.paths, b.paths)
    assert a.paths.shape == (6, 500)


def test_single_and_identical_assets():
    one = RETURNS[["NFI.DEMO"]]
    assert risk.monte_carlo(one, np.array([1]), 0.95, 1, 500).risk.var > 0
    twin = pd.concat([one, one], axis=1)
    assert risk.monte_carlo(twin, np.array([1, 1]), 0.95, 1, 500).risk.var > 0


def test_risk_contributions_sum_to_one():
    assert risk.risk_contributions(RETURNS, WEIGHTS).sum() == pytest.approx(1)


def test_kupiec():
    assert risk.kupiec_p(5, 100, 0.05) == pytest.approx(1)
    # LR = 3.8415 is the 5% limit; 9 of 100 gives LR 2.75 and 10 of 100 gives 4.13
    assert risk.kupiec_p(9, 100, 0.05) > 0.05 > risk.kupiec_p(10, 100, 0.05)


def test_backtest_does_not_see_the_future():
    r = pd.Series([0.001, -0.001] * 150 + [-0.5])
    result = risk.backtest_var(r, 0.95, 250)
    assert result.var.iloc[-1] < 0.01
    assert result.returns.iloc[-1] < -result.var.iloc[-1]


def test_invalid_weights():
    with pytest.raises(ValueError):
        risk.normalise(np.array([0, 0]))


def test_ewma_reacts_to_a_shock():
    calm = pd.Series([0.005, -0.005] * 200)
    shocked = pd.concat([calm, pd.Series([-0.05, 0.04, -0.05])], ignore_index=True)
    assert risk.ewma_var(calm, 0.95).var == pytest.approx(1.6449 * 0.005, rel=1e-3)
    assert risk.ewma_var(shocked, 0.95).var > 3 * risk.ewma_var(calm, 0.95).var


def test_max_drawdown():
    assert risk.max_drawdown(pd.Series([0.10, -0.50, 0.20])) == pytest.approx(0.5)
    assert risk.max_drawdown(pd.Series([-0.10, 0.5])) == pytest.approx(0.1)


def test_christoffersen_detects_clusters():
    clustered = np.zeros(500, dtype=bool)
    clustered[100:110] = clustered[300:310] = True
    spread = np.zeros(500, dtype=bool)
    spread[::25] = True
    assert risk.christoffersen_p(clustered) < 0.01 < 0.05 < risk.christoffersen_p(spread)
    assert risk.christoffersen_p(np.zeros(500, dtype=bool)) is None


def test_ewma_backtest_does_not_see_the_future():
    r = pd.Series([0.001, -0.001] * 150 + [-0.5])
    assert risk.backtest_var(r, 0.95, 250, "ewma").var.iloc[-1] < 0.01
