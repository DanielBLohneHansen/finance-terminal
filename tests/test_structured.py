import numpy as np
import pytest

from screener.structured import breaking_point, collateral_call, tranche_loss, tranche_risk


def test_tranche_loss():
    losses = tranche_loss(np.array([0.2, 0.3, 0.65, 1.0]), 0.3, 1.0)
    assert losses == pytest.approx([0, 0, 0.5, 1])


@pytest.mark.parametrize("correlation, probability, expected", [
    (0.1, 0.007, 0.0004), (0.3, 0.062, 0.009), (0.5, 0.099, 0.025)])
def test_large_pool_reference_values(correlation, probability, expected):
    """Known values for a very large portfolio: 10% default rate, losses above 30%."""
    result = tranche_risk(0.10, correlation, 0.30, names=3000)
    assert result.loss_probability == pytest.approx(probability, abs=0.0007)
    assert result.expected_loss == pytest.approx(expected, abs=0.0007)


def test_independent_pool_is_binomial():
    result = tranche_risk(0.10, 0.0, 0.30, names=10)
    # P(X >= 4) for X ~ Bin(10; 0.1)
    assert result.loss_probability == pytest.approx(0.0127952, abs=1e-6)


def test_correlation_moves_risk_but_not_expected_pool_loss():
    for correlation in (0, 0.2, 0.6, 0.95):
        r = tranche_risk(0.08, correlation, 0.30, loss_given_default=0.6)
        assert r.probability.sum() == pytest.approx(1)
        assert r.probability @ r.pool_loss == pytest.approx(0.048, abs=1e-5)
    # Near full correlation the top behaves like a single loan.
    assert tranche_risk(0.10, 0.999, 0.30).expected_loss == pytest.approx(0.10, abs=0.01)


def test_matches_monte_carlo():
    rng = np.random.default_rng(1)
    factor = rng.standard_normal((100_000, 1))
    assets = np.sqrt(0.3) * factor + np.sqrt(0.7) * rng.standard_normal((100_000, 50))
    pool = (assets < -1.2815516).mean(axis=1)
    exact = tranche_risk(0.10, 0.3, 0.30, names=50)
    assert tranche_loss(pool, 0.3, 1).mean() == pytest.approx(exact.expected_loss, rel=0.05)


def test_collateral():
    assert collateral_call(79, 0.10) == pytest.approx(7.9)
    assert collateral_call(79, 0.10, threshold=10) == 0
    fall = breaking_point(79, 26.8, 1)
    assert collateral_call(79, fall, 1) == pytest.approx(26.8)
    assert breaking_point(10, 20) is None


def test_invalid_input():
    with pytest.raises(ValueError):
        tranche_risk(0.1, 1.0, 0.3)
    with pytest.raises(ValueError):
        tranche_risk(0.1, 0.1, 0.5, 0.4)
