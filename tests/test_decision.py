import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

from portfolio_optimizer import decision
from portfolio_optimizer.backtest import walk_forward

CAP = 0.4


@pytest.fixture(scope="module")
def returns():
    rng = np.random.default_rng(3)
    market = rng.normal(0.0004, 0.008, (1100, 1))
    own = rng.normal(0.0001, 0.012, (1100, 5)) * np.linspace(0.6, 1.6, 5)
    return pd.DataFrame(market + own, pd.bdate_range("2018-01-01", periods=1100), list("ABCDE"))


@pytest.fixture(scope="module")
def samples(returns):
    return decision.build_samples(returns)


def test_projection_finds_the_nearest_portfolio():
    v = np.random.default_rng(0).normal(0, 1, (20, 5))
    w = decision.project(v, CAP)
    assert np.allclose(w.sum(axis=1), 1) and w.min() >= 0 and w.max() <= CAP + 1e-12
    for row, found in zip(v, w):
        exact = minimize(lambda z: ((z - row) ** 2).sum(), np.full(5, 0.2), bounds=[(0, CAP)] * 5,
                         constraints={"type": "eq", "fun": lambda z: z.sum() - 1}, options={"ftol": 1e-14})
        assert found == pytest.approx(exact.x, abs=1e-5)


def test_fast_solver_beats_every_random_portfolio(samples):
    best = decision.utility(decision.best_weights(samples.y, samples.cov, CAP), samples.y, samples.cov)
    other = decision.project(np.random.default_rng(1).normal(0, 1, samples.y.shape), CAP)
    assert (best >= decision.utility(other, samples.y, samples.cov) - 1e-9).all()


def test_spo_loss_is_above_the_regret_and_has_the_right_gradient(samples):
    loss = decision._spo_loss(samples.x, samples.cov, samples.y, CAP, 0.0)
    for theta in np.random.default_rng(2).normal(0, 0.1, (5, 4)):
        value, slope = loss(theta)
        guess = samples.x @ theta
        chosen = decision.best_weights(guess, samples.cov, CAP)
        assert value >= decision.regret(chosen, samples.y, samples.cov, CAP).mean() - 1e-6
        steps = [(loss(theta + h)[0] - loss(theta - h)[0]) / 2e-4 for h in np.eye(4) * 1e-4]
        assert slope == pytest.approx(steps, abs=1e-3)


def test_regret_is_zero_with_perfect_foresight(samples):
    best = decision.best_weights(samples.y, samples.cov, CAP)
    assert decision.regret(best, samples.y, samples.cov, CAP) == pytest.approx(0, abs=1e-9)


def test_spo_learns_a_pattern_that_is_there(samples):
    """If past winners keep winning, both methods must find it and choose better than chance."""
    y = 0.5 * samples.x[:, :, 0]
    clear = decision.Samples(samples.day, samples.x, samples.cov, y)
    for method in decision.METHODS:
        theta = decision.fit(clear, 10**9, method, CAP, 0.01)
        assert theta[0] > 0.1 and theta[0] > 3 * np.abs(theta[1:]).max()
        chosen = decision.best_weights(samples.x @ theta, samples.cov, CAP)
        flat = decision.best_weights(0 * y, samples.cov, CAP)
        assert (decision.regret(chosen, y, samples.cov, CAP).mean()
                < 0.3 * decision.regret(flat, y, samples.cov, CAP).mean())


def test_learning_has_no_lookahead(returns):
    changed = returns.copy()
    changed.iloc[900:] = -changed.iloc[900:] * 3
    a = walk_forward(returns, 756, 63, max_weight=CAP, strategies=decision.METHODS).returns
    b = walk_forward(changed, 756, 63, max_weight=CAP, strategies=decision.METHODS).returns
    pd.testing.assert_frame_equal(a.iloc[:144], b.iloc[:144])
    assert not np.allclose(a.iloc[144:], b.iloc[144:])


def test_only_finished_quarters_are_used(samples):
    early = decision.fit(samples, 800, "two_stage", CAP)
    y = np.where((samples.day + decision.HORIZON > 800)[:, None], 99.0, samples.y)
    late = decision.fit(decision.Samples(samples.day, samples.x, samples.cov, y), 800, "two_stage", CAP)
    assert (early == late).all()


def test_regimes_are_sorted_by_the_benchmark():
    days = pd.bdate_range("2020-01-01", periods=3 * decision.HORIZON)
    drift = np.repeat([0.002, 0.0, -0.002], decision.HORIZON)
    table = decision.by_regime(pd.DataFrame({"equal_weight": drift, "spo": drift / 2}, days))
    assert list(table.index) == ["Rising", "Sideways", "Falling"] and (table["quarters"] == 1).all()
