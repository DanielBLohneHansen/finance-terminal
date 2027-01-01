from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import requests

from portfolio_optimizer.backtest import walk_forward
from portfolio_optimizer.data import clean_prices, to_returns
from portfolio_optimizer.explain import (
    build_facts, explain, explain_with_rules, unsupported_numbers,
)
from portfolio_optimizer.metrics import (
    asset_breakdown, portfolio_metrics, realized_metrics, sharpe_difference,
)
from portfolio_optimizer.optimize import (
    RETURN_MODELS, RISK_MODELS, STRATEGIES, Estimates, _apply_cap, efficient_frontier, estimate,
    optimize,
)
from portfolio_optimizer.score import load_score_config, score, win_share

NAMES = list("ABCDEF")


@pytest.fixture
def returns():
    rng = np.random.default_rng(7)
    market = rng.normal(0.0010, 0.008, (1100, 1))
    own = rng.normal(0.0002, 0.012, (1100, 6)) * np.linspace(0.6, 1.8, 6)
    dates = pd.bdate_range("2018-01-01", periods=1100)
    return pd.DataFrame(market + own, index=dates, columns=NAMES)


@pytest.fixture
def est(returns):
    return estimate(returns)


def make(mu, cov):
    names = NAMES[: len(mu)]
    return Estimates(pd.Series(mu, names), pd.DataFrame(cov, names, names))


def facts_for(est, strategy="max_sharpe", cap=0.3):
    w = optimize(est, strategy, 0.02, cap)
    eq = optimize(est, "equal_weight", 0.02, cap)
    return build_facts(strategy, portfolio_metrics(w, est, 0.02),
                       asset_breakdown(w, est, 0.02, cap), 0.02, cap,
                       portfolio_metrics(eq, est, 0.02))


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_weights_respect_limits(est, strategy):
    w = optimize(est, strategy, max_weight=0.3)
    assert w.sum() == pytest.approx(1)
    assert w.min() >= 0 and w.max() <= 0.3 + 1e-6


def test_max_sharpe_matches_closed_form():
    mu = np.array([0.08, 0.10, 0.12])
    cov = np.array([[0.04, 0.01, 0.0], [0.01, 0.05, 0.01], [0.0, 0.01, 0.09]])
    expected = np.linalg.solve(cov, mu - 0.02)
    w = optimize(make(mu, cov), "max_sharpe", 0.02)
    np.testing.assert_allclose(w, expected / expected.sum(), atol=1e-4)


def test_min_volatility_matches_closed_form():
    w = optimize(make([0.1, 0.1], np.diag([0.04, 0.01])), "min_volatility")
    np.testing.assert_allclose(w, [0.2, 0.8], atol=1e-5)


def test_risk_parity_equalizes_risk(est):
    w = optimize(est, "risk_parity")
    np.testing.assert_allclose(asset_breakdown(w, est, 0.02)["risk_share"], 1 / 6, atol=1e-3)


@pytest.mark.parametrize("cap", [1.0, 0.3])
def test_max_sharpe_beats_random_portfolios(est, cap):
    best = portfolio_metrics(optimize(est, "max_sharpe", 0.02, cap), est, 0.02)["sharpe"]
    w = np.random.default_rng(1).dirichlet(np.ones(6), 20_000)
    w = w[w.max(axis=1) <= cap]
    vol = np.sqrt(np.einsum("ij,jk,ik->i", w, est.cov.to_numpy(), w))
    assert len(w) > 100
    assert best >= ((w @ est.mu.to_numpy() - 0.02) / vol).max()


def test_required_return_explains_selection():
    # B has a decent return but moves with A and is riskier, so it is excluded.
    vol = np.array([0.15, 0.25, 0.20])
    corr = np.array([[1, 0.9, 0.1], [0.9, 1, 0.1], [0.1, 0.1, 1]])
    est = make([0.10, 0.09, 0.09], corr * np.outer(vol, vol))
    table = asset_breakdown(optimize(est, "max_sharpe", 0.02), est, 0.02)
    assert table.loc["B", "status"] == "excluded" and table.loc["B", "return_gap"] < 0
    np.testing.assert_allclose(table.loc[["A", "C"], "return_gap"], 0, atol=1e-4)
    assert table["risk_share"].sum() == pytest.approx(1)


def test_errors_are_clear(est):
    with pytest.raises(ValueError, match="max_weight"):
        optimize(est, "max_sharpe", max_weight=0.1)
    with pytest.raises(ValueError, match="risk-free"):
        optimize(est, "max_sharpe", rf=5.0)


def test_frontier_rises_with_risk(est):
    f = efficient_frontier(est, 0.4)
    assert (np.diff(f["volatility"]) > -1e-6).all()
    assert (np.diff(f["return"]) > 0).all()


def test_backtest_has_no_lookahead(returns):
    changed = returns.copy()
    changed.iloc[900:] = -changed.iloc[900:] * 3
    a = walk_forward(returns, 500, 50).returns
    b = walk_forward(changed, 500, 50).returns
    pd.testing.assert_frame_equal(a.iloc[:400], b.iloc[:400])
    assert a.index[0] == returns.index[500] and len(a) == 600


def test_backtest_costs_and_drift():
    dates = pd.bdate_range("2020-01-01", periods=130)
    noise = np.random.default_rng(0).normal(0, 0.01, (130, 2))
    r = pd.DataFrame(noise, dates, ["A", "B"])
    free = walk_forward(r, 100, 100, cost_bps=0, strategies=("equal_weight",)).returns
    paid = walk_forward(r, 100, 100, cost_bps=100, strategies=("equal_weight",)).returns
    # One rebalance, then buy-and-hold: the average of the two assets' growth.
    expected = (1 + r.iloc[100:]).prod().mean()
    assert (1 + free["equal_weight"]).prod() == pytest.approx(expected)
    assert (1 + paid["equal_weight"]).prod() == pytest.approx(expected * 0.99)


def test_realized_drawdown_counts_from_start():
    assert realized_metrics(pd.Series([-0.1, 0.05]), 0)["max_drawdown"] == pytest.approx(-0.1)


def test_bad_prices_are_rejected():
    dates = pd.bdate_range("2024-01-01", periods=10)
    good = pd.DataFrame({"A": range(1, 11), "B": range(2, 12)}, dates, dtype=float)
    assert len(to_returns(clean_prices(good))) == 9
    with pytest.raises(ValueError, match="No prices found for: C"):
        clean_prices(good.assign(C=np.nan))
    sparse = good.copy()
    sparse.iloc[:5, 1] = np.nan
    with pytest.raises(ValueError, match="B"):
        clean_prices(sparse)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_rule_explanation_only_uses_known_numbers(est, strategy):
    facts = facts_for(est, strategy)
    assert unsupported_numbers(explain_with_rules(facts), facts) == []


def test_invented_numbers_are_flagged(est):
    facts = facts_for(est)
    assert unsupported_numbers("Sharpe is 98,76 and weight 87.6%", facts) == ["98,76", "87.6"]


def fake_ollama(text, done="stop", status=200):
    def post(url, **kwargs):
        post.request = kwargs["json"]
        return SimpleNamespace(
            status_code=status, raise_for_status=lambda: None,
            json=lambda: {"message": {"content": text}, "done_reason": done})
    return post


def test_ai_explanation_is_checked(est):
    post = fake_ollama("```markdown\nThe return will be 98.7%.\n```")
    result = explain(facts_for(est), post=post)
    assert result.text == "The return will be 98.7%."
    assert result.source == "ai" and result.unsupported == ["98.7"]
    assert "English" in post.request["messages"][0]["content"]


def test_falls_back_to_rules(est):
    def down(url, **kwargs):
        raise requests.ConnectionError("down")

    for post in (down, fake_ollama("", status=404), fake_ollama("Halv", done="length")):
        result = explain(facts_for(est), post=post)
        assert result.source == "rules" and result.note


@pytest.mark.parametrize("risk_model", RISK_MODELS)
@pytest.mark.parametrize("return_model", RETURN_MODELS)
def test_estimation_models_are_usable(returns, return_model, risk_model):
    est = estimate(returns, 0.5, return_model, risk_model)
    assert np.isfinite(est.mu).all() and list(est.mu.index) == NAMES
    assert np.linalg.eigvalsh(est.cov).min() > 0


def test_ewma_reacts_to_recent_risk(returns):
    calm_then_wild = returns.copy()
    calm_then_wild.iloc[-60:] *= 3
    even = estimate(calm_then_wild, risk_model="ledoit_wolf").cov
    recent = estimate(calm_then_wild, risk_model="ewma").cov
    assert np.trace(recent) > 1.3 * np.trace(even)


def test_bayes_stein_pulls_history_together(returns):
    history = estimate(returns, return_model="history").mu
    pulled = estimate(returns, return_model="bayes_stein").mu
    assert 0 < pulled.std() < history.std()
    assert pulled.corr(history) == pytest.approx(1)


def test_momentum_ignores_latest_month(returns):
    changed = returns.copy()
    changed.iloc[-21:] = changed.iloc[-21:].sample(frac=1, random_state=1).to_numpy()
    a, b = (estimate(r, return_model="momentum", risk_model="sample").mu for r in (returns, changed))
    np.testing.assert_allclose(a, b)


def test_hrp_uses_inverse_variance_for_two_assets():
    w = optimize(make([0.1, 0.1], np.diag([0.04, 0.01])), "hrp")
    np.testing.assert_allclose(w, [0.2, 0.8])


def test_max_diversification_matches_closed_form():
    vol = np.array([0.1, 0.2, 0.3])
    corr = np.array([[1, 0.3, 0.1], [0.3, 1, 0.2], [0.1, 0.2, 1]])
    cov = corr * np.outer(vol, vol)
    expected = np.linalg.solve(cov, vol)
    w = optimize(make([0.1] * 3, cov), "max_diversification")
    np.testing.assert_allclose(w, expected / expected.sum(), atol=1e-4)


def test_min_cvar_beats_random_portfolios(returns, est):
    centered = (returns - returns.mean()).to_numpy()
    days = int(0.05 * len(centered))

    def tail_loss(w):
        return -np.sort(centered @ w, axis=0)[:days].mean(axis=0)

    w = np.random.default_rng(2).dirichlet(np.ones(6), 3000).T
    assert tail_loss(optimize(est, "min_cvar").to_numpy()) <= tail_loss(w).min() + 1e-6


def test_cap_redistributes_excess():
    np.testing.assert_allclose(_apply_cap(np.array([0.7, 0.2, 0.1]), 0.5), [0.5, 1 / 3, 1 / 6])
    np.testing.assert_allclose(_apply_cap(np.array([0.7, 0.28, 0.02]), 0.4), [0.4, 0.4, 0.2])


def test_score_follows_config(tmp_path):
    realized = pd.DataFrame({"sharpe": [1.0, 0.5], "cvar": [-0.03, -0.01]}, ["A", "B"])
    path = tmp_path / "score.toml"
    text = """[sharpe]
weight = {}
zero = 0
full = 1
[cvar]
weight = {}
zero = -0.03
full = -0.01
"""
    path.write_text(text.format(3, 1))
    points = score(realized, load_score_config(path))
    assert points["total"].to_dict() == pytest.approx({"A": 75, "B": 62.5})
    path.write_text(text.format(1, 1))
    assert score(realized, load_score_config(path)).index[0] == "B"
    wins = win_share(points)
    # A wins when the weight on Sharpe is above 2/3.
    assert wins["A"] == pytest.approx(1 / 3, abs=0.02) and wins.sum() == pytest.approx(1)


def test_bad_score_config_is_rejected(tmp_path):
    path = tmp_path / "score.toml"
    path.write_text("[sharpe]\nweight = 1\n")
    with pytest.raises(ValueError, match="sharpe"):
        load_score_config(path)
    config = {"luck": {"weight": 1, "zero": 0, "full": 1}}
    with pytest.raises(ValueError, match="luck"):
        score(pd.DataFrame({"sharpe": [1.0]}, ["A"]), config)


def test_sharpe_difference_interval():
    rng = np.random.default_rng(3)
    base = rng.normal(0.0004, 0.01, 2500)
    r = pd.DataFrame({"equal_weight": base, "better": base + 0.0006,
                      "similar": base + rng.normal(0, 0.002, 2500)})
    gap = sharpe_difference(r, "equal_weight", 0.02)
    assert gap.loc["better", "low"] > 0
    assert gap.loc["similar", "low"] < 0 < gap.loc["similar", "high"]
    assert gap.loc["equal_weight"].abs().max() == 0


def test_backtest_turnover_leaves_out_first_purchase():
    r = pd.DataFrame(0.0, pd.bdate_range("2020-01-01", periods=400), ["A", "B"])
    r += np.random.default_rng(0).normal(0, 0.01, r.shape)
    r.iloc[100:] = 0.0
    summary = walk_forward(r, 100, 50, strategies=("equal_weight",)).summary(0.0)
    assert summary.loc["equal_weight", "turnover"] == pytest.approx(0)
    assert summary.loc["equal_weight", "spread"] == pytest.approx(1)
