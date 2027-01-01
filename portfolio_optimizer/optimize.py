"""Estimation of return and risk, and the portfolio construction methods."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import linprog, minimize
from scipy.spatial.distance import squareform
from sklearn.covariance import LedoitWolf

TRADING_DAYS = 252
STRATEGIES = (
    "max_sharpe", "min_volatility", "risk_parity", "max_diversification",
    "hrp", "min_cvar", "blend", "equal_weight",
)
RETURN_MODELS = ("history", "shrunk", "bayes_stein", "capm", "momentum")
RISK_MODELS = ("sample", "ledoit_wolf", "ewma")


@dataclass(frozen=True)
class Estimates:
    """Annualized expected returns and covariance, plus the daily returns behind them."""

    mu: pd.Series
    cov: pd.DataFrame
    scenarios: pd.DataFrame | None = None


def _covariance(returns: pd.DataFrame, model: str, halflife: int = 126) -> np.ndarray:
    x = returns.to_numpy()
    if model == "sample":
        return np.cov(x, rowvar=False) * TRADING_DAYS
    if model == "ledoit_wolf":
        return LedoitWolf().fit(x).covariance_ * TRADING_DAYS
    if model == "ewma":
        # Recent days count more. Ledoit-Wolf then shrinks the weighted data.
        weight = 0.5 ** (np.arange(len(x))[::-1] / halflife)
        weight /= weight.sum()
        scaled = (x - weight @ x) * np.sqrt(weight * len(x))[:, None]
        return LedoitWolf(assume_centered=True).fit(scaled).covariance_ * TRADING_DAYS
    raise ValueError(f"Unknown risk model: {model}. Choose from {', '.join(RISK_MODELS)}.")


def _expected_returns(
    returns: pd.DataFrame, cov: np.ndarray, model: str, shrinkage: float
) -> pd.Series:
    history = returns.mean() * TRADING_DAYS
    n, years = returns.shape[1], len(returns) / TRADING_DAYS
    if model == "history":
        return history
    if model == "shrunk":
        return (1 - shrinkage) * history + shrinkage * history.mean()
    if model == "bayes_stein":
        # Jorion (1986): the data decide how far to pull toward the return of the
        # minimum-variance portfolio. Noisier averages are pulled further.
        inverse_one = np.linalg.solve(cov, np.ones(n))
        target = float(inverse_one @ history / inverse_one.sum())
        gap = history - target
        distance = float(gap @ np.linalg.solve(cov, gap)) * years
        return history - (n + 2) / (n + 2 + distance) * gap
    if model == "capm":
        # Return in proportion to beta against the equal-weight average of the assets.
        # This keeps the average and ranks assets by market risk.
        beta = cov.mean(axis=1) / cov.mean()
        return history.mean() * pd.Series(beta, returns.columns)
    if model == "momentum":
        # Grinold: expected extra return = skill * volatility * score. The score is the
        # last year's return without the latest month; 0.05 is a modest skill level.
        past = (1 + returns.iloc[-TRADING_DAYS:-21]).prod() - 1
        spread = past.std()
        score = ((past - past.mean()) / spread).clip(-2, 2) if spread > 0 else past * 0
        return history.mean() + 0.05 * np.sqrt(np.diag(cov)) * score
    raise ValueError(f"Unknown return model: {model}. Choose from {', '.join(RETURN_MODELS)}.")


def estimate(
    returns: pd.DataFrame,
    shrinkage: float = 0.5,
    return_model: str = "momentum",
    risk_model: str = "ewma",
) -> Estimates:
    """Estimate annual return and risk from daily returns.

    `shrinkage` applies to the "shrunk" return model: 0 = pure history, 1 = all equal.
    """
    if not 0 <= shrinkage <= 1:
        raise ValueError("shrinkage must be between 0 and 1.")
    cov = _covariance(returns, risk_model)
    names = returns.columns
    mu = _expected_returns(returns, cov, return_model, shrinkage)
    return Estimates(mu, pd.DataFrame(cov, index=names, columns=names), returns)


def _solve(objective, n: int, max_weight: float, extra=()) -> np.ndarray:
    """Minimize over long-only weights that sum to 1, each at most max_weight."""
    start = np.full(n, 1 / n)
    # Near the optimum the strictest tolerance can be out of numerical reach, so loosen
    # it step by step and continue from the best point so far.
    for tolerance in (1e-12, 1e-10, 1e-8):
        result = minimize(
            objective,
            start,
            jac=True,
            method="SLSQP",
            bounds=[(0.0, max_weight)] * n,
            constraints=[
                {"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(n)},
                *extra,
            ],
            options={"maxiter": 1000, "ftol": tolerance},
        )
        if result.success:
            break
        if np.isfinite(result.x).all():
            start = np.clip(result.x, 0, max_weight)
    else:
        raise RuntimeError(f"Optimization failed: {result.message}")
    weights = np.where(result.x < 1e-5, 0, result.x)
    return weights / weights.sum()


def _variance_objective(cov: np.ndarray):
    scale = np.trace(cov) / len(cov)
    return lambda w: (w @ cov @ w / scale, 2 * cov @ w / scale)


def _max_ratio(reward: np.ndarray, cov: np.ndarray, max_weight: float) -> np.ndarray:
    """Maximize reward per unit of volatility."""

    def negative_ratio(w):
        vol = np.sqrt(w @ cov @ w)
        ratio = w @ reward / vol
        return -ratio, -(reward / vol - ratio * (cov @ w) / vol**2)

    return _solve(negative_ratio, len(reward), max_weight)


def _min_cvar(scenarios: pd.DataFrame, max_weight: float, level: float = 0.95) -> np.ndarray:
    """Minimize the average loss on the worst 5% of days (Rockafellar and Uryasev, 2000).

    Daily returns are centered first, so past winners are not rewarded as low risk.
    """
    x = (scenarios - scenarios.mean()).to_numpy()
    days, n = x.shape
    # Variables: n weights, the VaR level, and each day's loss beyond VaR.
    cost = np.concatenate([np.zeros(n), [1], np.full(days, 1 / ((1 - level) * days))])
    beyond = np.hstack([-x, -np.ones((days, 1)), -np.eye(days)])
    budget = np.concatenate([np.ones(n), np.zeros(days + 1)])[None, :]
    result = linprog(
        cost, A_ub=beyond, b_ub=np.zeros(days), A_eq=budget, b_eq=[1],
        bounds=[(0, max_weight)] * n + [(None, None)] + [(0, None)] * days, method="highs",
    )
    if not result.success:
        raise RuntimeError(f"Optimization failed: {result.message}")
    weights = np.clip(result.x[:n], 0, None)
    return weights / weights.sum()


def _apply_cap(weights: np.ndarray, max_weight: float) -> np.ndarray:
    """Cap weights and hand the excess to the remaining assets in proportion."""
    weights = weights.copy()
    capped = np.zeros(len(weights), dtype=bool)
    while (weights > max_weight + 1e-12).any():
        capped |= weights > max_weight + 1e-12
        weights[capped] = max_weight
        free = ~capped
        if not free.any():
            break
        weights[free] *= (1 - max_weight * capped.sum()) / weights[free].sum()
    return weights


def _hrp(cov: np.ndarray) -> np.ndarray:
    """Hierarchical risk parity (Lopez de Prado, 2016).

    Similar assets are grouped, and money is split between groups by inverse variance.
    """
    vol = np.sqrt(np.diag(cov))
    distance = np.sqrt(np.clip((1 - cov / np.outer(vol, vol)) / 2, 0, None))
    np.fill_diagonal(distance, 0)
    order = leaves_list(linkage(squareform(distance, checks=False), "single"))

    def cluster_variance(items):
        block = cov[np.ix_(items, items)]
        w = 1 / np.diag(block)
        w /= w.sum()
        return w @ block @ w

    weights, clusters = np.ones(len(cov)), [order]
    while clusters:
        items = clusters.pop()
        if len(items) < 2:
            continue
        left, right = items[: len(items) // 2], items[len(items) // 2 :]
        var_left, var_right = cluster_variance(left), cluster_variance(right)
        share = var_right / (var_left + var_right)
        weights[left] *= share
        weights[right] *= 1 - share
        clusters += [left, right]
    return weights


def optimize(
    est: Estimates, strategy: str = "max_sharpe", rf: float = 0.02, max_weight: float = 1.0
) -> pd.Series:
    """Return portfolio weights for one strategy."""
    n = len(est.mu)
    mu, cov = est.mu.to_numpy(), est.cov.to_numpy()
    if not 0 < max_weight <= 1 or max_weight * n < 1 - 1e-9:
        raise ValueError(f"max_weight must be at least {1 / n:.1%} with {n} assets.")

    if strategy == "equal_weight":
        weights = np.full(n, 1 / n)
    elif strategy == "min_volatility":
        weights = _solve(_variance_objective(cov), n, max_weight)
    elif strategy == "max_sharpe":
        excess = mu - rf
        if excess.max() <= 0:
            raise ValueError(
                "No asset is expected to beat the risk-free rate, so the Sharpe "
                "ratio cannot be maximized. Use min_volatility instead."
            )
        weights = _max_ratio(excess, cov, max_weight)
    elif strategy == "max_diversification":
        # Average asset volatility per unit of portfolio volatility.
        weights = _max_ratio(np.sqrt(np.diag(cov)), cov, max_weight)
    elif strategy == "hrp":
        weights = _apply_cap(_hrp(cov), max_weight)
    elif strategy == "min_cvar":
        if est.scenarios is None:
            raise ValueError("min_cvar needs the daily returns.")
        weights = _min_cvar(est.scenarios, max_weight)
    elif strategy == "blend":
        # Averaging the methods evens out the errors each one makes.
        parts = []
        for name in STRATEGIES:
            if name in ("blend", "equal_weight"):
                continue
            try:
                parts.append(optimize(est, name, rf, max_weight))
            except ValueError:
                if name != "max_sharpe":
                    raise
        weights = np.mean(parts, axis=0)
    elif strategy == "risk_parity":
        # Every asset contributes the same share of total variance.
        def unequal_risk(w):
            total = w @ cov @ w
            share = w * (cov @ w) / total
            gap = share - 1 / n
            jac = (np.diag(cov @ w) + w[:, None] * cov) / total
            jac -= np.outer(share, 2 * cov @ w / total)
            return n * gap @ gap, 2 * n * jac.T @ gap

        weights = _solve(unequal_risk, n, max_weight)
    else:
        raise ValueError(f"Unknown strategy: {strategy}. Choose from {', '.join(STRATEGIES)}.")
    return pd.Series(weights, index=est.mu.index, name=strategy)


def efficient_frontier(est: Estimates, max_weight: float = 1.0, points: int = 40) -> pd.DataFrame:
    """Lowest possible volatility for a range of target returns."""
    mu, cov = est.mu.to_numpy(), est.cov.to_numpy()
    lowest = _solve(_variance_objective(cov), len(mu), max_weight) @ mu
    # Highest reachable return: fill the best assets up to the cap.
    left, highest = 1.0, 0.0
    for value in np.sort(mu)[::-1]:
        size = min(max_weight, left)
        highest += size * value
        left -= size
    rows = []
    for target in np.linspace(lowest, highest - 1e-6, points):
        constraint = {"type": "eq", "fun": lambda w, t=target: w @ mu - t, "jac": lambda w: mu}
        w = _solve(_variance_objective(cov), len(mu), max_weight, [constraint])
        rows.append((np.sqrt(w @ cov @ w), w @ mu))
    return pd.DataFrame(rows, columns=["volatility", "return"])
