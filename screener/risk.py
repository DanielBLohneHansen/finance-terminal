"""Portfolio risk: VaR, Expected Shortfall and Monte Carlo simulation.

Losses are reported as positive shares of the portfolio value.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
import pandas as pd

TRADING_DAYS = 252
EWMA_DECAY = 0.94  # RiskMetrics standard for daily data
T_DF = 5  # degrees of freedom in Student's t, gives fatter tails than the normal distribution


@dataclass(frozen=True)
class RiskEstimate:
    var: float
    es: float


@dataclass(frozen=True)
class Simulation:
    paths: np.ndarray          # (days + 1, simulations), starting value 1
    risk: RiskEstimate

    @property
    def terminal_returns(self) -> np.ndarray:
        return self.paths[-1] - 1


@dataclass(frozen=True)
class Backtest:
    returns: pd.Series
    var: pd.Series
    exceptions: int
    observations: int
    expected: float
    p_value: float                # Kupiec: the right number of breaches?
    independence_p: float | None  # Christoffersen: are the breaches independent?


def normalise(weights: np.ndarray) -> np.ndarray:
    weights = np.asarray(weights, dtype=float)
    if (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("The weights must be positive")
    return weights / weights.sum()


def portfolio_returns(returns: pd.DataFrame, weights: np.ndarray) -> pd.Series:
    return returns @ normalise(weights)


def _tail(returns: np.ndarray, confidence: float) -> RiskEstimate:
    cutoff = np.quantile(returns, 1 - confidence)
    return RiskEstimate(var=float(-cutoff), es=float(-returns[returns <= cutoff].mean()))


def historical_var(returns: pd.Series, confidence: float, horizon: int = 1) -> RiskEstimate:
    """Empirical quantile of daily returns, scaled by the square root of time."""
    daily = _tail(returns.to_numpy(), confidence)
    scale = math.sqrt(horizon)
    return RiskEstimate(daily.var * scale, daily.es * scale)


def parametric_var(returns: pd.Series, confidence: float, horizon: int = 1) -> RiskEstimate:
    """The variance-covariance method with a normal distribution and zero expected return."""
    sigma = float(returns.std(ddof=1)) * math.sqrt(horizon)
    normal = NormalDist()
    z = normal.inv_cdf(confidence)
    return RiskEstimate(var=z * sigma, es=normal.pdf(z) / (1 - confidence) * sigma)


def ewma_volatility(returns: pd.Series, decay: float = EWMA_DECAY) -> pd.Series:
    """Volatility for the next day when recent days count most (RiskMetrics)."""
    return np.sqrt((returns**2).ewm(alpha=1 - decay, adjust=True).mean())


def ewma_var(returns: pd.Series, confidence: float, horizon: int = 1) -> RiskEstimate:
    """Normal VaR with EWMA volatility. Reacts quickly when markets turn rough."""
    sigma = float(ewma_volatility(returns).iloc[-1]) * math.sqrt(horizon)
    normal = NormalDist()
    z = normal.inv_cdf(confidence)
    return RiskEstimate(var=z * sigma, es=normal.pdf(z) / (1 - confidence) * sigma)


def max_drawdown(returns: pd.Series) -> float:
    """Largest fall from peak to trough, as a positive share."""
    value = np.concatenate([[1.0], (1 + returns).cumprod()])
    return float((1 - value / np.maximum.accumulate(value)).max())


def monte_carlo(
    returns: pd.DataFrame,
    weights: np.ndarray,
    confidence: float,
    horizon: int,
    simulations: int = 10_000,
    fat_tails: bool = True,
    use_drift: bool = False,
    seed: int = 42,
) -> Simulation:
    """Simulate correlated price paths for a buy-and-hold portfolio.

    Correlation comes from a Cholesky decomposition of the covariance matrix.
    Student's t is scaled so that the volatility equals the historical one.
    """
    rng = np.random.default_rng(seed)
    w = normalise(weights)
    cov = np.atleast_2d(np.cov(returns.to_numpy(), rowvar=False))
    # A small addition to the diagonal handles (nearly) perfectly correlated stocks.
    chol = np.linalg.cholesky(cov + np.eye(len(w)) * (np.trace(cov) * 1e-10 + 1e-16))
    mean = returns.mean().to_numpy() if use_drift else np.zeros(len(w))

    holdings = np.tile(w, (simulations, 1))
    paths = np.empty((horizon + 1, simulations))
    paths[0] = 1.0
    for day in range(1, horizon + 1):
        shocks = rng.standard_normal((simulations, len(w))) @ chol.T
        if fat_tails:
            chi2 = rng.chisquare(T_DF, size=(simulations, 1))
            shocks *= np.sqrt((T_DF - 2) / chi2)
        holdings *= np.maximum(1 + mean + shocks, 0.0)  # the price cannot go negative
        paths[day] = holdings.sum(axis=1)
    return Simulation(paths=paths, risk=_tail(paths[-1] - 1, confidence))


def risk_contributions(returns: pd.DataFrame, weights: np.ndarray) -> pd.Series:
    """Each stock's share of the portfolio variance. Sums to 1."""
    w = normalise(weights)
    cov = np.atleast_2d(np.cov(returns.to_numpy(), rowvar=False))
    marginal = cov @ w
    return pd.Series(w * marginal / (w @ marginal), index=returns.columns)


def backtest_var(
    returns: pd.Series, confidence: float, window: int = 250, method: str = "historical"
) -> Backtest:
    """Rolling next-day VaR, tested on the number of breaches and whether they cluster."""
    if method == "ewma":
        forecast = NormalDist().inv_cdf(confidence) * ewma_volatility(returns)
        forecast[: window - 1] = np.nan  # same test period as the historical method
    else:
        forecast = -returns.rolling(window).quantile(1 - confidence)
    var = forecast.shift(1)
    valid = var.notna()
    realised, var = returns[valid], var[valid]
    n = len(realised)
    if n == 0:
        raise ValueError(f"Needs more than {window} days of history")
    hits = (realised < -var).to_numpy()
    x = int(hits.sum())
    return Backtest(realised, var, x, n, n * (1 - confidence),
                    kupiec_p(x, n, 1 - confidence), christoffersen_p(hits))


def kupiec_p(exceptions: int, observations: int, expected_rate: float) -> float:
    """p-value for the hypothesis that breaches are as frequent as the model promises."""

    def log_likelihood(rate: float) -> float:
        hits = exceptions * math.log(rate) if exceptions else 0.0
        misses = observations - exceptions
        return hits + (misses * math.log(1 - rate) if misses else 0.0)

    lr = -2 * (log_likelihood(expected_rate) - log_likelihood(exceptions / observations))
    return math.erfc(math.sqrt(max(lr, 0.0) / 2))  # chi-squared with one degree of freedom


def christoffersen_p(hits: np.ndarray) -> float | None:
    """p-value for the hypothesis that one breach does not make another more likely next day.

    None when there are too few breaches to tell.
    """
    hits = np.asarray(hits, dtype=bool)
    before, after = hits[:-1], hits[1:]
    n00, n01 = int((~before & ~after).sum()), int((~before & after).sum())
    n10, n11 = int((before & ~after).sum()), int((before & after).sum())
    if n10 + n11 < 2 or n01 + n11 == 0:
        return None

    def log_likelihood(rate: float, misses: int, breaches: int) -> float:
        total = misses * math.log(1 - rate) if misses else 0.0
        return total + (breaches * math.log(rate) if breaches else 0.0)

    pooled = log_likelihood((n01 + n11) / (n00 + n01 + n10 + n11), n00 + n10, n01 + n11)
    split = (log_likelihood(n01 / (n00 + n01), n00, n01)
             + log_likelihood(n11 / (n10 + n11), n10, n11))
    return math.erfc(math.sqrt(max(2 * (split - pooled), 0.0) / 2))
