"""Portfolio key figures and the per-asset numbers behind the explanation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .optimize import TRADING_DAYS, Estimates


def portfolio_metrics(weights: pd.Series, est: Estimates, rf: float) -> dict[str, float]:
    """Expected return, risk, Sharpe ratio and diversification."""
    vol = float(np.sqrt(weights @ est.cov @ weights))
    ret = float(weights @ est.mu)
    asset_vol = np.sqrt(np.diag(est.cov))
    return {
        "return": ret,
        "volatility": vol,
        "sharpe": (ret - rf) / vol,
        # Weighted average asset risk divided by portfolio risk. 1 = no diversification.
        "diversification_ratio": float(weights @ asset_vol) / vol,
        # Number of equally sized holdings that would be equally concentrated.
        "effective_holdings": float(1 / (weights**2).sum()),
    }


def asset_breakdown(
    weights: pd.Series, est: Estimates, rf: float, max_weight: float = 1.0
) -> pd.DataFrame:
    """Explain each asset's role.

    `required_return` is what the asset must earn to pay for the risk it adds to
    this portfolio: rf + beta to the portfolio * portfolio excess return. In a
    max-Sharpe portfolio, excluded assets fall short of that hurdle.
    """
    marginal = est.cov @ weights
    variance = float(weights @ marginal)
    vol = np.sqrt(np.diag(est.cov))
    beta = marginal / variance
    required = rf + beta * (float(weights @ est.mu) - rf)
    status = np.where(weights < 1e-4, "excluded", "held")
    if max_weight < 1:
        status = np.where(weights > max_weight - 1e-4, "at_cap", status)
    return pd.DataFrame(
        {
            "weight": weights,
            "risk_share": weights * marginal / variance,
            "expected_return": est.mu,
            "volatility": vol,
            "correlation": marginal / (vol * np.sqrt(variance)),
            "required_return": required,
            "return_gap": est.mu - required,
            "status": status,
        }
    ).sort_values(["weight", "return_gap"], ascending=False)


def realized_metrics(returns: pd.Series, rf: float) -> dict[str, float]:
    """Key figures from a realized daily return series."""
    growth = (1 + returns).cumprod()
    peak = growth.cummax().clip(lower=1.0)
    vol = returns.std() * np.sqrt(TRADING_DAYS)
    excess = returns.mean() * TRADING_DAYS - rf
    below = (returns - rf / TRADING_DAYS).clip(upper=0)
    downside = float(np.sqrt((below**2).mean() * TRADING_DAYS))
    tail = np.sort(returns.to_numpy())[: max(1, int(np.ceil(0.05 * len(returns))))]
    return {
        "annual_return": float(growth.iloc[-1] ** (TRADING_DAYS / len(returns)) - 1),
        "volatility": float(vol),
        "sharpe": float(excess / vol),
        # Like Sharpe, but only counts fluctuations on the downside.
        "sortino": float(excess / downside) if downside > 0 else float("nan"),
        # Average return on the worst 5% of days.
        "cvar": float(tail.mean()),
        "max_drawdown": float((growth / peak - 1).min()),
    }


def sharpe_difference(
    returns: pd.DataFrame, benchmark: str, rf: float, draws: int = 5000, block: int = 21,
    seed: int = 0,
) -> pd.DataFrame:
    """How sure is a difference in Sharpe ratio from the benchmark?

    Resamples the history in one-month blocks, which keeps the short-term dependence
    between days, and returns the difference with a 95% interval.
    """
    x = returns.to_numpy() - rf / TRADING_DAYS
    days = len(x)
    blocks = int(np.ceil(days / block))
    wrapped = np.vstack([x, x[: block - 1]])

    def block_sums(values):
        total = np.vstack([np.zeros(values.shape[1]), values.cumsum(axis=0)])
        return total[block:] - total[:-block]

    starts = np.random.default_rng(seed).integers(0, days, (draws, blocks))
    size = blocks * block
    mean = block_sums(wrapped)[starts].sum(axis=1) / size
    square = block_sums(wrapped**2)[starts].sum(axis=1) / size
    sampled = mean / np.sqrt(square - mean**2) * np.sqrt(TRADING_DAYS)
    column = returns.columns.get_loc(benchmark)
    sampled = sampled - sampled[:, [column]]
    actual = x.mean(axis=0) / x.std(axis=0) * np.sqrt(TRADING_DAYS)
    low, high = np.percentile(sampled, [2.5, 97.5], axis=0)
    return pd.DataFrame(
        {"difference": actual - actual[column], "low": low, "high": high}, index=returns.columns
    )
