"""Smart Predict-then-Optimize: train the return model on decisions, not on forecast error.

Both methods here use the same features, the same linear model and the same portfolio problem:

    maximize  w'mu - (RISK_AVERSION / 2) w'Cov w   with  sum(w) = 1  and  0 <= w <= cap

- `two_stage` first fits mu by least squares (ridge), and then solves the problem.
- `spo` fits mu with the SPO+ loss of Elmachtoub and Grigas (2022). It is a convex upper bound on the
  regret: how much worse the chosen portfolio did than the best one in hindsight.

The bound also holds with the known risk term added to the linear cost, and the gradient keeps its
simple form: two times the gap between the best portfolio and the one for the shifted forecast.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .optimize import TRADING_DAYS, _covariance, _solve

METHODS = ("spo", "two_stage")
FEATURES = {
    "momentum": "Return the last year, without the latest month",
    "month": "Return the last month",
    "volatility": "Volatility",
    "below_high": "Fall from the highest price in a year",
}
RISK_AVERSION = 5.0  # fixed in advance, not tuned
# Pull towards "all stocks are alike". Chosen in studies/decision_learning.py on US stocks before 2010.
PENALTY = {"spo": 0.03, "two_stage": 100.0}
HORIZON = 63        # days a portfolio is held, and that the models learn from
STEP = 21           # days between the training examples
WARMUP = 252        # days needed for the features
COV_WINDOW = 756


@dataclass(frozen=True)
class Samples:
    """Training examples: what was known on a day, and what happened in the next quarter."""

    day: np.ndarray       # position of the first day that is not known
    x: np.ndarray         # (examples, stocks, features), standardized across the stocks
    cov: np.ndarray       # (examples, stocks, stocks), annual
    y: np.ndarray         # (examples, stocks), annual return over the average. NaN if not finished


def features(past: pd.DataFrame, cov: np.ndarray) -> np.ndarray:
    """Features per stock, each with mean 0 and spread 1 across the stocks."""
    year = past.to_numpy()[-WARMUP:]
    growth = np.cumprod(1 + year, axis=0)
    raw = np.column_stack([
        growth[-22] - 1, growth[-1] / growth[-22] - 1, np.sqrt(np.diag(cov)),
        growth[-1] / np.maximum(growth.max(axis=0), 1) - 1])
    spread = raw.std(axis=0)
    return np.clip((raw - raw.mean(axis=0)) / np.where(spread > 0, spread, 1), -3, 3)


def example(returns: pd.DataFrame, day: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    past = returns.iloc[max(0, day - COV_WINDOW):day]
    cov = _covariance(past, "ewma")
    ahead = returns.iloc[day:day + HORIZON].to_numpy()
    if len(ahead) < HORIZON:
        gain = np.full(returns.shape[1], np.nan)
    else:
        gain = (np.prod(1 + ahead, axis=0) - 1) * TRADING_DAYS / HORIZON
    return features(past, cov), cov, gain - gain.mean()


def build_samples(returns: pd.DataFrame) -> Samples:
    days = np.arange(WARMUP, len(returns) - HORIZON + 1, STEP)
    parts = [example(returns, d) for d in days]
    return Samples(days, *(np.array(p) for p in zip(*parts)))


def project(v: np.ndarray, cap: float) -> np.ndarray:
    """Nearest point with 0 <= w <= cap and sum 1, for each row of v."""
    edges = np.sort(np.concatenate([v, v - cap], axis=1), axis=1)  # where the sum changes slope
    total = np.clip(v[:, None, :] - edges[:, :, None], 0, cap).sum(axis=2)  # falls along the edges
    last = np.clip((total >= 1).sum(axis=1) - 1, 0, edges.shape[1] - 2)
    rows = np.arange(len(v))
    left, right = edges[rows, last], edges[rows, last + 1]
    a, b = total[rows, last], total[rows, last + 1]
    shift = left + np.where(a > b, (a - 1) / np.where(a > b, a - b, 1), 0) * (right - left)
    return np.clip(v - shift[:, None], 0, cap)


def best_weights(mu: np.ndarray, cov: np.ndarray, cap: float, start: np.ndarray | None = None,
                 steps: int = 300, tolerance: float = 1e-7) -> np.ndarray:
    """Solve the portfolio problem for many examples at once (accelerated projected gradient)."""
    size = 1 / (RISK_AVERSION * np.linalg.eigvalsh(cov)[:, -1])[:, None]
    w = project(np.zeros_like(mu), cap) if start is None else start
    ahead, t = w, 1.0
    for _ in range(steps):
        slope = mu - RISK_AVERSION * np.einsum("kij,kj->ki", cov, ahead)
        new = project(ahead + size * slope, cap)
        following = (1 + np.sqrt(1 + 4 * t * t)) / 2
        ahead = new + (t - 1) / following * (new - w)
        moved = np.abs(new - w).max()
        w, t = new, following
        if moved < tolerance:
            break
    return w


def utility(w: np.ndarray, mu: np.ndarray, cov: np.ndarray) -> np.ndarray:
    return (w * mu).sum(axis=1) - RISK_AVERSION / 2 * np.einsum("ki,kij,kj->k", w, cov, w)


def regret(w: np.ndarray, y: np.ndarray, cov: np.ndarray, cap: float) -> np.ndarray:
    """How much worse the portfolios did than the best possible in hindsight."""
    return utility(best_weights(y, cov, cap), y, cov) - utility(w, y, cov)


def _spo_loss(x, cov, y, cap, penalty):
    """The SPO+ loss and its gradient as a function of the coefficients."""
    best = best_weights(y, cov, cap)
    state = {"w": best}

    def loss(theta):
        guess = x @ theta
        shifted = 2 * guess - y
        state["w"] = w = best_weights(shifted, cov, cap, state["w"])
        value = utility(w, shifted, cov) - 2 * utility(best, guess, cov) + utility(best, y, cov)
        slope = 2 * np.einsum("ki,kif->f", w - best, x) / len(x)
        return value.mean() + penalty / 2 * theta @ theta, slope + penalty * theta

    return loss


def fit(samples: Samples, before: int, method: str, cap: float, penalty: float | None = None,
        start: np.ndarray | None = None) -> np.ndarray:
    """Coefficients learned only from quarters that were over before the position `before`."""
    known = samples.day + HORIZON <= before
    if known.sum() < 6:
        return np.zeros(len(FEATURES))
    x, cov, y = samples.x[known], samples.cov[known], samples.y[known]
    penalty = PENALTY[method] if penalty is None else penalty
    if method == "two_stage":
        flat = x.reshape(-1, x.shape[2])
        return np.linalg.solve(flat.T @ flat / len(flat) + penalty * np.eye(flat.shape[1]),
                               flat.T @ y.ravel() / len(flat))
    if method != "spo":
        raise ValueError(f"Unknown method: {method}. Choose from {', '.join(METHODS)}.")
    begin = np.zeros(x.shape[2]) if start is None else start
    return minimize(_spo_loss(x, cov, y, cap, penalty), begin, jac=True, method="L-BFGS-B",
                    options={"maxiter": 60, "ftol": 1e-7}).x


def decide(returns: pd.DataFrame, theta: np.ndarray, cap: float) -> pd.Series:
    """The portfolio to hold after the last day in `returns`."""
    x, cov, _ = example(returns, len(returns))
    mu = x @ theta
    weights = _solve(lambda w: (RISK_AVERSION / 2 * w @ cov @ w - w @ mu,
                                RISK_AVERSION * cov @ w - mu), len(mu), cap)
    return pd.Series(weights, index=returns.columns)


class Learner:
    """Refits at every rebalance, and starts from the previous coefficients to save time."""

    def __init__(self, returns: pd.DataFrame, cap: float, penalty: dict[str, float] | None = None):
        self.returns, self.cap, self.penalty = returns, cap, penalty or PENALTY
        self.samples = build_samples(returns)
        self.theta: dict[str, np.ndarray] = {}
        self.log: list[dict] = []  # what was chosen, and how it went

    def weights(self, day: int, method: str) -> pd.Series:
        self.theta[method] = fit(self.samples, day, method, self.cap, self.penalty[method],
                                 self.theta.get(method))
        chosen = decide(self.returns.iloc[:day], self.theta[method], self.cap)
        if day + HORIZON <= len(self.returns):
            x, cov, y = example(self.returns, day)
            guess = x @ self.theta[method]
            self.log.append({
                "day": self.returns.index[day], "method": method,
                "regret": float(regret(chosen.to_numpy()[None], y[None], cov[None], self.cap)[0])
                * HORIZON / TRADING_DAYS,
                "error": float(np.sqrt(((guess - y) ** 2).mean())) * HORIZON / TRADING_DAYS,
                "ranking": float(pd.Series(guess).corr(pd.Series(y), method="spearman"))
                if np.ptp(guess) > 0 else 0.0})
        return chosen


def by_regime(returns: pd.DataFrame, benchmark: str = "equal_weight", limit: float = 0.05) -> pd.DataFrame:
    """Average return per quarter when the benchmark rose, fell or stood still.

    The quarters are sorted after the fact. Nobody knows the regime in advance.
    """
    block = np.arange(len(returns)) // HORIZON
    quarters = (1 + returns).groupby(block).prod() - 1
    market = quarters[benchmark]
    regime = np.select([market > limit, market < -limit], ["Rising", "Falling"], "Sideways")
    table = quarters.groupby(regime).mean()
    table.insert(0, "quarters", pd.Series(regime).value_counts())
    return table.reindex([r for r in ("Rising", "Sideways", "Falling") if r in table.index])


def quality(log: list[dict]) -> pd.DataFrame:
    """Per method: the average regret, forecast error and ranking in the unseen quarters."""
    return pd.DataFrame(log).groupby("method")[["regret", "error", "ranking"]].mean()
