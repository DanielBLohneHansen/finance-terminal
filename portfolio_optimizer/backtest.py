"""Walk-forward backtest: weights only ever use data from before they are held."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .decision import METHODS, Learner
from .metrics import realized_metrics
from .optimize import STRATEGIES, TRADING_DAYS, estimate, optimize


@dataclass(frozen=True)
class Backtest:
    """Out-of-sample daily returns, and the trading and concentration behind them."""

    returns: pd.DataFrame  # one column per strategy
    turnover: pd.DataFrame  # value bought plus sold at each rebalance
    spread: pd.DataFrame  # effective holdings as a share of all assets, per rebalance

    def since(self, date) -> Backtest:
        """The same backtest from a later date."""
        return Backtest(self.returns.loc[date:], self.turnover.loc[date:], self.spread.loc[date:])

    def summary(self, rf: float) -> pd.DataFrame:
        """Key figures per strategy."""
        years = len(self.returns) / TRADING_DAYS
        rows = {}
        for s in self.returns:
            rows[s] = realized_metrics(self.returns[s], rf)
            # The first purchase is the same for everyone and is left out.
            rows[s]["turnover"] = float(self.turnover[s].iloc[1:].sum() / 2 / years)
            rows[s]["spread"] = float(self.spread[s].mean())
        return pd.DataFrame(rows).T


def walk_forward(
    returns: pd.DataFrame,
    lookback: int = 756,
    rebalance: int = 63,
    rf: float = 0.02,
    max_weight: float = 1.0,
    shrinkage: float = 0.5,
    cost_bps: float = 10.0,
    strategies: tuple[str, ...] = STRATEGIES,
    return_model: str = "momentum",
    risk_model: str = "ewma",
    learner: Learner | None = None,
) -> Backtest:
    """Test strategies on data they have not seen, after trading costs.

    Every `rebalance` days the weights are re-estimated from the previous
    `lookback` days. Between rebalances the weights drift with the market.
    `cost_bps` is charged on each unit of value bought or sold.
    The methods that learn, see decision.py, use all the history before each date.
    """
    if len(returns) <= lookback:
        raise ValueError(f"The backtest needs more than {lookback} days of returns.")
    if learner is None and set(strategies) & set(METHODS):
        learner = Learner(returns, max_weight)
    current = {s: pd.Series(0.0, index=returns.columns) for s in strategies}
    chunks, turnover, spread = [], {}, {}
    for start in range(lookback, len(returns), rebalance):
        est = estimate(returns.iloc[start - lookback : start], shrinkage, return_model, risk_model)
        held = returns.iloc[start : start + rebalance]
        date = held.index[0]
        block, turnover[date], spread[date] = {}, {}, {}
        for s in strategies:
            try:
                target = (learner.weights(start, s) if s in METHODS
                          else optimize(est, s, rf, max_weight))
            except ValueError:
                if s != "max_sharpe":
                    raise
                # No asset beats the risk-free rate: take the lowest risk instead.
                target = optimize(est, "min_volatility", rf, max_weight)
            traded = float((target - current[s]).abs().sum())
            values = (1 + held).cumprod() * target
            total = values.sum(axis=1)
            daily = total / total.shift(1, fill_value=1.0) - 1
            daily.iloc[0] = (1 + daily.iloc[0]) * (1 - traded * cost_bps / 10_000) - 1
            block[s] = daily
            turnover[date][s] = traded
            spread[date][s] = float(1 / (target**2).sum()) / len(target)
            current[s] = values.iloc[-1] / total.iloc[-1]
        chunks.append(pd.DataFrame(block))
    return Backtest(pd.concat(chunks), pd.DataFrame(turnover).T, pd.DataFrame(spread).T)
