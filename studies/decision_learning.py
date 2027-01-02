"""Does it help to train on decisions (SPO) instead of forecast error (two-stage)?

How hard each method is pulled towards "all stocks are alike" is chosen on US stocks up to 2010, by the
best Sharpe ratio after costs. The choice is then locked and tested on data not used for it.

    python studies/decision_learning.py
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).parent.parent), str(Path(__file__).parent)]

from compare_methods import FUNDS, LOOKBACK, MAX_WEIGHT, OSLO, REBALANCE, RF, SPLIT, show, table

from portfolio_optimizer import decision
from portfolio_optimizer.backtest import walk_forward
from portfolio_optimizer.data import load_csv, load_demo, load_yahoo, to_returns
from portfolio_optimizer.metrics import realized_metrics, sharpe_difference

GRID = {"spo": (0.03, 0.1, 0.3, 1.0), "two_stage": (0.1, 1.0, 10.0, 100.0)}
NAMES = {"spo": "SPO", "two_stage": "Two-stage", "min_volatility": "Minimum risk",
         "equal_weight": "Equal weight"}


def trial(job) -> dict:
    returns, method, penalty = job
    learner = decision.Learner(returns, MAX_WEIGHT, {method: penalty})
    test = walk_forward(returns, LOOKBACK, REBALANCE, RF, MAX_WEIGHT, strategies=(method,),
                        learner=learner)
    return {"method": method, "penalty": penalty, **realized_metrics(test.returns[method], RF)}


def final(job):
    returns, penalty, start = job
    learner = decision.Learner(returns, MAX_WEIGHT, penalty)
    test = walk_forward(returns, LOOKBACK, REBALANCE, RF, MAX_WEIGHT, strategies=tuple(NAMES),
                        learner=learner)
    log = [entry for entry in learner.log if entry["day"] >= test.since(start).returns.index[0]]
    return test.since(start), decision.quality(log)


def simulated(job) -> dict:
    """Invented stocks where the features do matter, but not always in a straight line.

    The true return is a power of a straight-line signal, so power 1 is what the models assume.
    """
    power, seed = job
    rng = np.random.default_rng(seed)
    stocks, seen, unseen = 10, 150, 1000
    loadings = rng.uniform(0.005, 0.02, stocks)
    cov = np.outer(loadings, loadings) * 252 + np.diag(rng.uniform(0.15, 0.4, stocks) ** 2)
    x = rng.normal(size=(seen + unseen, stocks, len(decision.FEATURES)))
    signal = x @ np.array([1.0, -0.5, 0.5, 0.25]) / 1.25
    mu = signal**power
    mu = 0.3 * (mu - mu.mean(axis=1, keepdims=True)) / mu.std()
    y = mu + rng.multivariate_normal(np.zeros(stocks), cov, seen + unseen) * 2  # quarters, annualized
    days = np.arange(seen + unseen)
    samples = decision.Samples(days, x, np.broadcast_to(cov, (len(x), stocks, stocks)), y)
    row = {"power": power}
    for method in decision.METHODS:
        theta = decision.fit(samples, seen - 1 + decision.HORIZON, method, MAX_WEIGHT, 0.001)
        chosen = decision.best_weights(x[seen:] @ theta, samples.cov[seen:], MAX_WEIGHT)
        row[method] = decision.regret(chosen, mu[seen:], samples.cov[seen:], MAX_WEIGHT).mean()
    flat = decision.best_weights(0 * mu[seen:], samples.cov[seen:], MAX_WEIGHT)
    row["nothing"] = decision.regret(flat, mu[seen:], samples.cov[seen:], MAX_WEIGHT).mean()
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--end", default="2026-12-31")
    parser.add_argument("--oslo-csv", help="use saved prices instead of Yahoo Finance")
    parser.add_argument("--funds-csv", help="use saved prices instead of Yahoo Finance")
    args = parser.parse_args()
    us = to_returns(load_demo())
    oslo = to_returns(load_csv(args.oslo_csv) if args.oslo_csv
                      else load_yahoo(OSLO, "2007-06-01", args.end))
    funds = to_returns(load_csv(args.funds_csv) if args.funds_csv
                       else load_yahoo(FUNDS, "2006-03-01", args.end))
    development = us.loc[: pd.Timestamp(SPLIT) - pd.Timedelta(days=1)]
    markets = {"US stocks": (us, SPLIT), "Oslo Børs": (oslo, oslo.index[0]),
               "Exchange-traded funds": (funds, funds.index[0])}
    with ProcessPoolExecutor(4) as pool:
        trials = pd.DataFrame(pool.map(trial, [(development, m, p) for m, g in GRID.items() for p in g]))
        best = trials.loc[trials.groupby("method")["sharpe"].idxmax()].set_index("method")["penalty"]
        tests = list(pool.map(final, [(r, best.to_dict(), s) for r, s in markets.values()]))
        invented = pd.DataFrame(pool.map(simulated, [(p, s) for p in (1, 3, 5) for s in range(20)]))
    print(trials.round(3).to_string(), best.to_dict())

    out = Path(__file__).parent
    trials.round(4).to_csv(out / "decision_development.csv", index=False)
    parts = [
        "# Does it help to train on decisions?",
        "**Two-stage** learns to forecast returns with the smallest possible error, and then builds a "
        "portfolio. **SPO** (Smart Predict-then-Optimize) uses the same features and the same linear "
        "model, but is trained on how good the portfolio becomes. The only thing tuned is how hard each "
        "model is held back, and that was chosen on US stocks up to 2010: "
        f"{best['spo']:g} for SPO and {best['two_stage']:g} for two-stage. Everything below is tested on data that was "
        "not used for the choice, after a trading cost of 0.10%.",
    ]
    gaps = [sharpe_difference(t.returns, other, RF).loc["spo"]
            for t, _ in tests for other in ("two_stage", "equal_weight")]
    wins, losses = sum(g["low"] > 0 for g in gaps), sum(g["high"] < 0 for g in gaps)
    parts += [
        f"**Result:** SPO is compared with two-stage and equal weight in three markets, six comparisons. It is "
        f"certainly better in {wins} and certainly worse in {losses}. The rest are not certain."
        + (" Two-stage was held back so hard that it is almost the same as Minimum risk: on its own, least "
           "squares found nothing worth betting on." if best["two_stage"] >= 10 else "")]
    for (name, _), (test, quality) in zip(markets.items(), tests):
        realized = test.summary(RF)
        equal = sharpe_difference(test.returns, "equal_weight", RF)
        stage = sharpe_difference(test.returns, "two_stage", RF).loc["spo"]
        regimes = decision.by_regime(test.returns)
        parts += [
            f"## {name}",
            f"{test.returns.index[0]:%Y-%m-%d} – {test.returns.index[-1]:%Y-%m-%d}",
            table(["Method", "Sharpe", "Difference from equal weight (95%)", "Annual return", "Volatility",
                   "Average return on the worst 5% of days", "Largest fall", "Turnover per year"],
                  [[NAMES[s], show(r["sharpe"]), "–" if s == "equal_weight" else
                    f"{show(equal.loc[s, 'difference'])} ({show(equal.loc[s, 'low'])} to {show(equal.loc[s, 'high'])})",
                    show(r["annual_return"], 1, True), show(r["volatility"], 1, True),
                    show(r["cvar"], 1, True), show(r["max_drawdown"], 1, True),
                    show(r["turnover"], 0, True)] for s, r in realized.iterrows()]),
            f"SPO against two-stage: a difference in Sharpe ratio of {show(stage['difference'])} "
            f"({show(stage['low'])} to {show(stage['high'])}).",
            table(["Per unseen quarter", "Decision loss", "Forecast error", "Return ranking"],
                  [[NAMES[m], show(q["regret"], 2, True), show(q["error"], 1, True), show(q["ranking"])]
                   for m, q in quality.iterrows()]),
            table(["Average return per quarter", "Quarters", *NAMES.values()],
                  [[regime, str(int(r["quarters"])), *[show(r[s], 1, True) for s in NAMES]]
                   for regime, r in regimes.iterrows()]),
        ]
    mean = invented.groupby("power").mean()
    better = (invented["spo"] < invented["two_stage"]).groupby(invented["power"]).mean()
    parts += [
        "## Does the method work at all?",
        "A check on invented stocks, where the features do explain returns. 20 draws of each kind, "
        "150 quarters to learn from and 1,000 to test on.",
        table(["True pattern", "Decision loss, SPO", "Two-stage", "No forecast", "SPO best in"],
              [[{1: "Straight line, as the models assume", 3: "Curved (third power)",
                 5: "Very curved (fifth power)"}[p], show(r["spo"], 2, True), show(r["two_stage"], 2, True),
                show(r["nothing"], 2, True), show(better[p], 0, True)] for p, r in mean.iterrows()]),
    ]
    parts += [
        "## How to read the tables",
        "- **Decision loss** is how much worse the portfolio did than the best one in hindsight, after a "
        "charge for risk. This is what SPO tries to make small. Two-stage tries to make the forecast error small.\n"
        "- **Return ranking** is the correlation between the forecast and the actual order. 0 is guessing.\n"
        "- **Rising and falling** quarters are those when equal weight moved more than 5%. They are sorted "
        "after the fact.\n"
        "- If an interval contains zero, the difference is not certain.\n"
        "- The stocks are companies that exist today, so the returns are too high.\n\n"
        "Method: Elmachtoub and Grigas, *Smart \"Predict, then Optimize\"*, Management Science, 2022.",
    ]
    (out / "decision.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
