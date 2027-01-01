"""Do better estimates and newer methods actually help on unseen data?

Estimation models are chosen on US stocks 1993-2009 only. The choice is then locked
and tested on US stocks from 2010, and on two markets never used for the choice.

    python studies/compare_methods.py
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from portfolio_optimizer.backtest import walk_forward
from portfolio_optimizer.data import load_csv, load_demo, load_yahoo, to_returns
from portfolio_optimizer.metrics import realized_metrics, sharpe_difference
from portfolio_optimizer.optimize import RETURN_MODELS, RISK_MODELS, TRADING_DAYS, estimate
from portfolio_optimizer.score import load_score_config, score, win_share

LOOKBACK, REBALANCE, RF, MAX_WEIGHT = 756, 63, 0.02, 0.25
SPLIT = "2010-01-01"
OLD = ("shrunk", "ledoit_wolf")  # the models used before this study
OSLO = [f"{t}.OL" for t in "EQNR DNB TEL ORK MOWI NHY YAR STB TOM SUBC SALM VEI KOG TGS".split()]
FUNDS = "SPY IWM EFA EEM VNQ TLT IEF LQD TIP GLD DBC".split()
NAMES = {
    "max_sharpe": "Max Sharpe", "min_volatility": "Minimum risk",
    "risk_parity": "Risk parity", "max_diversification": "Max diversification",
    "hrp": "Hierarchical risk parity", "min_cvar": "Minimum tail loss", "blend": "Blend of methods",
    "equal_weight": "Equal weight",
}


def accuracy(returns: pd.DataFrame, return_model: str, risk_model: str) -> dict[str, float]:
    """Compare forecasts with what happened in the following quarter."""
    hits, errors = [], []
    for start in range(LOOKBACK, len(returns) - REBALANCE + 1, REBALANCE):
        est = estimate(returns.iloc[start - LOOKBACK : start], 0.5, return_model, risk_model)
        future = returns.iloc[start : start + REBALANCE]
        hits.append(est.mu.corr(future.mean(), method="spearman"))
        predicted = np.sqrt(np.diag(est.cov))
        errors.append(np.abs(predicted / (future.std() * np.sqrt(TRADING_DAYS)) - 1).mean())
    return {"rank_correlation": float(np.mean(hits)), "volatility_error": float(np.mean(errors))}


def try_models(job) -> dict:
    """Backtest one pair of models on the development period."""
    returns, return_model, risk_model = job
    test = walk_forward(
        returns, LOOKBACK, REBALANCE, RF, MAX_WEIGHT, strategies=("max_sharpe", "min_volatility"),
        return_model=return_model, risk_model=risk_model,
    ).returns
    return {
        "return_model": return_model, "risk_model": risk_model,
        "max_sharpe_sharpe": realized_metrics(test["max_sharpe"], RF)["sharpe"],
        "min_volatility_vol": realized_metrics(test["min_volatility"], RF)["volatility"],
        **accuracy(returns, return_model, risk_model),
    }


def full_test(job):
    returns, models = job
    return walk_forward(returns, LOOKBACK, REBALANCE, RF, MAX_WEIGHT,
                        return_model=models[0], risk_model=models[1])


def show(value: float, decimals: int = 2, pct: bool = False) -> str:
    text = f"{value * 100 if pct else value:.{decimals}f}"
    if not text.strip("-0."):
        text = text.lstrip("-")
    return text + ("%" if pct else "")


def table(header: list[str], rows: list[list[str]]) -> str:
    align = ["---"] + ["---:"] * (len(header) - 1)
    return "\n".join("| " + " | ".join(r) + " |" for r in [header, align, *rows])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="studies")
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
    with ProcessPoolExecutor(4) as pool:
        trials = pd.DataFrame(pool.map(
            try_models, [(development, a, b) for a, b in product(RETURN_MODELS, RISK_MODELS)]))
        # Rule fixed in advance: the risk model that gives the calmest min-volatility
        # portfolio, then the return model that gives max Sharpe the best Sharpe ratio.
        risk = trials.groupby("risk_model")["min_volatility_vol"].mean().idxmin()
        same_risk = trials[trials["risk_model"] == risk]
        best = same_risk.loc[same_risk["max_sharpe_sharpe"].idxmax(), "return_model"]
        new = (best, risk)
        # The lookback before 2010 only feeds the first estimate.
        us_later = us.iloc[us.index.searchsorted(pd.Timestamp(SPLIT)) - LOOKBACK :]
        markets = {
            "US stocks": us_later, "Oslo Børs": oslo, "Exchange-traded funds": funds,
        }
        jobs = [(r, m) for r in markets.values() for m in (OLD, new)]
        tests = list(pool.map(full_test, jobs))
        checks = list(pool.map(accuracy, [r for r, _ in jobs], [m[0] for _, m in jobs],
                               [m[1] for _, m in jobs]))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    trials.round(4).to_csv(out / "development.csv", index=False)
    parts = [
        "# Do better methods help?",
        f"The models were chosen on US stocks up to 2010. The choice was `{new[0]}` for returns "
        f"and `{new[1]}` for risk (before: `{OLD[0]}` and `{OLD[1]}`). Everything below is tested "
        "on data that was not used for the choice, after a trading cost of 0.10%.",
    ]
    parts += [
        "## Are the forecasts better?",
        table(
            ["Market", "Volatility error before", "Now", "Return ranking before", "Now"],
            [[name, *[show(checks[2 * i + k]["volatility_error"], 0, True) for k in (0, 1)],
              *[show(checks[2 * i + k]["rank_correlation"]) for k in (0, 1)]]
             for i, name in enumerate(markets)],
        ),
        "Volatility error is the average gap between forecast and actual volatility in the next "
        "quarter. Return ranking is the correlation between the forecast and the actual order: "
        "0 is guessing, 1 is perfect.",
    ]
    rows = []
    for i, (name, returns) in enumerate(markets.items()):
        before, after = tests[2 * i], tests[2 * i + 1]
        old, realized = before.summary(RF), after.summary(RF)
        points = score(realized, load_score_config())
        wins = win_share(points)
        gap = sharpe_difference(after.returns, "equal_weight", RF)
        for s in points.index:
            rows.append({"market": name, "strategy": s, **realized.loc[s], "old_sharpe": old.loc[s, "sharpe"],
                         "old_volatility": old.loc[s, "volatility"],
                         "score": points.loc[s, "total"], "win_share": wins[s], **gap.loc[s]})
        parts += [
            f"## {name}",
            f"{returns.shape[1]} {'funds' if name.endswith('funds') else 'stocks'}, "
            f"{after.returns.index[0]:%Y-%m-%d} – {after.returns.index[-1]:%Y-%m-%d}",
            table(
                ["Strategy", "Score", "Sharpe", "Sharpe before", "Difference from equal weight (95%)",
                 "Annual return", "Volatility", "Largest fall", "Turnover per year"],
                [[NAMES[s], show(points.loc[s, "total"], 0), show(r["sharpe"]), show(old.loc[s, "sharpe"]),
                  "–" if s == "equal_weight" else
                  f"{show(gap.loc[s, 'difference'])} ({show(gap.loc[s, 'low'])} to {show(gap.loc[s, 'high'])})",
                  show(r["annual_return"], 1, True), show(r["volatility"], 1, True),
                  show(r["max_drawdown"], 1, True), show(r["turnover"], 0, True)]
                 for s, r in realized.loc[points.index].iterrows()],
            ),
        ]
    pd.DataFrame(rows).round(4).to_csv(out / "results.csv", index=False)
    parts += [
        "## How to read the tables",
        "- **Difference from equal weight** is the difference in Sharpe ratio. If the interval "
        "contains zero, the difference is not certain.\n"
        "- **Sharpe before** is the same strategy with the old estimates.\n"
        "- The stocks are companies that exist today, so the returns are too high. This applies "
        "less to the funds.",
    ]
    (out / "study.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print(trials.round(3).to_string(), new)


if __name__ == "__main__":
    main()
