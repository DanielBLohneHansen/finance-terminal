"""Total score per strategy. The weights and scales live in score.toml."""

from __future__ import annotations

import tomllib
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd


def load_score_config(path: str | Path | None = None) -> dict[str, dict[str, float]]:
    """Read and check a score file. Without a path, the built-in one is used."""
    source = Path(path) if path else resources.files(__package__).joinpath("score.toml")
    config = tomllib.loads(source.read_text(encoding="utf-8"))
    if not config:
        raise ValueError("The score file is empty.")
    for name, rule in config.items():
        if not isinstance(rule, dict) or set(rule) != {"weight", "zero", "full"}:
            raise ValueError(f"Score measure {name} needs exactly: weight, zero, full.")
        if rule["weight"] < 0 or rule["zero"] == rule["full"]:
            raise ValueError(f"Score measure {name} has an invalid weight or scale.")
    if sum(rule["weight"] for rule in config.values()) <= 0:
        raise ValueError("At least one score weight must be positive.")
    return config


def score(realized: pd.DataFrame, config: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Points (0-100) per measure and the weighted total, best strategy first."""
    unknown = set(config) - set(realized.columns)
    if unknown:
        raise ValueError(
            f"Unknown score measure: {', '.join(sorted(unknown))}. "
            f"Choose from {', '.join(realized.columns)}."
        )
    points = pd.DataFrame(
        {
            name: ((realized[name] - r["zero"]) / (r["full"] - r["zero"])).clip(0, 1) * 100
            for name, r in config.items()
        }
    )
    weights = pd.Series({name: r["weight"] for name, r in config.items()}, dtype=float)
    points["total"] = points @ (weights / weights.sum())
    return points.sort_values("total", ascending=False)


def win_share(points: pd.DataFrame, draws: int = 10_000, seed: int = 0) -> pd.Series:
    """How often each strategy ranks first when the weights are drawn at random.

    A winner that only wins with the chosen weights says more about the weights
    than about the strategy.
    """
    measures = points.drop(columns="total")
    weights = np.random.default_rng(seed).dirichlet(np.ones(measures.shape[1]), draws)
    winners = (weights @ measures.to_numpy().T).argmax(axis=1)
    return pd.Series(np.bincount(winners, minlength=len(points)) / draws, index=points.index)
