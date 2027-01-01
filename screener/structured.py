"""Portfolio credit: tranches with correlated defaults, and collateral calls on sold CDS."""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

_NORMAL = NormalDist()
_GRID = np.linspace(-8, 8, 1601)  # values of the common factor
_WEIGHTS = np.exp(-_GRID**2 / 2)
_WEIGHTS /= _WEIGHTS.sum()
_cdf = np.vectorize(_NORMAL.cdf, otypes=[float])


@dataclass(frozen=True)
class TrancheRisk:
    pool_loss: np.ndarray      # possible losses in the portfolio, share of notional
    probability: np.ndarray    # probability of each loss
    loss_probability: float    # chance that the tranche loses anything
    expected_loss: float       # share of the tranche notional
    wipeout_probability: float

    def fair_premium(self, years: float) -> float:
        """Annual premium that exactly covers the expected loss, without discounting."""
        return self.expected_loss / years


def tranche_loss(pool_loss: np.ndarray, attachment: float, detachment: float) -> np.ndarray:
    """The tranche loss as a share of its own size, for given portfolio losses."""
    return np.clip((pool_loss - attachment) / (detachment - attachment), 0, 1)


def conditional_default_rate(pd: float, correlation: float) -> np.ndarray:
    """Default rate for each value of the common factor (Vasicek)."""
    threshold = _NORMAL.inv_cdf(pd)
    return _cdf((threshold - math.sqrt(correlation) * _GRID) / math.sqrt(1 - correlation))


def tranche_risk(
    pd: float,
    correlation: float,
    attachment: float,
    detachment: float = 1.0,
    names: int = 100,
    loss_given_default: float = 1.0,
) -> TrancheRisk:
    """One-factor model with a Gaussian copula and equally large loans.

    Given the common factor, defaults are independent and their number is binomial.
    The model is computed numerically, without simulation noise.
    """
    if not 0 < pd < 1:
        raise ValueError("The default probability must be between 0 and 100%")
    if not 0 <= correlation < 1:
        raise ValueError("The correlation must be from 0 to below 1")
    if not 0 <= attachment < detachment <= 1:
        raise ValueError("The tranche must start lower than it ends")

    rate = np.clip(conditional_default_rate(pd, correlation), 1e-15, 1 - 1e-15)
    k = np.arange(names + 1)
    log_choose = np.array([
        math.lgamma(names + 1) - math.lgamma(i + 1) - math.lgamma(names - i + 1) for i in k])
    log_pmf = (log_choose + np.outer(np.log(rate), k) + np.outer(np.log1p(-rate), names - k))
    probability = _WEIGHTS @ np.exp(log_pmf)

    pool_loss = k / names * loss_given_default
    loss = tranche_loss(pool_loss, attachment, detachment)
    return TrancheRisk(
        pool_loss=pool_loss,
        probability=probability,
        loss_probability=float(probability[loss > 1e-12].sum()),
        expected_loss=float(probability @ loss),
        wipeout_probability=float(probability[loss > 1 - 1e-12].sum()),
    )


def collateral_call(notional: float, price_fall: float, threshold: float = 0.0) -> float:
    """Collateral a CDS seller must post when the insured security falls in value."""
    return max(0.0, notional * price_fall - threshold)


def breaking_point(notional: float, liquidity: float, threshold: float = 0.0) -> float | None:
    """The price fall at which collateral uses up the liquidity. None if it never happens."""
    if notional <= 0:
        return None
    fall = (liquidity + threshold) / notional
    return fall if fall <= 1 else None
