"""Bond maths: price, yield to maturity, duration and credit spread.

The price is in per cent of par. The yield compounds as often as the coupon is paid.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Bond:
    coupon: float           # annual, as a share of par
    years: float            # time to maturity
    frequency: int = 1      # coupons per year

    def __post_init__(self):
        if self.years <= 0 or self.frequency < 1 or self.coupon < 0:
            raise ValueError("The bond needs a maturity above zero and a coupon of zero or more")

    def cash_flows(self) -> list[tuple[float, float]]:
        """(time in years, amount). The first coupon falls a whole number of periods from the end."""
        periods = math.ceil(self.years * self.frequency - 1e-9)
        flows = [(self.years - k / self.frequency, 100 * self.coupon / self.frequency)
                 for k in range(periods - 1, -1, -1)]
        last_time, last = flows[-1]
        flows[-1] = (last_time, last + 100)
        return flows

    @property
    def accrued(self) -> float:
        """Interest accrued since the last coupon."""
        first = self.cash_flows()[0][0]
        return 100 * self.coupon / self.frequency * (1 - first * self.frequency)


@dataclass(frozen=True)
class BondFigures:
    clean: float
    dirty: float
    ytm: float
    macaulay: float
    modified: float     # approximate price fall in per cent when the yield rises one percentage point
    convexity: float
    dv01: float         # price change per 100 par when the yield moves one basis point


def dirty_price(bond: Bond, ytm: float) -> float:
    m = bond.frequency
    return sum(c / (1 + ytm / m) ** (t * m) for t, c in bond.cash_flows())


def clean_price(bond: Bond, ytm: float) -> float:
    return dirty_price(bond, ytm) - bond.accrued


def yield_to_maturity(bond: Bond, clean: float) -> float:
    """Yield to maturity. Price falls as the yield rises, so bisection finds the answer."""
    if clean <= 0:
        raise ValueError("The price must be above zero")
    low, high = -0.5, 5.0
    if not clean_price(bond, high) <= clean <= clean_price(bond, low):
        raise ValueError("Found no yield for this price")
    for _ in range(200):
        middle = (low + high) / 2
        if clean_price(bond, middle) > clean:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def figures(bond: Bond, ytm: float) -> BondFigures:
    m, step = bond.frequency, 1 + ytm / bond.frequency
    present = [(t, c / step ** (t * m)) for t, c in bond.cash_flows()]
    dirty = sum(v for _, v in present)
    macaulay = sum(t * v for t, v in present) / dirty
    modified = macaulay / step
    convexity = sum(t * (t + 1 / m) * v for t, v in present) / dirty / step**2
    return BondFigures(dirty - bond.accrued, dirty, ytm, macaulay, modified, convexity,
                       modified * dirty / 10_000)


def implied_default_probability(spread: float, recovery: float = 0.4) -> float:
    """Annual default probability that explains the whole spread.

    The spread also pays for liquidity and risk, so the number is an upper bound.
    """
    if not 0 <= recovery < 1:
        raise ValueError("The recovery rate must be from 0 to below 100%")
    return 1 - math.exp(-max(spread, 0.0) / (1 - recovery))


def holding_return(bond: Bond, ytm: float, shift: float, horizon: float) -> float:
    """Return from holding for `horizon` years when the yield shifts at once.

    Coupons during the period are reinvested at the new yield.
    """
    if horizon >= bond.years:
        raise ValueError("The holding period must be shorter than the maturity")
    new, m = ytm + shift, bond.frequency
    growth = 1 + new / m
    value = sum(c * growth ** ((horizon - t) * m) for t, c in bond.cash_flows())
    return value / dirty_price(bond, ytm) - 1
