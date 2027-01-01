"""Total score from 0 to 100 for a company or an acquisition target.

Everything that drives the score is in WEIGHTS and SCALES. Each scale has two anchors: the
value that gives 0 points and the value that gives 100, linear in between. The anchors are
professional judgement, not estimated on past acquisitions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .credit import altman_z, f_score, merton
from .models import Company

WEIGHTS = {
    "Credit": 25,
    "Valuation": 20,
    "EPS effect": 20,
    "Profitability": 15,
    "Growth": 10,
    "News": 10,
}

# (category, measure): (0 points, 100 points)
SCALES = {
    ("Credit", 'Altman Z"'): (1.1, 5.0),
    ("Credit", "Distance to default"): (1.0, 6.0),
    ("Credit", "Net debt/EBITDA"): (4.0, 0.0),
    ("Credit", "Interest coverage"): (1.5, 10.0),
    ("Valuation", "EV/EBITDA"): (16.0, 4.0),
    ("Valuation", "P/E"): (30.0, 8.0),
    ("EPS effect", "EPS change"): (-0.10, 0.10),
    ("Profitability", "ROIC"): (0.02, 0.18),
    ("Profitability", "EBIT margin"): (0.0, 0.25),
    ("Profitability", "F-score"): (2.0, 8.0),
    ("Growth", "Revenue growth"): (-0.10, 0.20),
    ("Growth", "Expected earnings growth"): (-0.20, 0.30),
    ("News", "News balance"): (-3.0, 3.0),
}


@dataclass(frozen=True)
class Score:
    total: float | None
    categories: dict[str, float | None]
    details: tuple[tuple[str, str, float | None, float | None], ...]  # category, measure, value, points
    coverage: float            # share of the weight that has data


def points(value: float, zero: float, full: float) -> float:
    return min(100.0, max(0.0, (value - zero) / (full - zero) * 100))


def _attempt(calculate):
    """Measures that do not suit the company are left out, not counted as zero."""
    try:
        return calculate()
    except ValueError:
        return None


def measures(
    company: Company, accretion: float | None = None, news_balance: float | None = None
) -> dict[tuple[str, str], float | None]:
    z = _attempt(lambda: altman_z(company, 'Z"').score)
    distance = _attempt(lambda: merton(company).distance_to_default)
    f = _attempt(lambda: f_score(company))
    growth = None
    if company.net_income_this_year and company.net_income_next_year \
            and company.net_income_this_year > 0:
        growth = company.net_income_next_year / company.net_income_this_year - 1

    def losses_as_worst(multiple: float | None, base: float | None) -> float | None:
        # With a loss there is no multiple. The valuation is then poor, not unknown.
        return math.inf if multiple is None and base is not None and base <= 0 else multiple

    return {
        ("Credit", 'Altman Z"'): z,
        ("Credit", "Distance to default"): distance,
        ("Credit", "Net debt/EBITDA"): None if company.is_financial
        else losses_as_worst(company.net_debt_ebitda, company.ebitda),
        ("Credit", "Interest coverage"): None if company.is_financial else company.interest_coverage,
        ("Valuation", "EV/EBITDA"): None if company.is_financial
        else losses_as_worst(company.ev_ebitda, company.ebitda),
        ("Valuation", "P/E"): losses_as_worst(company.pe, company.net_income),
        ("EPS effect", "EPS change"): accretion,
        ("Profitability", "ROIC"): None if company.is_financial else company.roic,
        ("Profitability", "EBIT margin"): None if company.is_financial else company.ebit_margin,
        # Scaled up to nine when some of the tests lack data.
        ("Profitability", "F-score"): None if f is None or f[1] < 6 else f[0] / f[1] * 9,
        ("Growth", "Revenue growth"): company.revenue_growth,
        ("Growth", "Expected earnings growth"): growth,
        ("News", "News balance"): news_balance,
    }


def total_score(
    values: dict[tuple[str, str], float | None], weights: dict[str, float] | None = None
) -> Score:
    """Average per category, then a weighted average. Categories without data are left out."""
    weights = WEIGHTS if weights is None else weights
    details = tuple(
        (category, name, values.get((category, name)),
         None if values.get((category, name)) is None
         else points(values[category, name], *scale))
        for (category, name), scale in SCALES.items())
    categories: dict[str, float | None] = {}
    for category in WEIGHTS:
        scored = [p for c, _, _, p in details if c == category and p is not None]
        categories[category] = sum(scored) / len(scored) if scored else None
    used = {c: weights.get(c, 0) for c, p in categories.items() if p is not None}
    available, full = sum(used.values()), sum(weights.values())
    total = (sum(categories[c] * w for c, w in used.items()) / available
             if available > 0 else None)
    return Score(total, categories, details, available / full if full else 0.0)
