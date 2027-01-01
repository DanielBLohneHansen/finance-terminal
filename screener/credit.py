"""Credit risk: Altman Z-score, the Merton model and the Piotroski F-score."""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

from .models import Company, describe

SAFE, GREY, DISTRESS = "Safe", "Grey zone", "Distress"

REQUIRED = (
    "total_assets", "current_assets", "current_liabilities",
    "total_liabilities", "retained_earnings", "ebit",
)

# (weights for X1..X5, lower limit, upper limit)
MODELS = {
    # Altman (1968): listed manufacturers.
    "Z": ((1.2, 1.4, 3.3, 0.6, 1.0), 1.81, 2.99),
    # Altman (1995): also services. Leaves out sales/assets, which varies by industry.
    'Z"': ((6.56, 3.26, 6.72, 1.05, 0.0), 1.10, 2.60),
}

LABELS = (
    "Working capital / assets",
    "Retained earnings / assets",
    "EBIT / assets",
    "Equity / liabilities",
    "Sales / assets",
)



@dataclass(frozen=True)
class ZScore:
    model: str
    score: float
    zone: str
    lower: float
    upper: float
    components: tuple[tuple[str, float, float], ...]  # (name, ratio, contribution)


def altman_z(company: Company, model: str = "Z") -> ZScore:
    """Z uses the market value of equity, Z" uses book equity."""
    if company.is_financial:
        raise ValueError("Altman Z does not suit banks and other financial companies")
    weights, lower, upper = MODELS[model]
    equity_field = company.market_cap if model == "Z" else company.equity
    missing = company.missing(*REQUIRED)
    if equity_field is None:
        missing.append("market_cap" if model == "Z" else "equity")
    if model == "Z" and company.revenue is None:
        missing.append("revenue")
    if missing:
        raise ValueError(f"{company.name} lacks data: {describe(missing)}")
    if company.total_assets <= 0 or company.total_liabilities <= 0:
        raise ValueError(f"{company.name} has an invalid balance sheet")

    assets = company.total_assets
    ratios = (
        (company.current_assets - company.current_liabilities) / assets,
        company.retained_earnings / assets,
        company.ebit / assets,
        equity_field / company.total_liabilities,
        (company.revenue or 0.0) / assets,
    )
    components = tuple(
        (label, x, w * x) for label, x, w in zip(LABELS, ratios, weights) if w
    )
    score = sum(c[2] for c in components)
    zone = SAFE if score > upper else DISTRESS if score < lower else GREY
    return ZScore(model, score, zone, lower, upper, components)


@dataclass(frozen=True)
class MertonResult:
    asset_value: float
    asset_volatility: float
    default_point: float          # short-term debt plus half of the long-term debt
    distance_to_default: float    # number of standard deviations to the default point
    default_probability: float    # within one year, risk neutral


def merton(company: Company, risk_free: float = 0.04, years: float = 1.0) -> MertonResult:
    """Merton (1974): equity is a call option on the assets.

    The value and volatility of the assets are found by solving the option equations
    iteratively. The model uses interest-bearing debt, so it does not suit banks.
    """
    if company.is_financial:
        raise ValueError("The Merton model does not suit banks and other financial companies")
    if missing := company.missing("market_cap", "volatility", "debt"):
        raise ValueError(f"{company.name} lacks data: {describe(missing)}")
    equity, sigma_equity = company.market_cap, company.volatility
    short = min(company.current_debt or 0.0, company.debt)
    barrier = short + 0.5 * (company.debt - short)
    if barrier <= 0:
        raise ValueError(f"{company.name} has no interest-bearing debt")
    if equity <= 0 or sigma_equity <= 0:
        raise ValueError(f"{company.name} has an invalid price or volatility")

    normal = NormalDist()
    discounted = barrier * math.exp(-risk_free * years)
    root = math.sqrt(years)
    assets, sigma = equity + barrier, sigma_equity * equity / (equity + barrier)
    for _ in range(500):
        d1 = (math.log(assets / barrier) + (risk_free + sigma**2 / 2) * years) / (sigma * root)
        # Black-Scholes rewritten: A = (E + D·N(d2)) / N(d1), and σA = σE·E / (A·N(d1))
        weight = max(normal.cdf(d1), 1e-12)
        updated = (equity + discounted * normal.cdf(d1 - sigma * root)) / weight
        new_sigma = sigma_equity * equity / (updated * weight)
        done = abs(updated - assets) < 1e-9 * assets and abs(new_sigma - sigma) < 1e-10
        assets, sigma = updated, new_sigma
        if done:
            break
    distance = (math.log(assets / barrier) + (risk_free - sigma**2 / 2) * years) / (sigma * root)
    return MertonResult(assets, sigma, barrier, distance, normal.cdf(-distance))


def piotroski(company: Company) -> list[tuple[str, bool | None]]:
    """Piotroski (2000): nine yes/no tests of profitability, solvency and operations.

    None means the test lacks data. The F-score is the number passed.
    """
    if company.is_financial:
        raise ValueError("The F-score does not suit banks and other financial companies")
    if len(company.annual) < 2:
        raise ValueError(f"{company.name} lacks two fiscal years")
    now, before = company.annual[:2]

    def div(a: float | None, b: float | None) -> float | None:
        return None if a is None or not b else a / b

    def higher(a: float | None, b: float | None) -> bool | None:
        return None if a is None or b is None else a > b

    roa, roa_before = (div(y.net_income, y.total_assets) for y in (now, before))
    cash = div(now.operating_cash_flow, now.total_assets)
    leverage, leverage_before = (div(y.long_term_debt, y.total_assets) for y in (now, before))
    liquidity, liquidity_before = (
        div(y.current_assets, y.current_liabilities) for y in (now, before))
    diluted = higher(now.shares, None if before.shares is None else before.shares * 1.005)
    return [
        ("Positive net income", higher(roa, 0.0)),
        ("Positive operating cash flow", higher(cash, 0.0)),
        ("Better return on assets", higher(roa, roa_before)),
        ("Cash flow above net income", higher(cash, roa)),
        ("Lower share of debt", higher(leverage_before, leverage)),
        ("Better current ratio", higher(liquidity, liquidity_before)),
        ("No new share capital", None if diluted is None else not diluted),
        ("Higher gross margin", higher(div(now.gross_profit, now.revenue),
                                       div(before.gross_profit, before.revenue))),
        ("Higher asset turnover", higher(div(now.revenue, now.total_assets),
                                       div(before.revenue, before.total_assets))),
    ]


def f_score(company: Company) -> tuple[int, int]:
    """Number of tests passed and number of tests with data."""
    results = [passed for _, passed in piotroski(company) if passed is not None]
    return sum(results), len(results)
