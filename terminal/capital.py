"""Required return (WACC), beta and DCF with the intermediate steps."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from screener.models import DEFAULT_TAX, Company
from screener.valuation import discounted_cash_flow

MARKET_PREMIUM = 0.05  # median in PwC's survey of the Norwegian market, 2025

# Interest coverage (EBIT / interest expense) -> synthetic rating and spread.
# Damodaran, January 2026, large non-financial companies.
RATINGS = (
    (8.5, "AAA", 0.0040), (6.5, "AA", 0.0055), (5.5, "A+", 0.0070), (4.25, "A", 0.0078),
    (3.0, "A-", 0.0089), (2.5, "BBB", 0.0111), (2.25, "BB+", 0.0138), (2.0, "BB", 0.0184),
    (1.75, "B+", 0.0275), (1.5, "B", 0.0321), (1.25, "B-", 0.0509), (0.8, "CCC", 0.0885),
    (0.65, "CC", 0.1261), (0.2, "C", 0.1600), (-np.inf, "D", 0.1900),
)
UNKNOWN_SPREAD = 0.0111  # as BBB, when the rating cannot be estimated


@dataclass(frozen=True)
class Beta:
    raw: float
    adjusted: float     # Blume: two thirds measured, one third the market average of 1
    r_squared: float
    error: float        # standard error
    weeks: int


@dataclass(frozen=True)
class CapitalCost:
    equity: float
    debt_after_tax: float
    equity_weight: float
    wacc: float


@dataclass(frozen=True)
class Forecast:
    table: pd.DataFrame      # year, cash flow and present value
    terminal: float          # present value of what comes after the forecast period
    net_debt: float
    per_share: float

    @property
    def terminal_share(self) -> float:
        return self.terminal / (self.table["present"].sum() + self.terminal)


def beta(stock: pd.Series, index: pd.Series) -> Beta:
    """Beta from weekly returns. Weekly data reduces noise from thinly traded stocks."""
    weekly = pd.concat([stock, index], axis=1).dropna().resample("W-FRI").last()
    returns = weekly.pct_change().dropna()
    if len(returns) < 52:
        raise ValueError("Needs at least one year of prices to calculate beta")
    y, x = returns.iloc[:, 0].to_numpy(), returns.iloc[:, 1].to_numpy()
    spread = ((x - x.mean()) ** 2).sum()
    raw = ((x - x.mean()) * (y - y.mean())).sum() / spread
    residual = (y - y.mean()) - raw * (x - x.mean())
    error = np.sqrt((residual**2).sum() / (len(x) - 2) / spread)
    fit = 1 - (residual**2).sum() / ((y - y.mean()) ** 2).sum()
    return Beta(float(raw), float(2 / 3 * raw + 1 / 3), float(fit), float(error), len(x))


def synthetic_rating(company: Company) -> tuple[str, float]:
    """Estimated rating and credit spread from the interest coverage."""
    if company.is_financial:
        raise ValueError("Interest coverage says little about banks and other financial companies")
    if company.ebit is None or company.interest_expense is None:
        raise ValueError(f"{company.name} lacks EBIT or interest expense")
    if company.interest_expense == 0:
        return RATINGS[0][1:]
    coverage = company.ebit / company.interest_expense
    return next((name, spread) for floor, name, spread in RATINGS if coverage > floor)


def capital_cost(
    risk_free: float, beta: float, premium: float, debt_cost: float, tax: float,
    equity_value: float, debt_value: float,
) -> CapitalCost:
    """CAPM for the equity, weighted with the after-tax cost of debt."""
    if equity_value <= 0 or debt_value < 0:
        raise ValueError("The market cap must be above zero")
    equity = risk_free + beta * premium
    after_tax = debt_cost * (1 - tax)
    weight = equity_value / (equity_value + debt_value)
    return CapitalCost(equity, after_tax, weight, weight * equity + (1 - weight) * after_tax)


def forecast(
    company: Company, cash_flow: float, growth: float, wacc: float, terminal_growth: float,
    years: int = 5,
) -> Forecast:
    """The same DCF as in screener.valuation, but with every year visible."""
    per_share = discounted_cash_flow(company, cash_flow, growth, wacc, terminal_growth, years)
    rows, flow = [], cash_flow
    for year in range(1, years + 1):
        rate = growth + (terminal_growth - growth) * ((year - 1) / (years - 1) if years > 1 else 1)
        flow *= 1 + rate
        rows.append((year, rate, flow, flow / (1 + wacc) ** year))
    terminal = flow * (1 + terminal_growth) / (wacc - terminal_growth) / (1 + wacc) ** years
    return Forecast(pd.DataFrame(rows, columns=["year", "growth", "flow", "present"]), terminal,
                    company.debt + (company.minority or 0.0) - company.cash, per_share)


def implied_growth(company: Company, cash_flow: float, wacc: float, terminal_growth: float) -> float:
    """The first-year growth that makes the DCF value equal today's price."""
    def value(growth: float) -> float:
        return discounted_cash_flow(company, cash_flow, growth, wacc, terminal_growth)

    low, high = -0.5, 1.0
    if company.price is None or not value(low) <= company.price <= value(high):
        raise ValueError("The price cannot be explained by growth between -50% and 100%")
    for _ in range(100):
        middle = (low + high) / 2
        low, high = (middle, high) if value(middle) < company.price else (low, middle)
    return (low + high) / 2


def tax_suggestion(company: Company) -> float:
    return DEFAULT_TAX if company.tax_rate is None else company.tax_rate
