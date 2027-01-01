"""Valuation of a company per share: multiples, DCF and the market's own anchors."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median

from .models import Company


@dataclass(frozen=True)
class ValueRange:
    method: str
    low: float
    mid: float
    high: float


def discounted_cash_flow(
    company: Company,
    cash_flow: float,
    growth: float,
    wacc: float,
    terminal_growth: float = 0.02,
    years: int = 5,
) -> float:
    """Value per share from free cash flow to the firm (before interest, after tax).

    Growth fades linearly to the perpetual growth rate over the forecast period.
    """
    if wacc <= terminal_growth:
        raise ValueError("The required return must be higher than the perpetual growth")
    if missing := company.missing("shares", "debt", "cash"):
        raise ValueError(f"{company.name} lacks data: {', '.join(missing)}")
    value, flow = 0.0, cash_flow
    for year in range(1, years + 1):
        fade = (year - 1) / (years - 1) if years > 1 else 1.0
        flow *= 1 + growth + (terminal_growth - growth) * fade
        value += flow / (1 + wacc) ** year
    terminal = flow * (1 + terminal_growth) / (wacc - terminal_growth)
    enterprise = value + terminal / (1 + wacc) ** years
    net_debt = company.debt + (company.minority or 0.0) - company.cash
    return (enterprise - net_debt) / company.shares


def unlevered_cash_flow(company: Company, tax: float) -> float | None:
    """Free cash flow with the after-tax interest cost added back."""
    if company.free_cash_flow is None:
        return None
    return company.free_cash_flow + (company.interest_expense or 0.0) * (1 - tax)


def multiple_ranges(company: Company, peers: list[Company]) -> list[ValueRange]:
    """Value per share if the company were priced like its peers.

    The range is the lowest and highest multiple, and the middle is the median.
    """
    net_debt = None
    if None not in (company.debt, company.cash):
        net_debt = company.debt + (company.minority or 0.0) - company.cash
    methods = (("EV/EBITDA", "ev_ebitda", company.ebitda, net_debt),
               ("EV/Sales", "ev_sales", company.revenue, net_debt),
               ("P/E", "pe", company.net_income, 0.0))
    ranges = []
    for name, attribute, base, deduction in methods:
        multiples = sorted(m for p in peers if (m := getattr(p, attribute)) is not None and m > 0)
        if (len(multiples) < 2 or base is None or base <= 0 or deduction is None
                or not company.shares):
            continue
        low, mid, high = ((m * base - deduction) / company.shares
                          for m in (multiples[0], median(multiples), multiples[-1]))
        ranges.append(ValueRange(f"{name}, {len(multiples)} companies", low, mid, high))
    return ranges


def market_ranges(company: Company) -> list[ValueRange]:
    ranges = []
    if None not in (company.low_52w, company.high_52w, company.price):
        ranges.append(ValueRange("Price, last 52 weeks", company.low_52w, company.price,
                                 company.high_52w))
    if None not in (company.target_low, company.target_mean, company.target_high):
        ranges.append(ValueRange("Analysts' price targets", company.target_low,
                                 company.target_mean, company.target_high))
    return ranges


def dcf_range(
    company: Company, cash_flow: float, growth: float, wacc: float,
    terminal_growth: float = 0.02, spread: float = 0.01,
) -> ValueRange:
    """DCF with the required return one percentage point up and down."""
    low, mid, high = (discounted_cash_flow(company, cash_flow, growth, rate, terminal_growth)
                      for rate in (wacc + spread, wacc, max(wacc - spread,
                                                            terminal_growth + 0.005)))
    return ValueRange("DCF, required return ±1 pp", *sorted((low, mid, high)))
