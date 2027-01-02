"""Shared company model. All amounts are in millions, in the currency of the share price."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

DEFAULT_TAX = 0.22  # Norwegian corporate tax

MONEY_FIELDS = (
    "price", "revenue", "ebit", "ebitda", "net_income", "interest_expense",
    "total_assets", "current_assets", "current_liabilities", "total_liabilities",
    "retained_earnings", "equity", "debt", "cash", "current_debt", "minority", "free_cash_flow",
    "net_income_this_year", "net_income_next_year", "low_52w", "high_52w",
    "target_low", "target_mean", "target_high",
)

LABELS = {
    "price": "price", "shares": "number of shares", "market_cap": "market cap",
    "revenue": "revenue", "ebit": "EBIT", "net_income": "net income",
    "total_assets": "total assets", "current_assets": "current assets",
    "current_liabilities": "current liabilities", "total_liabilities": "total liabilities",
    "retained_earnings": "retained earnings", "equity": "equity",
    "volatility": "volatility", "debt": "interest-bearing debt",
}


def describe(names: list[str]) -> str:
    return ", ".join(LABELS.get(n, n) for n in names)


@dataclass(frozen=True)
class AnnualFigures:
    """One fiscal year, in the reporting currency. Only used for ratios."""

    net_income: float | None = None
    operating_cash_flow: float | None = None
    total_assets: float | None = None
    long_term_debt: float | None = None
    current_assets: float | None = None
    current_liabilities: float | None = None
    shares: float | None = None
    gross_profit: float | None = None
    revenue: float | None = None


@dataclass(frozen=True)
class Company:
    ticker: str
    name: str
    sector: str
    currency: str
    price: float | None = None
    shares: float | None = None  # millions
    revenue: float | None = None
    ebit: float | None = None
    ebitda: float | None = None
    net_income: float | None = None
    interest_expense: float | None = None
    total_assets: float | None = None
    current_assets: float | None = None
    current_liabilities: float | None = None
    total_liabilities: float | None = None
    retained_earnings: float | None = None
    equity: float | None = None
    debt: float | None = None
    cash: float | None = None
    current_debt: float | None = None
    minority: float | None = None
    free_cash_flow: float | None = None          # median of recent years
    net_income_this_year: float | None = None    # analyst estimate
    net_income_next_year: float | None = None    # analyst estimate
    low_52w: float | None = None
    high_52w: float | None = None
    target_low: float | None = None              # analysts' price targets
    target_mean: float | None = None
    target_high: float | None = None
    tax_rate: float | None = None                # effective tax rate, last twelve months
    revenue_growth: float | None = None          # last fiscal year
    volatility: float | None = None              # annual, from daily prices over the last year
    annual: tuple[AnnualFigures, ...] = ()       # newest first
    reported: tuple[tuple[str, float], ...] = ()  # last quarter, in the reporting currency
    period: str = ""
    note: str = ""  # caveats about the data
    estimates_from: str = ""  # day of the analyst figures, when they are older than the rest

    @property
    def market_cap(self) -> float | None:
        if self.price is None or self.shares is None:
            return None
        return self.price * self.shares

    @property
    def enterprise_value(self) -> float | None:
        if None in (self.market_cap, self.debt, self.cash):
            return None
        return self.market_cap + self.debt + (self.minority or 0.0) - self.cash

    @property
    def eps(self) -> float | None:
        return ratio(self.net_income, self.shares)

    @property
    def pe(self) -> float | None:
        """P/E. Not meaningful with a loss, and then None."""
        return ratio(self.market_cap, self.net_income, positive_only=True)

    @property
    def ev_ebitda(self) -> float | None:
        return ratio(self.enterprise_value, self.ebitda, positive_only=True)

    @property
    def ev_sales(self) -> float | None:
        return ratio(self.enterprise_value, self.revenue, positive_only=True)

    @property
    def ebit_margin(self) -> float | None:
        return ratio(self.ebit, self.revenue, positive_only=True)

    @property
    def roic(self) -> float | None:
        """EBIT after tax divided by equity plus net debt."""
        if None in (self.ebit, self.equity, self.debt, self.cash):
            return None
        capital = self.equity + (self.minority or 0.0) + self.debt - self.cash
        tax = DEFAULT_TAX if self.tax_rate is None else self.tax_rate
        return ratio(self.ebit * (1 - tax), capital, positive_only=True)

    @property
    def net_debt_ebitda(self) -> float | None:
        if None in (self.debt, self.cash):
            return None
        return ratio(self.debt - self.cash, self.ebitda, positive_only=True)

    @property
    def interest_coverage(self) -> float | None:
        return ratio(self.ebit, self.interest_expense, positive_only=True)

    @property
    def is_financial(self) -> bool:
        return self.sector.lower().startswith(("financial", "bank"))

    def missing(self, *names: str) -> list[str]:
        return [n for n in names if getattr(self, n) is None]

    def in_currency(self, currency: str, rate: float) -> Company:
        """Convert all amounts. `rate` is units of the new currency per unit of the old."""
        converted = {
            f.name: getattr(self, f.name) * rate
            for f in fields(self)
            if f.name in MONEY_FIELDS and getattr(self, f.name) is not None
        }
        return replace(self, currency=currency, **converted)


def ratio(
    numerator: float | None, denominator: float | None, positive_only: bool = False
) -> float | None:
    if numerator is None or not denominator:
        return None
    if positive_only and denominator < 0:
        return None
    return numerator / denominator
