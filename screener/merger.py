"""Accretion/dilution: does an acquisition raise or lower the buyer's earnings per share?"""

from __future__ import annotations

from dataclasses import dataclass, replace

from .models import DEFAULT_TAX, Company, describe

REQUIRED = ("price", "shares", "net_income")


@dataclass(frozen=True)
class DealTerms:
    premium: float = 0.30            # premium over the target's price
    stock_share: float = 0.50        # share of the price paid in new stock
    debt_share: float = 0.30         # share financed with debt; the rest is cash
    synergies: float = 0.0           # annual synergies before tax
    debt_rate: float = 0.07          # interest on new debt
    cash_yield: float = 0.04         # lost return on the cash used
    tax_rate: float = DEFAULT_TAX             # the buyer's rate, for financing
    target_tax_rate: float | None = None      # the target's rate, for synergies and amortization
    refinance_target_debt: bool = False       # the target's debt must be refinanced
    intangibles_share: float = 0.20  # share of the excess value that is amortized
    amortization_years: float = 10
    fees: float = 0.01               # transaction cost, share of the price

    def __post_init__(self) -> None:
        if self.stock_share < 0 or self.debt_share < 0:
            raise ValueError("Financing shares cannot be negative")
        if self.stock_share + self.debt_share > 1 + 1e-9:
            raise ValueError("Stock and debt cannot exceed 100% of the price")
        if not 0 <= self.tax_rate < 1:
            raise ValueError("The tax rate must be between 0 and 100%")
        if self.target_tax_rate is not None and not 0 <= self.target_tax_rate < 1:
            raise ValueError("The target's tax rate must be between 0 and 100%")
        if self.amortization_years <= 0:
            raise ValueError("The amortization period must be positive")

    @property
    def operating_tax(self) -> float:
        return self.tax_rate if self.target_tax_rate is None else self.target_tax_rate

    @property
    def cash_share(self) -> float:
        return max(0.0, 1 - self.stock_share - self.debt_share)


@dataclass(frozen=True)
class DealResult:
    offer_value: float
    new_shares: float
    new_debt: float
    cash_used: float
    fees: float
    intangibles: float
    amortization: float          # before tax
    financing_cost: float        # before tax
    pro_forma_net_income: float
    pro_forma_shares: float
    standalone_eps: float
    pro_forma_eps: float
    target_ownership: float
    offer_pe: float | None
    breakeven_synergies: float   # pre-tax synergies that leave EPS unchanged
    bridge: tuple[tuple[str, float], ...]

    @property
    def eps_change(self) -> float:
        return self.pro_forma_eps - self.standalone_eps

    @property
    def accretion(self) -> float | None:
        """Relative EPS change. Undefined when the buyer makes a loss."""
        if self.standalone_eps <= 0:
            return None
        return self.eps_change / self.standalone_eps


def analyse_deal(acquirer: Company, target: Company, terms: DealTerms) -> DealResult:
    """Calculate the EPS effect of an acquisition for one normal year.

    One-off costs are kept out of EPS, but their financing is included.
    The target's debt is carried over, unless it is to be refinanced.
    """
    for company in (acquirer, target):
        if missing := company.missing(*REQUIRED):
            raise ValueError(f"{company.name} lacks data: {describe(missing)}")
    if acquirer.currency != target.currency:
        raise ValueError("The companies must be in the same currency")

    after_tax = 1 - terms.tax_rate
    after_operating_tax = 1 - terms.operating_tax
    offer = target.market_cap * (1 + terms.premium)
    fees = offer * terms.fees
    new_shares = offer * terms.stock_share / acquirer.price
    new_debt = offer * terms.debt_share
    cash_used = offer * terms.cash_share + fees

    # Without book equity, the whole price is treated as excess value (conservative).
    excess = max(0.0, offer - (target.equity or 0.0))
    intangibles = excess * terms.intangibles_share
    amortization = intangibles / terms.amortization_years
    refinancing = 0.0
    if terms.refinance_target_debt:
        refinancing = (target.debt or 0.0) * terms.debt_rate - (target.interest_expense or 0.0)
    financing = new_debt * terms.debt_rate + cash_used * terms.cash_yield + refinancing

    net_income = (
        acquirer.net_income
        + target.net_income
        + (terms.synergies - amortization) * after_operating_tax
        - financing * after_tax
    )
    shares = acquirer.shares + new_shares
    eps_before = acquirer.net_income / acquirer.shares
    eps_after = net_income / shares

    old = acquirer.shares
    bridge = (
        ("Target net income", target.net_income / old),
        ("Synergies", terms.synergies * after_operating_tax / old),
        ("Financing", -financing * after_tax / old),
        ("Amortization", -amortization * after_operating_tax / old),
        ("New shares", eps_after - net_income / old),
    )
    return DealResult(
        offer_value=offer,
        new_shares=new_shares,
        new_debt=new_debt,
        cash_used=cash_used,
        fees=fees,
        intangibles=intangibles,
        amortization=amortization,
        financing_cost=financing,
        pro_forma_net_income=net_income,
        pro_forma_shares=shares,
        standalone_eps=eps_before,
        pro_forma_eps=eps_after,
        target_ownership=new_shares / shares,
        offer_pe=offer / target.net_income if target.net_income > 0 else None,
        breakeven_synergies=terms.synergies + (eps_before - eps_after) * shares / after_operating_tax,
        bridge=bridge,
    )


def max_premium(
    acquirer: Company, target: Company, terms: DealTerms, ceiling: float = 5.0
) -> float | None:
    """Highest premium without EPS dilution. None if it lies outside [-90%, ceiling]."""

    def change(premium: float) -> float:
        return analyse_deal(acquirer, target, replace(terms, premium=premium)).eps_change

    low, high = -0.9, ceiling
    if change(low) < 0 or change(high) > 0:
        return None
    for _ in range(60):
        mid = (low + high) / 2
        if change(mid) >= 0:
            low = mid
        else:
            high = mid
    return low


def sensitivity(
    acquirer: Company,
    target: Company,
    terms: DealTerms,
    premiums: list[float],
    stock_shares: list[float],
) -> list[list[float | None]]:
    """EPS effect per premium (rows) and stock share (columns).

    The rest of the price is split between debt and cash in the same ratio as in `terms`.
    """
    non_stock = terms.debt_share + terms.cash_share
    debt_weight = terms.debt_share / non_stock if non_stock > 0 else 1.0
    return [
        [
            analyse_deal(
                acquirer,
                target,
                replace(
                    terms, premium=p, stock_share=s, debt_share=(1 - s) * debt_weight
                ),
            ).accretion
            for s in stock_shares
        ]
        for p in premiums
    ]


def pro_forma_company(
    acquirer: Company, target: Company, terms: DealTerms, deal: DealResult
) -> Company:
    """The combined company, with the acquisition balance sheet (goodwill and deferred tax)."""

    def add(name: str, extra: float = 0.0) -> float | None:
        a, t = getattr(acquirer, name), getattr(target, name)
        return None if a is None or t is None else a + t + extra

    deferred_tax = deal.intangibles * terms.operating_tax
    # Excess over book equity: intangible assets plus goodwill.
    step_up = None if target.equity is None else deal.offer_value - target.equity + deferred_tax

    return Company(
        ticker=f"{acquirer.ticker}+{target.ticker}",
        name=f"{acquirer.name} + {target.name}",
        sector=target.sector if target.is_financial else acquirer.sector,
        currency=acquirer.currency,
        price=acquirer.price,
        shares=deal.pro_forma_shares,
        revenue=add("revenue"),
        ebit=add("ebit", terms.synergies - deal.amortization),
        ebitda=add("ebitda", terms.synergies),
        net_income=deal.pro_forma_net_income,
        interest_expense=add("interest_expense",
                             deal.financing_cost - deal.cash_used * terms.cash_yield),
        total_assets=None if step_up is None else add("total_assets", step_up - deal.cash_used),
        current_assets=add("current_assets", -deal.cash_used),
        current_liabilities=add("current_liabilities"),
        total_liabilities=add("total_liabilities", deal.new_debt + deferred_tax),
        retained_earnings=(
            None if acquirer.retained_earnings is None
            else acquirer.retained_earnings - deal.fees
        ),
        equity=(
            None if acquirer.equity is None
            else acquirer.equity + deal.offer_value * terms.stock_share - deal.fees
        ),
        debt=add("debt", deal.new_debt),
        current_debt=add("current_debt"),
        minority=(acquirer.minority or 0.0) + (target.minority or 0.0),
        cash=add("cash", -deal.cash_used),
        volatility=acquirer.volatility,
        period="Pro forma",
    )


EARNINGS_BASES = {
    "ltm": ("Last twelve months", "net_income"),
    "this_year": ("Estimate this year", "net_income_this_year"),
    "next_year": ("Estimate next year", "net_income_next_year"),
}


def on_basis(company: Company, basis: str) -> Company:
    """The company on the chosen earnings basis. Banks price deals on estimates, not history."""
    label, field = EARNINGS_BASES[basis]
    value = getattr(company, field)
    if value is None:
        raise ValueError(f"{company.name} lacks earnings for: {label.lower()}")
    return replace(company, net_income=value)


def phased_accretion(
    acquirer: Company, target: Company, terms: DealTerms,
    phasing: tuple[float, ...] = (1 / 3, 2 / 3, 1.0),
) -> list[float | None]:
    """EPS effect per year as the synergies are phased in."""
    return [analyse_deal(acquirer, target,
                         replace(terms, synergies=terms.synergies * share)).accretion
            for share in phasing]


@dataclass(frozen=True)
class ValueTest:
    premium_paid: float       # premium and transaction costs
    synergy_value: float      # present value of synergies after tax
    roic: float | None        # return on the price including assumed net debt

    @property
    def value_created(self) -> float:
        return self.synergy_value - self.premium_paid


def value_test(
    target: Company, terms: DealTerms, deal: DealResult, wacc: float, phase_in_years: int = 3
) -> ValueTest:
    """Does the acquisition create value for the buyer's shareholders?

    EPS can rise just because the buyer has a higher P/E or cheap debt. So the present value
    of the synergies is also measured against the premium, and the return on capital against
    the required return. Synergies are phased in linearly and then stay constant forever.
    """
    if wacc <= 0:
        raise ValueError("The required return must be positive")
    yearly = terms.synergies * (1 - terms.operating_tax)
    ramp = sum(yearly * year / phase_in_years / (1 + wacc) ** year
               for year in range(1, phase_in_years))
    perpetuity = yearly / wacc / (1 + wacc) ** (phase_in_years - 1)

    roic = None
    if None not in (target.ebit, target.debt, target.cash):
        invested = (deal.offer_value + deal.fees + target.debt + (target.minority or 0.0)
                    - target.cash)
        if invested > 0:
            roic = (target.ebit + terms.synergies) * (1 - terms.operating_tax) / invested
    return ValueTest(deal.offer_value - target.market_cap + deal.fees, ramp + perpetuity, roic)


@dataclass(frozen=True)
class HolderReturns:
    acquirer: float    # change in value for the buyer's shareholders
    target: float      # change in value for the target's shareholders


def holder_returns(
    acquirer: Company, target: Company, terms: DealTerms, deal: DealResult, synergy_value: float
) -> HolderReturns:
    """How a completed bid splits value between the two groups of shareholders.

    Assumes both stocks are fairly priced before the bid. When it is paid in stock, the
    target's owners share both the synergies and the cost of the premium with the buyer's.
    """
    cash = deal.offer_value * (1 - terms.stock_share)
    combined = acquirer.market_cap + target.market_cap + synergy_value - deal.fees - cash
    price = combined / (acquirer.shares + deal.new_shares)
    received = cash + deal.new_shares * price
    return HolderReturns(price / acquirer.price - 1, received / target.market_cap - 1)
