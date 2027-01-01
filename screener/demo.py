"""Fictional companies, so the app can be tried offline."""

from __future__ import annotations

from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd

from .models import AnnualFigures, Company
from .reports import NewsItem, Report


def _company(ticker, name, sector, price, shares, revenue, ebitda, ebit, interest, net_income,
             current_assets, other_assets, current_liabilities, other_liabilities,
             retained, debt, cash) -> Company:
    assets = current_assets + other_assets
    liabilities = current_liabilities + other_liabilities
    return Company(
        ticker=ticker, name=name, sector=sector, currency="NOK", price=price, shares=shares,
        revenue=revenue, ebitda=ebitda, ebit=ebit, interest_expense=interest,
        net_income=net_income, total_assets=assets, current_assets=current_assets,
        current_liabilities=current_liabilities, total_liabilities=liabilities,
        retained_earnings=retained, equity=assets - liabilities, debt=debt, cash=cash,
        period="Demo",
    )


_BASE = {c.ticker: c for c in (
    _company("NFI.DEMO", "Nordfjell Industri", "Industrials", 182, 420, 48_000, 8_200, 6_100,
             620, 4_270, 24_000, 41_000, 15_500, 17_500, 21_000, 14_000, 7_800),
    _company("HVS.DEMO", "Havstrøm Sjømat", "Consumer Defensive", 96, 180, 11_800, 2_150, 1_640,
             190, 1_130, 6_900, 8_600, 2_900, 5_100, 4_800, 4_300, 900),
    _company("FJD.DEMO", "Fjorddata", "Technology", 245, 95, 6_400, 1_380, 1_020,
             35, 770, 3_600, 4_100, 1_700, 1_300, 2_600, 700, 1_500),
    _company("BLS.DEMO", "Blåskjær Shipping", "Industrials", 58, 210, 9_300, 3_100, 1_950,
             540, 1_340, 3_200, 17_400, 2_600, 9_200, 4_100, 8_900, 1_300),
    _company("SOL.DEMO", "Solgry Fornybar", "Utilities", 34, 310, 2_100, 820, 310,
             360, -40, 1_500, 13_200, 1_900, 8_700, -600, 8_100, 650),
    _company("TIN.DEMO", "Tindebygg Entreprenør", "Industrials", 21, 130, 13_900, 330, 60,
             210, -120, 5_100, 2_900, 5_600, 1_700, -300, 2_900, 380),
    _company("VID.DEMO", "Viddehandel", "Consumer Cyclical", 74, 150, 16_200, 1_450, 960,
             140, 640, 5_400, 6_300, 4_300, 3_000, 2_900, 2_600, 720),
    Company("SKB.DEMO", "Skagerbanken", "Financial Services", "NOK", price=118, shares=260,
            revenue=9_800, net_income=3_350, total_assets=392_000, total_liabilities=361_000,
            equity=31_000, period="Demo"),
)}

TODAY = date(2026, 12, 23)  # the demo stands still in time

# (market beta, company-specific daily volatility)
_RISK = {
    "NFI.DEMO": (1.0, 0.010), "HVS.DEMO": (0.7, 0.015), "FJD.DEMO": (1.3, 0.017),
    "BLS.DEMO": (1.1, 0.021), "SOL.DEMO": (1.2, 0.024), "TIN.DEMO": (1.2, 0.027),
    "VID.DEMO": (0.9, 0.013), "SKB.DEMO": (0.9, 0.009),
}


# Estimates this and next year, revenue growth, free cash flow, share of current debt, tax
_OUTLOOK = {
    "NFI.DEMO": (4_400, 4_750, 0.05, 3_900, 0.12, 0.22),
    "HVS.DEMO": (1_250, 1_420, 0.08, 980, 0.15, 0.22),
    "FJD.DEMO": (860, 1_060, 0.17, 720, 0.10, 0.22),
    "BLS.DEMO": (1_050, 820, -0.04, 1_250, 0.20, 0.05),
    "SOL.DEMO": (20, 140, 0.11, -450, 0.14, None),
    "TIN.DEMO": (-40, 60, -0.06, -90, 0.45, None),
    "VID.DEMO": (650, 680, 0.02, 560, 0.18, 0.22),
    "SKB.DEMO": (3_400, 3_450, 0.03, None, None, 0.22),
}


def _with_outlook(company: Company) -> Company:
    """Add estimates, price history and two fiscal years."""
    this_year, next_year, growth, cash_flow, short_share, tax = _OUTLOOK[company.ticker]
    closes = price_history([company.ticker])[company.ticker].iloc[-252:]
    annual = ()
    if company.ebit is not None:
        now = AnnualFigures(
            net_income=company.net_income,
            operating_cash_flow=company.net_income + company.ebitda - company.ebit,
            total_assets=company.total_assets, long_term_debt=company.debt * (1 - short_share),
            current_assets=company.current_assets,
            current_liabilities=company.current_liabilities, shares=company.shares,
            gross_profit=company.ebitda * 1.6, revenue=company.revenue)
        # Last year is set so that growing companies have also improved their margins.
        before = replace(
            now, net_income=now.net_income - abs(now.net_income) * growth * 1.5,
            total_assets=now.total_assets * (1 - growth / 2),
            long_term_debt=now.long_term_debt * (1 - growth / 4),
            current_assets=now.current_assets * (1 - growth),
            revenue=now.revenue / (1 + growth),
            gross_profit=now.gross_profit / (1 + growth) * (1 - growth / 3))
        annual = (now, before)
    return replace(
        company, net_income_this_year=this_year, net_income_next_year=next_year,
        revenue_growth=growth, free_cash_flow=cash_flow, tax_rate=tax,
        current_debt=None if short_share is None else company.debt * short_share,
        volatility=float(closes.pct_change().std() * np.sqrt(252)),
        low_52w=float(closes.min()), high_52w=float(closes.max()),
        target_low=company.price * 0.85, target_mean=company.price * 1.08,
        target_high=company.price * 1.30, annual=annual)


def search(query: str) -> list[tuple[str, str]]:
    q = query.strip().lower()
    return [(c.ticker, c.name) for c in COMPANIES.values()
            if q in c.name.lower() or q in c.ticker.lower()]


def price_history(tickers: list[str], days: int = 756) -> pd.DataFrame:
    """Synthetic prices from a one-factor model with fat tails. Ends at today's price."""
    rng = np.random.default_rng(7)
    scale = np.sqrt(3 / 5)  # gives t(5) a variance of 1
    market = 0.0003 + 0.009 * rng.standard_t(5, days) * scale
    index = pd.bdate_range(end=TODAY, periods=days + 1)
    prices = {}
    for ticker, company in _BASE.items():  # always the same order, so the seed holds
        beta, volatility = _RISK[ticker]
        daily = beta * market + volatility * rng.standard_t(5, days) * scale
        path = np.concatenate([[1.0], np.cumprod(1 + daily)])
        prices[ticker] = path / path[-1] * company.price
    return pd.DataFrame(prices, index=index)[list(tickers)]


def price_and_volume(ticker: str) -> pd.DataFrame:
    """Synthetic volume that grows with the size of the day's move."""
    close = price_history([ticker], 1500)[ticker]
    noise = np.random.default_rng(len(ticker) + sum(map(ord, ticker))).normal(0, 0.3, len(close))
    move = close.pct_change().abs().fillna(0)
    return pd.DataFrame({"Close": close, "Volume": (1e6 * np.exp(15 * move + noise)).round()})


COMPANIES = {ticker: _with_outlook(company) for ticker, company in _BASE.items()}

_NEWS = (
    ("HVS.DEMO", date(2026, 12, 9), "Havstrøm Sjømat raises full-year volume guidance", ""),
    ("HVS.DEMO", date(2026, 11, 4), "Havstrøm Sjømat: results for the third quarter 2026",
     "Record-high revenues of NOK 3.1 billion.\n\n- Impairment charge of NOK 85 million at one "
     "site after a disease outbreak."),
    ("FJD.DEMO", date(2026, 12, 15), "Fjorddata awarded five-year contract with a large bank", ""),
    ("FJD.DEMO", date(2026, 12, 1), "Recommended voluntary offer to acquire all shares in Fjorddata",
     "The board has unanimously recommended the offer."),
    ("BLS.DEMO", date(2026, 11, 20), "Blåskjær Shipping: sale of existing shares by largest owner",
     ""),
    ("SOL.DEMO", date(2026, 11, 12), "Solgry Fornybar: private placement successfully completed", ""),
    ("TIN.DEMO", date(2026, 12, 3), "Tindebygg Entreprenør: profit warning for the fourth quarter",
     "The company has obtained a waiver of its financial covenants until June 2027."),
    ("VID.DEMO", date(2026, 10, 28), "Viddehandel maintains outlook for 2026", ""),
    ("NFI.DEMO", date(2026, 12, 11), "Nordfjell Industri awarded contract worth NOK 2 billion", ""),
    ("NFI.DEMO", date(2026, 11, 26), "Nordfjell Industri: new chief operating officer", ""),
    ("NFI.DEMO", date(2026, 11, 4), "Nordfjell Industri: higher sales in the third quarter", ""),
    ("NFI.DEMO", date(2026, 10, 8), "Nordfjell Industri warns of delays at its main plant", ""),
    ("NFI.DEMO", date(2026, 9, 17), "Nordfjell Industri opens office in Gdansk", ""),
)


def news(ticker: str) -> list[NewsItem]:
    return [NewsItem(day, title, "Demo", "", body, official=True)
            for t, day, title, body in _NEWS if t == ticker]


def report(ticker: str) -> Report:
    """A short, fictional quarterly report with the topics a review should find."""
    c = COMPANIES[ticker]
    return Report("Quarterly report", f"{c.name}, third quarter 2026 (fictional)",
                  date(2026, 11, 4), "", (
        f"{c.name} reported results in line with expectations for the quarter. "
        "The guidance for the full year is maintained, and demand is expected to remain stable.",
        "The bond agreement contains a change of control clause that gives the lenders the right "
        "to demand repayment at 101 per cent of par value. "
        "The group complied with all financial covenants at the end of the quarter.",
        "A contingent liability has been disclosed for a dispute with a former supplier. "
        "Management considers it unlikely that the claim will lead to a payment.",
    ))
