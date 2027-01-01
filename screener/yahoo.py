"""Company data and prices from Yahoo Finance (through yfinance)."""

from __future__ import annotations

import math
import time
from dataclasses import replace

import pandas as pd
import yfinance as yf

from .models import AnnualFigures, Company
from .safety import plain_name, valid_ticker

MILLION = 1e6
# Some exchanges quote in hundredths of the currency, such as pence in London.
MINOR_UNITS = {"GBp": "GBP", "GBX": "GBP", "ZAc": "ZAR", "ILA": "ILS"}


class DataError(RuntimeError):
    """Data could not be fetched."""


def search(query: str) -> list[tuple[str, str]]:
    if not query.strip():
        return []
    try:
        quotes = yf.Search(query, max_results=10).quotes
    except Exception as error:
        raise DataError(f"The Yahoo Finance search failed: {error}") from error
    return [(q["symbol"], plain_name(q.get("longname") or q.get("shortname") or "") or q["symbol"])
            for q in quotes if q.get("quoteType") == "EQUITY" and valid_ticker(q["symbol"])]


def fx_rate(source: str, target: str) -> float:
    if source == target:
        return 1.0
    try:
        close = yf.Ticker(f"{source}{target}=X").history(period="5d")["Close"].dropna()
        return float(close.iloc[-1])
    except Exception as error:
        raise DataError(f"Could not find the exchange rate {source}/{target}") from error


def pick(statement: pd.DataFrame | None, *rows: str) -> float | None:
    """First available row from the newest period, in millions."""
    if statement is None or statement.empty:
        return None
    latest = statement[max(statement.columns)]
    for row in rows:
        if row in latest.index and pd.notna(latest[row]):
            return float(latest[row]) / MILLION
    return None


def retained_earnings(balance: pd.DataFrame | None) -> tuple[float | None, str]:
    """Retained earnings. Without a line of its own: equity minus paid-in capital."""
    reported = pick(balance, "Retained Earnings")
    if reported is not None:
        return reported, ""
    equity = pick(balance, "Common Stock Equity", "Stockholders Equity")
    stock = pick(balance, "Capital Stock", "Common Stock")
    premium = pick(balance, "Additional Paid In Capital")
    if None in (equity, stock, premium):
        return None, ""
    return equity - stock - premium, (
        "Retained earnings are estimated as equity minus paid-in capital.")


def first_filled(*statements: pd.DataFrame | None) -> pd.DataFrame | None:
    return next((s for s in statements if s is not None and not s.empty), None)


def annual_figures(
    income: pd.DataFrame | None, balance: pd.DataFrame | None, cash_flow: pd.DataFrame | None
) -> tuple[AnnualFigures, ...]:
    """The last two fiscal years, newest first."""
    if any(s is None or s.empty for s in (income, balance, cash_flow)):
        return ()
    years = sorted(set(income.columns) & set(balance.columns) & set(cash_flow.columns),
                   reverse=True)[:2]
    return tuple(AnnualFigures(
        net_income=pick(income[[y]], "Net Income"),
        operating_cash_flow=pick(cash_flow[[y]], "Operating Cash Flow"),
        total_assets=pick(balance[[y]], "Total Assets"),
        long_term_debt=pick(balance[[y]], "Long Term Debt And Capital Lease Obligation",
                            "Long Term Debt"),
        current_assets=pick(balance[[y]], "Current Assets"),
        current_liabilities=pick(balance[[y]], "Current Liabilities"),
        shares=pick(balance[[y]], "Ordinary Shares Number", "Share Issued"),
        gross_profit=pick(income[[y]], "Gross Profit"),
        revenue=pick(income[[y]], "Total Revenue"),
    ) for y in years)


def effective_tax(income: pd.DataFrame | None) -> float | None:
    """Tax divided by pre-tax income. None when the ratio is not meaningful."""
    tax, pretax = pick(income, "Tax Provision"), pick(income, "Pretax Income")
    if tax is None or pretax is None or pretax <= 0 or not 0 <= tax / pretax < 0.95:
        return None
    return tax / pretax


def median_cash_flow(cash_flow: pd.DataFrame | None) -> float | None:
    if cash_flow is None or "Free Cash Flow" not in cash_flow.index:
        return None
    values = cash_flow.loc["Free Cash Flow"].dropna()
    return None if values.empty else float(values.astype(float).median()) / MILLION


def price_stats(closes: pd.Series | None) -> dict[str, float]:
    """Volatility and the highest and lowest close over the last year."""
    if closes is None or len(closes.dropna()) < 60:
        return {}
    closes = closes.dropna()
    return {"volatility": float(closes.pct_change().std() * math.sqrt(252)),
            "low_52w": float(closes.min()), "high_52w": float(closes.max())}


def build_company(
    ticker: str,
    info: dict,
    income: pd.DataFrame | None,
    balance: pd.DataFrame | None,
    fx: float = 1.0,
    cash_flow: pd.DataFrame | None = None,
    annual: tuple[AnnualFigures, ...] = (),
    quarter: pd.DataFrame | None = None,
    closes: pd.Series | None = None,
    estimates: dict[str, float] | None = None,
) -> Company:
    """Build the company from raw data. `fx` converts from reporting to price currency.

    `estimates` is expected earnings per share in the price currency, for "0y" and "+1y".
    """
    quote_currency = info.get("currency") or ""
    price = info.get("currentPrice") or info.get("regularMarketPrice") or info.get("previousClose")
    unit = 100 if quote_currency in MINOR_UNITS else 1
    if price is not None:
        price /= unit
    currency = MINOR_UNITS.get(quote_currency, quote_currency)
    # Implied shares include all share classes.
    shares = info.get("impliedSharesOutstanding") or info.get("sharesOutstanding")

    ebit = pick(income, "EBIT", "Operating Income")
    ebitda = pick(income, "EBITDA", "Normalized EBITDA")
    interest = pick(income, "Interest Expense", "Interest Expense Non Operating")
    retained, note = retained_earnings(balance)
    financials = Company(
        ticker=ticker,
        name=plain_name(info.get("longName") or info.get("shortName") or "") or ticker,
        sector=plain_name(info.get("sector") or ""),
        currency=info.get("financialCurrency") or currency,
        revenue=pick(income, "Total Revenue", "Operating Revenue"),
        ebit=ebit,
        ebitda=ebitda,
        net_income=pick(income, "Net Income Common Stockholders", "Net Income"),
        interest_expense=None if interest is None else abs(interest),
        total_assets=pick(balance, "Total Assets"),
        current_assets=pick(balance, "Current Assets"),
        current_liabilities=pick(balance, "Current Liabilities"),
        total_liabilities=pick(balance, "Total Liabilities Net Minority Interest"),
        retained_earnings=retained,
        equity=pick(balance, "Common Stock Equity", "Stockholders Equity"),
        debt=pick(balance, "Total Debt"),
        cash=pick(balance, "Cash Cash Equivalents And Short Term Investments",
                  "Cash And Cash Equivalents"),
        period=f"Balance sheet as of {max(balance.columns):%d %b %Y}"
        if balance is not None and not balance.empty else "",
        note=note,
        current_debt=pick(balance, "Current Debt And Capital Lease Obligation", "Current Debt"),
        minority=pick(balance, "Minority Interest"),
        free_cash_flow=median_cash_flow(cash_flow),
    ).in_currency(currency, fx)
    shares = shares / MILLION if shares else None
    stats = price_stats(closes)
    estimates = estimates or {}
    growth = None
    if len(annual) == 2 and annual[0].revenue and annual[1].revenue:
        growth = annual[0].revenue / annual[1].revenue - 1

    def quoted(value: float | None) -> float | None:
        return None if value is None else value / unit

    def expected(period: str) -> float | None:
        return estimates[period] * shares if shares and period in estimates else None

    return replace(
        financials,
        price=price,
        shares=shares,
        low_52w=quoted(stats.get("low_52w")),
        high_52w=quoted(stats.get("high_52w")),
        volatility=stats.get("volatility"),
        target_low=quoted(info.get("targetLowPrice")),
        target_mean=quoted(info.get("targetMeanPrice")),
        target_high=quoted(info.get("targetHighPrice")),
        net_income_this_year=expected("0y"),
        net_income_next_year=expected("+1y"),
        tax_rate=effective_tax(income),
        revenue_growth=growth,
        annual=annual,
        reported=tuple(
            (label, value) for label, value in (
                ("Revenue", pick(quarter, "Total Revenue")),
                ("Net income", pick(quarter, "Net Income")),
                ("Assets", pick(balance, "Total Assets")),
            ) if value is not None),
    )


def load_estimates(source: yf.Ticker, currency: str) -> dict[str, float]:
    """Analysts' average estimate of earnings per share, converted to the price currency."""
    try:
        table = source.earnings_estimate
        found = {}
        for period in ("0y", "+1y"):
            row = table.loc[period]
            if pd.notna(row["avg"]):
                found[period] = float(row["avg"]) * fx_rate(row["currency"] or currency, currency)
        return found
    except Exception:  # many companies are not covered by analysts
        return {}


def _info(ticker: str) -> dict:
    """Yahoo sometimes refuses a request that works a moment later, so try three times."""
    for wait in (1, 2, 0):
        info = yf.Ticker(ticker).info or {}
        if info.get("currency"):
            break
        time.sleep(wait)
    return info


def load_company(ticker: str) -> Company:
    """Earnings for the last twelve months and the latest balance sheet, or annual figures."""
    try:
        source = yf.Ticker(ticker)
        info = _info(ticker)
        income = first_filled(source.ttm_income_stmt, source.income_stmt)
        balance = first_filled(source.quarterly_balance_sheet, source.balance_sheet)
        quarter, cash_flow = source.quarterly_income_stmt, source.cashflow
        annual = annual_figures(source.income_stmt, source.balance_sheet, cash_flow)
        closes = source.history(period="1y", auto_adjust=False)["Close"]
    except Exception as error:
        raise DataError(f"Could not fetch {ticker} from Yahoo Finance: {error}") from error
    if not info.get("currency"):
        raise DataError(f"Found no data for {ticker}. Check the ticker, or wait a few "
                        "minutes: Yahoo Finance limits how often it answers.")
    quote = MINOR_UNITS.get(info["currency"], info["currency"])
    fx = fx_rate(info.get("financialCurrency") or quote, quote)
    return build_company(ticker, info, income, balance, fx, cash_flow, annual, quarter, closes,
                         load_estimates(source, quote))


def price_history(
    tickers: list[str], period: str = "3y", currency: str | None = "NOK"
) -> pd.DataFrame:
    """Prices adjusted for dividends and splits. Only days when every stock has a price.

    With `currency`, prices are converted day by day, so currency risk is included.
    """
    data = closes(tickers, period)
    if currency:
        quotes = {t: _quote_currency(t) for t in tickers}
        pairs = {q: f"{q}{currency}=X" for q in set(quotes.values()) if q != currency}
        if pairs:
            rates = closes(list(pairs.values()), period).reindex(data.index).ffill().bfill()
            for ticker, quote in quotes.items():
                if quote in pairs:
                    data[ticker] = data[ticker] * rates[pairs[quote]]
    return data.dropna()


def price_and_volume(ticker: str, period: str = "10y") -> pd.DataFrame:
    """Adjusted `Close` and `Volume`. Leaves out today, because the day may not be over."""
    try:
        data = yf.Ticker(ticker).history(period=period, auto_adjust=True)[["Close", "Volume"]]
    except Exception as error:
        raise DataError(f"Could not fetch prices: {error}") from error
    data = data.dropna()
    if data.empty:
        raise DataError(f"Found no prices for {ticker}")
    today = pd.Timestamp.now(tz=data.index.tz).normalize()
    data = data[data.index < today]
    return data.set_axis(data.index.tz_localize(None).normalize())


def _quote_currency(ticker: str) -> str:
    try:
        raw = _info(ticker)["currency"]
    except Exception as error:
        raise DataError(f"Could not find the currency of {ticker}. Yahoo Finance may be busy.") from error
    return MINOR_UNITS.get(raw, raw)  # pence and øre change the level, not the return


def closes(symbols: list[str], period: str) -> pd.DataFrame:
    try:
        data = yf.download(symbols, period=period, auto_adjust=True, progress=False)["Close"]
    except Exception as error:
        raise DataError(f"Could not fetch prices: {error}") from error
    if isinstance(data, pd.Series):
        data = data.to_frame(symbols[0])
    missing = [s for s in symbols if s not in data or data[s].dropna().empty]
    if missing:
        raise DataError(f"Found no prices for {', '.join(missing)}")
    return data[list(symbols)]
