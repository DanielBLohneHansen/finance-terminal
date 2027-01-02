"""Company data and prices, from several sources in turn.

Yahoo Finance has open addresses for prices, accounts and search, and a part that needs a session
key (analyst estimates and price targets). Shared servers are often refused the key, so nothing
essential depends on it. Order: Yahoo directly, the yfinance library, the last saved copy.
Exchange rates come from Norges Bank first.
"""

from __future__ import annotations

import csv
import io
import json
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from datetime import date, timedelta
from functools import lru_cache

import pandas as pd
import requests
import yfinance as yf

from . import store
from .models import AnnualFigures, Company
from .safety import download, plain_name, valid_ticker

MILLION = 1e6
# Some exchanges quote in hundredths of the currency, such as pence in London.
MINOR_UNITS = {"GBp": "GBP", "GBX": "GBP", "ZAc": "ZAR", "ILA": "ILS"}
HOSTS = ("query1.finance.yahoo.com", "query2.finance.yahoo.com")
NORGES_BANK = "https://data.norges-bank.no/api/data/EXR/B.{currency}.NOK.SP"
YEARS = {"1y": 1, "3y": 3, "5y": 5, "10y": 10}
PAUSE = 60        # seconds without new attempts after a refusal, so the saved copy comes quickly
KEY_PAUSE = 900   # the same for the part that needs a session key
FRESH = 900       # seconds a downloaded price series is reused


class DataError(RuntimeError):
    """Data could not be fetched."""


class NotFound(DataError):
    """The source answered, but does not know the ticker."""


_paused: dict[str, float] = {}


def _available(source: str) -> bool:
    return time.monotonic() >= _paused.get(source, 0)


def _pause(source: str, seconds: float) -> None:
    _paused[source] = time.monotonic() + seconds


def _yahoo(path: str, **params) -> dict:
    """An open Yahoo address. Tries both servers."""
    if not _available("yahoo"):
        raise DataError("Yahoo Finance is refusing requests right now")
    problem = None
    for host in HOSTS:
        try:
            return json.loads(download(f"https://{host}{path}", timeout=5, params=params,
                                       headers={"User-Agent": "Mozilla/5.0"}))
        except requests.HTTPError as error:
            if error.response is not None and error.response.status_code in (400, 404):
                raise NotFound("Yahoo Finance does not know the ticker") from error
            problem = error
        except (requests.RequestException, ValueError) as error:
            problem = error
    _pause("yahoo", PAUSE)
    if isinstance(problem, requests.ConnectionError | requests.Timeout):
        _pause("library", PAUSE)  # it uses the same servers, and would wait for them once more
    raise DataError("Yahoo Finance did not answer") from problem


# --- Names and search ---------------------------------------------------------

@lru_cache(maxsize=1)
def directory() -> dict[str, tuple[str, str]]:
    """Well-known companies and everything on Oslo Børs: ticker -> (name, sector)."""
    with (store.BUNDLED / "companies.csv").open(encoding="utf-8") as file:
        return {r["ticker"]: (r["name"], r["sector"]) for r in csv.DictReader(file)}


def search_directory(query: str) -> list[tuple[str, str]]:
    """Matches in the list that comes with the app, the best first."""
    q = query.strip().casefold()
    if not q:
        return []

    def rank(ticker: str, name: str) -> int | None:
        t, n = ticker.casefold(), name.casefold()
        tests = (q == t, q == t.split(".")[0], n.startswith(q), f" {q}" in n, t.startswith(q), q in n)
        return next((i for i, hit in enumerate(tests) if hit), None)

    hits = [(rank(t, n), n, t) for t, (n, _) in directory().items() if rank(t, n) is not None]
    return [(t, n) for _, n, t in sorted(hits)][:10]


def yahoo_search(query: str, quotes: int = 10, news: int = 0) -> dict:
    found = _yahoo("/v1/finance/search", q=query, quotesCount=quotes, newsCount=news)
    return {"quotes": found.get("quotes") or [], "news": found.get("news") or []}


def _quotes(query: str) -> list[dict]:
    return yahoo_search(query)["quotes"]


def search(query: str) -> list[tuple[str, str]]:
    """Companies by name or ticker: the built-in list, then Yahoo, then the ticker as typed."""
    query = query.strip()
    if not query:
        return []
    known = search_directory(query)
    exact = [hit for hit in known if hit[0] == query.upper()]
    if exact:
        return exact + [hit for hit in known if hit != exact[0]]
    quotes = []
    for source in (_quotes, lambda q: yf.Search(q, max_results=10).quotes):
        try:
            quotes = source(query)
            break
        except Exception:  # yfinance raises many different errors
            continue
    found = [(q["symbol"], plain_name(q.get("longname") or q.get("shortname") or "") or q["symbol"])
             for q in quotes if q.get("quoteType") == "EQUITY" and valid_ticker(q["symbol"])]
    hits = list(dict(known + found).items())
    ticker = query.upper()
    hits.sort(key=lambda hit: hit[0] != ticker)
    if ticker not in dict(hits) and valid_ticker(ticker) and ("." in ticker or not hits):
        try:  # an exact ticker that no search knows
            return [(ticker, _series(ticker)["name"] or ticker), *hits]
        except DataError:
            pass
    return hits


# --- Prices -------------------------------------------------------------------

def parse_chart(raw: dict) -> dict:
    """Daily prices from Yahoo's chart address, in a form that can be saved."""
    result = (raw.get("chart") or {}).get("result")
    if not result or not result[0].get("timestamp"):
        raise NotFound("Found no prices")
    meta, quote = result[0]["meta"], result[0]["indicators"]["quote"][0]
    adjusted = (result[0]["indicators"].get("adjclose") or [{}])[0].get("adjclose") or quote["close"]
    days = pd.to_datetime(result[0]["timestamp"], unit="s", utc=True).tz_convert(
        meta.get("exchangeTimezoneName") or "UTC")
    rows = {}
    for day, close, adj, volume in zip(days, quote["close"], adjusted, quote["volume"]):
        if close is not None and adj is not None:
            rows[day.date().isoformat()] = (round(close, 4), round(adj, 4), int(volume or 0))
    if not rows:
        raise NotFound("Found no prices")
    return {"currency": meta.get("currency") or "", "price": meta.get("regularMarketPrice"),
            "name": plain_name(meta.get("longName") or meta.get("shortName") or ""),
            "day": list(rows), "close": [r[0] for r in rows.values()],
            "adjusted": [r[1] for r in rows.values()], "volume": [r[2] for r in rows.values()]}


def _chart(symbol: str) -> dict:
    return parse_chart(_yahoo(f"/v8/finance/chart/{symbol}", range="10y", interval="1d"))


def _library_prices(symbol: str) -> dict:
    if not _available("library"):
        raise DataError("yfinance is refused right now")
    try:
        source = yf.Ticker(symbol)
        data = source.history(period="10y", auto_adjust=False).dropna(subset=["Close", "Adj Close"])
        currency = source.history_metadata.get("currency") or ""
    except Exception as error:  # yfinance raises many different errors
        _pause("library", PAUSE)
        raise DataError("yfinance did not answer") from error
    if data.empty or not currency:
        raise DataError("Found no prices")
    return {"currency": currency, "price": float(data["Close"].iloc[-1]), "name": "",
            "day": [d.date().isoformat() for d in data.index],
            "close": data["Close"].astype(float).round(4).tolist(),
            "adjusted": data["Adj Close"].astype(float).round(4).tolist(),
            "volume": data["Volume"].fillna(0).astype(int).tolist()}


def _fetch_prices(symbol: str) -> dict:
    try:
        return _chart(symbol)
    except NotFound:
        raise
    except DataError:
        return _library_prices(symbol)


_recent: dict[str, tuple[float, dict]] = {}
_lock = threading.Lock()


def _series(symbol: str) -> dict:
    """Ten years of daily prices, shared by all the pages."""
    with _lock:
        hit = _recent.get(symbol)
    if hit and time.monotonic() - hit[0] < FRESH:
        return hit[1]
    try:
        data = store.latest(f"prices-{symbol}", [lambda: _fetch_prices(symbol)], (DataError,))
    except NotFound as error:
        raise DataError(f"Found no prices for {symbol}. Check the ticker.") from error
    except DataError as error:
        raise DataError(f"No source has prices for {symbol} right now, and there is no saved copy. "
                        "Try again in a few minutes.") from error
    with _lock:
        if len(_recent) >= 100:
            _recent.pop(min(_recent, key=lambda s: _recent[s][0]))
        # A saved copy is only kept for a minute, so that fresh prices are tried again soon.
        age = FRESH - PAUSE if f"prices-{symbol}" in store.SAVED else 0
        _recent[symbol] = (time.monotonic() - age, data)
    return data


def _column(data: dict, name: str, period: str) -> pd.Series:
    series = pd.Series(data[name], index=pd.to_datetime(data["day"]), dtype=float)
    return series[series.index >= pd.Timestamp(date.today()) - pd.DateOffset(years=YEARS[period])]


def closes(symbols: list[str], period: str) -> pd.DataFrame:
    """Prices adjusted for dividends and splits, in each symbol's own currency."""
    with ThreadPoolExecutor(max_workers=4) as pool:
        found = list(pool.map(_series, symbols))
    return pd.DataFrame({s: _column(d, "adjusted", period) for s, d in zip(symbols, found)})


def _quote_currency(ticker: str) -> str:
    raw = _series(ticker)["currency"]
    return MINOR_UNITS.get(raw, raw)  # pence and øre change the level, not the return


def price_history(
    tickers: list[str], period: str = "3y", currency: str | None = "NOK"
) -> pd.DataFrame:
    """Prices adjusted for dividends and splits. Only days when every stock has a price.

    With `currency`, prices are converted day by day, so currency risk is included.
    """
    data = closes(tickers, period)
    if currency:
        for ticker in tickers:
            quote = _quote_currency(ticker)
            if quote != currency:
                rate = fx_history(quote, currency).reindex(data.index, method="ffill").bfill()
                data[ticker] = data[ticker] * rate
    return data.dropna()


def price_and_volume(ticker: str, period: str = "10y") -> pd.DataFrame:
    """Adjusted `Close` and `Volume`. Leaves out today, because the day may not be over."""
    data = _series(ticker)
    frame = pd.DataFrame({"Close": _column(data, "adjusted", period),
                          "Volume": _column(data, "volume", period)})
    return frame[frame.index < pd.Timestamp(date.today())]


# --- Exchange rates -----------------------------------------------------------

def parse_norges_bank_fx(text: str) -> dict:
    """Kroner per unit. Some currencies are quoted per hundred."""
    raw = pd.read_csv(io.StringIO(text), sep=";", thousands=",")
    if raw.empty:
        raise DataError("Norges Bank has no such exchange rate")
    values = raw["OBS_VALUE"].astype(float) / 10.0 ** raw["UNIT_MULT"]
    return {"day": raw["TIME_PERIOD"].astype(str).tolist(), "close": values.tolist()}


def _krone_rate(currency: str) -> dict:
    start = (date.today() - timedelta(days=3700)).isoformat()
    try:
        text = download(NORGES_BANK.format(currency=currency), timeout=8, params={
            "format": "csv", "startPeriod": start, "locale": "en"}).decode("utf-8-sig")
        return parse_norges_bank_fx(text)
    except (requests.RequestException, ValueError, KeyError) as error:
        raise DataError("Norges Bank did not answer") from error


def _yahoo_krone_rate(currency: str) -> dict:
    data = _chart(f"{currency}NOK=X")
    return {"day": data["day"], "close": data["adjusted"]}


@lru_cache(maxsize=64)
def _kroner(currency: str, hour: int) -> pd.Series:
    data = store.latest(f"fx-{currency}", [lambda: _krone_rate(currency),
                                           lambda: _yahoo_krone_rate(currency)], (DataError,))
    return pd.Series(data["close"], index=pd.to_datetime(data["day"]), dtype=float)


def fx_history(source: str, target: str) -> pd.Series:
    """Units of `target` per unit of `source`, day by day, through the krone."""
    if not (source.isalpha() and target.isalpha()):
        raise DataError(f"Could not find the exchange rate {source}/{target}")
    hour = int(time.time() // 3600)
    try:
        if target == "NOK":
            return _kroner(source, hour)
        if source == "NOK":
            return 1 / _kroner(target, hour)
        both = pd.DataFrame({"s": _kroner(source, hour), "t": _kroner(target, hour)}).dropna()
    except DataError as error:
        raise DataError(f"Could not find the exchange rate {source}/{target}") from error
    return both["s"] / both["t"]


def fx_rate(source: str, target: str) -> float:
    return 1.0 if source == target else float(fx_history(source, target).iloc[-1])


# --- Accounts -----------------------------------------------------------------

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


def _with_key(ticker: str) -> dict:
    """Name, sector and price targets from the part that needs a session key. Empty if refused."""
    if not _available("key"):
        return {}
    try:
        info = yf.Ticker(ticker).info or {}
    except Exception:  # yfinance raises many different errors
        info = {}
    if not info.get("currency"):
        _pause("key", KEY_PAUSE)
        return {}
    return info


def parse_basics(raw: dict) -> dict:
    """Reporting currency and number of shares, from the address for accounts."""
    found: dict = {}
    for result in (raw.get("timeseries") or {}).get("result") or []:
        kind = result["meta"]["type"][0]
        values = [v for v in result.get(kind) or [] if v]
        if not values:
            continue
        found.setdefault("financialCurrency", values[-1].get("currencyCode"))
        if kind.endswith("OrdinarySharesNumber"):
            newest = (values[-1]["asOfDate"], values[-1]["reportedValue"]["raw"])
            found["shares"] = max(found.get("shares", ("", 0)), newest)
    if "shares" in found:
        found["sharesOutstanding"] = found.pop("shares")[1]
    return found


def _basics(ticker: str) -> dict:
    return parse_basics(_yahoo(
        f"/ws/fundamentals-timeseries/v1/finance/timeseries/{ticker}", symbol=ticker,
        type="quarterlyTotalAssets,annualTotalAssets,quarterlyOrdinarySharesNumber,"
             "annualOrdinarySharesNumber",
        period1=int(time.time()) - 3 * 366 * 86_400, period2=int(time.time())))


def _sector(ticker: str) -> str:
    if ticker in directory():
        return directory()[ticker][1]
    try:
        return next((q.get("sector") or "" for q in _quotes(ticker) if q["symbol"] == ticker), "")
    except DataError:
        return ""


_TABLES = ("ttm_income_stmt", "income_stmt", "quarterly_balance_sheet", "balance_sheet",
           "quarterly_income_stmt", "cashflow")


def _accounts(ticker: str, prices: dict) -> Company:
    """Earnings for the last twelve months and the latest balance sheet, or annual figures."""
    keyed = _with_key(ticker)
    try:
        source = yf.Ticker(ticker)
        with ThreadPoolExecutor(max_workers=3) as pool:  # yfinance keeps what it has fetched
            list(pool.map(lambda table: getattr(source, table), _TABLES))
        income = first_filled(source.ttm_income_stmt, source.income_stmt)
        balance = first_filled(source.quarterly_balance_sheet, source.balance_sheet)
        quarter, cash_flow = source.quarterly_income_stmt, source.cashflow
        annual = annual_figures(source.income_stmt, source.balance_sheet, cash_flow)
    except Exception as error:  # yfinance raises many different errors
        raise DataError(f"Could not fetch the accounts of {ticker}") from error
    if income is None and balance is None:
        raise DataError(f"Found no accounts for {ticker}")
    info = {**({} if keyed.get("financialCurrency") and keyed.get("sharesOutstanding")
               else _basics(ticker)), **keyed}
    info["currency"] = prices["currency"]
    info["currentPrice"] = prices["price"] or prices["close"][-1]
    info["longName"] = info.get("longName") or prices["name"] or directory().get(ticker, ("",))[0]
    info["sector"] = info.get("sector") or _sector(ticker)
    quote = MINOR_UNITS.get(info["currency"], info["currency"])
    fx = fx_rate(info.get("financialCurrency") or quote, quote)
    return build_company(ticker, info, income, balance, fx, cash_flow, annual, quarter,
                         _column(prices, "close", "1y"),
                         load_estimates(source, quote) if keyed else None)


def to_saved(company: Company) -> dict:
    return asdict(company)


def from_saved(raw: dict) -> Company:
    return Company(**raw | {"annual": tuple(AnnualFigures(**a) for a in raw["annual"]),
                            "reported": tuple((label, value) for label, value in raw["reported"])})


_FROM_ANALYSTS = ("net_income_this_year", "net_income_next_year", "target_low", "target_mean",
                  "target_high")


def _add_old_estimates(company: Company, ticker: str) -> Company:
    """Analyst figures from the last copy, when the source for them is closed."""
    if any(getattr(company, f) is not None for f in _FROM_ANALYSTS):
        return company
    copy = store.read(f"company-{ticker}")
    if copy is None or copy[0]["currency"] != company.currency:
        return company
    old = {f: copy[0][f] for f in _FROM_ANALYSTS if copy[0][f] is not None}
    day = copy[0].get("estimates_from") or copy[1].isoformat()
    return replace(company, **old, estimates_from=day) if old else company


def load_company(ticker: str) -> Company:
    """Accounts and today's price. The price is fresh also when the accounts are a saved copy."""
    prices = _series(ticker)
    try:
        company = from_saved(store.latest(
            f"company-{ticker}",
            [lambda: to_saved(_add_old_estimates(_accounts(ticker, prices), ticker))], (DataError,)))
    except DataError as error:
        raise DataError(f"{error}. Try again in a few minutes.") from error
    unit = 100 if prices["currency"] in MINOR_UNITS else 1
    stats = price_stats(_column(prices, "close", "1y"))
    return replace(
        company, price=(prices["price"] or prices["close"][-1]) / unit,
        low_52w=stats["low_52w"] / unit if stats else company.low_52w,
        high_52w=stats["high_52w"] / unit if stats else company.high_52w,
        volatility=stats.get("volatility", company.volatility))
