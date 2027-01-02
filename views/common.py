"""Data loading, company selection and small helpers shared by the pages."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pandas as pd
import streamlit as st

from screener import demo, reports, signals, store, yahoo
from screener.credit import DISTRESS, GREY, SAFE, altman_z
from screener.formatting import DASH, number
from screener.models import Company
from screener.reports import NewsItem, Report
from terminal import market, rates, sentiment

from . import search

DEMO, LIVE = "Demo (fictional companies)", "Real companies"
ZONE_ICONS = {SAFE: "🟢", GREY: "🟡", DISTRESS: "🔴"}
HOUR = 3600
FRESH = 900  # seconds. Short, so that a source that was down is soon tried again
DEFAULT_TICKER = {LIVE: "EQNR.OL", DEMO: "NFI.DEMO"}
DEMO_INDEX = "INDEX"

cached_company = st.cache_data(ttl=FRESH, max_entries=100, show_spinner="Loading financials …")(
    yahoo.load_company)
cached_fx = st.cache_data(ttl=FRESH, max_entries=100, show_spinner=False)(yahoo.fx_rate)
cached_prices = st.cache_data(ttl=FRESH, max_entries=100, show_spinner="Loading prices …")(
    yahoo.price_history)
cached_volume = st.cache_data(ttl=FRESH, max_entries=50, show_spinner="Loading prices …")(
    yahoo.price_and_volume)
cached_news = st.cache_data(ttl=FRESH, max_entries=100, show_spinner="Reading news …")(reports.load_news)
cached_report = st.cache_data(ttl=24 * HOUR, max_entries=20, show_spinner="Reading the report …")(
    reports.load_report)
cached_curve = st.cache_data(ttl=HOUR, max_entries=100, show_spinner="Loading yields …")(
    rates.load_curve)
cached_ten_year = st.cache_data(ttl=HOUR, max_entries=100, show_spinner="Loading yields …")(
    rates.load_ten_year)


@st.cache_data(ttl=FRESH, max_entries=100, show_spinner="Loading prices …")
def _closes(symbols: tuple[str, ...]) -> pd.DataFrame:
    return yahoo.closes(list(symbols), "5y")


@st.cache_data(ttl=FRESH, max_entries=100, show_spinner="Loading companies …")
def _fetch_many(tickers: tuple[str, ...]) -> dict[str, Company | str]:
    """Several companies at once. Errors come back as text, so one company does not stop the rest."""
    def attempt(ticker: str) -> Company | str:
        try:
            return yahoo.load_company(ticker)
        except (ValueError, yahoo.DataError) as error:
            return str(error)

    with ThreadPoolExecutor(max_workers=3) as pool:
        return dict(zip(tickers, pool.map(attempt, tickers)))


@st.cache_data(ttl=FRESH, max_entries=100, show_spinner="Reading news …")
def _news_many(companies: tuple[tuple[str, str], ...]) -> dict[str, list[NewsItem] | None]:
    def attempt(pair: tuple[str, str]) -> list[NewsItem] | None:
        try:
            return reports.load_news(*pair)
        except yahoo.DataError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        return dict(zip((t for t, _ in companies), pool.map(attempt, companies)))


def go_to(code: str) -> None:
    st.session_state.page = code


def is_live() -> bool:
    return st.session_state.source == LIVE


def today() -> date:
    return date.today() if is_live() else demo.TODAY


def _shown(*names: str) -> None:
    """Note what this page uses, so that `saved_notice` can tell if any of it is a saved copy."""
    st.session_state.setdefault("shown", set()).update(names)


def saved_notice() -> str:
    """A line about saved copies on this page, or an empty string."""
    days: dict = {}
    for name in sorted(st.session_state.get("shown", ())):
        if day := store.SAVED.get(name):
            what = name.split("-", 1)[1]
            shown = rates.COUNTRIES[what] if name.startswith(("curve-", "yield-")) else what
            days.setdefault(day, []).append(search.name(shown))
    parts = []
    for day, names in sorted(days.items()):
        names = list(dict.fromkeys(names))
        more = f" and {len(names) - 3} more" if len(names) > 3 else ""
        parts.append(f"{', '.join(names[:3])}{more} ({day:%d %b %Y})")
    return "; ".join(parts)


def load(ticker: str) -> Company:
    _shown(f"company-{ticker}", f"prices-{ticker}")
    return cached_company(ticker) if is_live() else demo.COMPANIES[ticker]


def active() -> Company:
    """The company the terminal shows now."""
    return load(st.session_state.ticker)


def load_curve(country: str) -> rates.Curve:
    _shown(f"curve-{country}")
    return cached_curve(country) if is_live() else rates.demo_curve(country)


def risk_free(currency: str, years: float = 10) -> tuple[float, str]:
    """The government yield in the currency, and a line about where it comes from."""
    country = rates.CURRENCY_COUNTRY.get(currency, "US")
    if country in rates.CURVES:
        curve = load_curve(country)
        text = f"{rates.CURVES[country]}, {number(years)} years, {curve.source} {curve.day:%d %b %Y}"
        value = curve.at(years)
    else:
        _shown(f"yield-{country}")
        series = cached_ten_year(country)
        text = f"{rates.MONTHLY[country]}, 10 years, OECD through FRED {series.index[-1]:%b %Y}"
        value = float(series.iloc[-1])
    if currency not in rates.CURRENCY_COUNTRY:
        text += f" (no yield in {currency})"
    return value, text


def load_closes(symbols: list[str]) -> pd.DataFrame:
    """Adjusted closing prices, in each series' own currency."""
    _shown(*(f"prices-{s}" for s in symbols))
    if is_live():
        return _closes(tuple(symbols))
    prices = demo.price_history(list(demo.COMPANIES))
    prices[DEMO_INDEX] = market.rebase(prices).mean(axis=1)
    return prices[symbols]


def load_volume(ticker: str) -> pd.DataFrame:
    _shown(f"prices-{ticker}")
    return cached_volume(ticker) if is_live() else demo.price_and_volume(ticker)


def home_index(ticker: str) -> str:
    return market.home_index(ticker) if is_live() else DEMO_INDEX


def symbol_name(symbol: str) -> str:
    if symbol == DEMO_INDEX:
        return "Demo index"
    if not is_live() and symbol in demo.COMPANIES:
        return demo.COMPANIES[symbol].name
    return market.INDICES.get(symbol) or search.name(symbol)


def read_sentiment(items: list[NewsItem], wait: float = 2) -> list[sentiment.Reading]:
    """The demo uses the word list, so it works without downloads.

    The word list is also used when the model is not ready within `wait` seconds.
    """
    return sentiment.read(
        items, (lambda titles: sentiment.finbert_scores(titles, wait)) if is_live() else None)


@st.cache_data(ttl=FRESH, max_entries=100, show_spinner=False)
def _start_fetching(ticker: str) -> None:
    """Start everything the front page needs at once. The panels then wait for the same fetches."""
    def company() -> None:
        sector = yahoo.directory().get(ticker, ("", ""))[1]
        if sector:  # known in advance, so the peers need not wait for the company
            peers(sector)
        found = yahoo.load_company(ticker)
        if found.sector != sector:
            peers(found.sector)

    def peers(sector: str) -> None:
        for peer in market.suggested_peers(ticker, sector):
            start(lambda peer=peer: yahoo.load_company(peer))

    def start(job) -> None:
        def run() -> None:
            try:
                job()
            except (ValueError, yahoo.DataError):  # the panel shows the message
                pass
        threading.Thread(target=run, daemon=True).start()

    def news() -> None:
        name = yahoo.directory().get(ticker, ("",))[0] or yahoo.load_company(ticker).name
        sentiment.finbert_scores(
            [n.title for n in reports.load_news(ticker, name) if not reports.is_norwegian(n.title)], 0)

    yields = [lambda c=c: rates.load_curve(c) for c in rates.CURVES]
    yields += [lambda c=c: rates.load_ten_year(c) for c in rates.MONTHLY]
    for job in (company, news, *yields):
        start(job)


def start_fetching() -> None:
    if is_live():
        _start_fetching(st.session_state.ticker)


def to_currency(company: Company, currency: str) -> Company:
    if company.currency == currency:
        return company
    return company.in_currency(currency, cached_fx(company.currency, currency))


def load_many(tickers: list[str]) -> dict[str, Company | str]:
    _shown(*(f"{kind}-{t}" for t in tickers for kind in ("company", "prices")))
    if is_live():
        return _fetch_many(tuple(tickers))
    return {t: demo.COMPANIES[t] for t in tickers}


def load_news(company: Company) -> list[NewsItem]:
    _shown(f"news-{company.ticker}")
    if is_live():
        return cached_news(company.ticker, company.name)
    return demo.news(company.ticker)


def load_news_many(companies: list[Company]) -> dict[str, list[NewsItem] | None]:
    if is_live():
        return _news_many(tuple((c.ticker, c.name) for c in companies))
    return {c.ticker: demo.news(c.ticker) for c in companies}


def load_report(company: Company, annual: bool) -> Report | None:
    if is_live():
        return cached_report(company.ticker, annual)
    return None if annual else demo.report(company.ticker)


def pick_company(label: str, key: str, live_default: str, demo_default: str) -> str:
    """Search field with suggestions. Returns the ticker."""
    if is_live():
        return search.pick_one(label, f"{key}_live", live_default)
    options = dict(demo.search(""))
    return st.selectbox(label, options, index=list(options).index(demo_default),
                        format_func=options.get, key=f"{key}_demo")


def pick_tickers(label: str, key: str, live_default: list[str], demo_default: list[str]) -> list[str]:
    if is_live():
        return search.pick_many(st, label, f"{key}_live", live_default)
    names = dict(demo.search(""))
    return st.multiselect(label, names, demo_default, format_func=names.get, key=key)


def attempt(calculate):
    """Result and None, or None and the reason why it could not be calculated."""
    try:
        return calculate(), None
    except ValueError as error:
        return None, str(error)


def z_label(company: Company, model: str = 'Z"') -> str:
    z, _ = attempt(lambda: altman_z(company, model))
    return DASH if z is None else f"{ZONE_ICONS[z.zone]} {number(z.score, 2)} {z.zone}"


def metrics(items: list[tuple[str, str]], per_row: int = 8) -> None:
    """Key figures side by side. On narrow screens they wrap."""
    for start in range(0, len(items), per_row):
        with st.container(horizontal=True, key=f"metrics_{items[start][0]}"):
            for label, value in items[start:start + per_row]:
                st.metric(label, value, width="stretch")


def chart(container, figure, height: str = "content") -> None:
    """With height "stretch" the chart fills what is left of the panel."""
    container.plotly_chart(figure, theme=None, height=height, config={"displayModeBar": False})


def percent_input(container, label: str, default: float, key: str, low: float = 0.0,
                  high: float = 100.0, step: float = 1.0, help: str | None = None) -> float:
    """Number field in per cent. Returns the fraction."""
    return container.number_input(label, low, high, default, step, format="%g", key=key,
                                  help=help) / 100


def deal_warning(company: Company, items: list[NewsItem]) -> None:
    """Warn when the company already seems to be part of a deal."""
    found = signals.pending_deal(signals.scan_news(items), today())
    if found:
        link = f" [Read the filing]({found.url})" if found.url else ""
        st.warning(f"**{company.name} may be part of a pending deal.** "
                   f"{found.published:%d %b %Y}: \"{markdown_safe(found.excerpt)}\"{link}")


def markdown_safe(text: str) -> str:
    """Text from external sources is shown as text, not interpreted as formatting."""
    for character in "\\`*_[]<>$#|~":
        text = text.replace(character, "\\" + character)
    return text
