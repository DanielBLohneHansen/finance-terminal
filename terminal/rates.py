"""Government yields: risk-free rate per country and maturity.

The sources are open and need no key: Norges Bank, US Treasury, ECB and FRED.
All yields are fractions (0.04 = 4%), and maturities are in years.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests

from screener import store
from screener.safety import download
from screener.yahoo import DataError


NORGES_BANK = "https://data.norges-bank.no/api/data/GOVT_GENERIC_RATES/B"
TREASURY = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
            "daily-treasury-rates.csv/{year}/all")
ECB = "https://data-api.ecb.europa.eu/service/data/YC/B.U2.EUR.4F.G_N_A.SV_C_YM.{tenors}"
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv"

CURVES = {"NO": "Norway", "US": "USA", "EU": "Euro area"}
# Ten-year yield from the OECD through FRED. Monthly, so it lags a little.
MONTHLY = {"SE": "Sweden", "DK": "Denmark", "DE": "Germany", "GB": "United Kingdom",
           "JP": "Japan", "CH": "Switzerland"}
COUNTRIES = CURVES | MONTHLY
CURRENCY_COUNTRY = {"NOK": "NO", "USD": "US", "EUR": "EU", "SEK": "SE", "DKK": "DK",
                    "GBP": "GB", "JPY": "JP", "CHF": "CH"}


@dataclass(frozen=True)
class Curve:
    country: str
    source: str
    history: pd.DataFrame  # one row per day, one column per maturity

    @property
    def day(self) -> date:
        return self.history.index[-1].date()

    @property
    def latest(self) -> pd.Series:
        return self.history.iloc[-1].dropna()

    def at(self, years: float) -> float:
        """The yield for a maturity, linear between the points and flat outside."""
        points = self.latest
        return float(np.interp(years, points.index, points))

    def change(self, years: float, days: int) -> float | None:
        """Change in the yield over the last `days` calendar days."""
        if years not in self.history:
            return None
        series = self.history[years].dropna()
        before = series.loc[: series.index[-1] - pd.Timedelta(days=days)]
        return None if before.empty else float(series.iloc[-1] - before.iloc[-1])


def _get(url: str, **params) -> str:
    try:
        return download(url, timeout=8, params=params).decode("utf-8-sig")
    except (requests.RequestException, UnicodeDecodeError) as error:
        raise DataError(f"The yield source did not answer as expected: {error}") from error


def _curve(country: str, source: str, table: pd.DataFrame) -> Curve:
    table = (table.apply(pd.to_numeric, errors="coerce") / 100).sort_index()
    table = table[sorted(table.columns)].dropna(how="all")
    if table.empty:
        raise DataError(f"Found no yields for {CURVES.get(country, country)}")
    return Curve(country, source, table)


def _tenor_years(tenor: str) -> float:
    return int(tenor[:-1]) / (12 if tenor.endswith("M") else 1)


def parse_norges_bank(text: str) -> Curve:
    raw = pd.read_csv(io.StringIO(text), sep=";", decimal=".")
    raw = raw.assign(years=raw["TENOR"].map(_tenor_years),
                     day=pd.to_datetime(raw["TIME_PERIOD"]))
    table = raw.pivot_table(index="day", columns="years", values="OBS_VALUE", aggfunc="last")
    return _curve("NO", "Norges Bank", table)


def parse_treasury(texts: list[str]) -> Curve:
    frames = []
    for text in texts:
        raw = pd.read_csv(io.StringIO(text))
        if raw.empty:
            continue
        raw.index = pd.to_datetime(raw.pop("Date"), format="%m/%d/%Y")
        keep = {c: int(c.split()[0]) / (12 if "Mo" in c else 1)
                for c in raw.columns if c.split()[0].isdigit()}
        frames.append(raw[list(keep)].rename(columns=keep))
    if not frames:
        raise DataError("Found no yields for the US")
    return _curve("US", "US Treasury", pd.concat(frames))


def parse_ecb(text: str) -> Curve:
    raw = pd.read_csv(io.StringIO(text))
    raw = raw.assign(years=raw["DATA_TYPE_FM"].str.removeprefix("SR_").map(_tenor_years),
                     day=pd.to_datetime(raw["TIME_PERIOD"]))
    table = raw.pivot_table(index="day", columns="years", values="OBS_VALUE", aggfunc="last")
    return _curve("EU", "ECB, government bonds rated AAA", table)


def _treasury_years(today: date) -> list[str]:
    """Last year and this year. This year's file does not exist before the first trading day."""
    def fetch(year: int) -> str:
        return _get(TREASURY.format(year=year), type="daily_treasury_yield_curve",
                    field_tdr_date_value=year, _format="csv")

    texts = [fetch(today.year - 1)]
    try:
        texts.append(fetch(today.year))
    except DataError:
        if today.month > 1:
            raise
    return texts


def _fetch_curve(country: str) -> Curve:
    """Daily yield curve for Norway, the US or the euro area, about one year back."""
    today = date.today()
    start = (today - timedelta(days=400)).isoformat()
    if country == "NO":
        return parse_norges_bank(_get(NORGES_BANK, format="csv", startPeriod=start, locale="en"))
    if country == "US":
        return parse_treasury(_treasury_years(today))
    if country == "EU":
        tenors = "+".join(f"SR_{t}" for t in ("3M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y"))
        return parse_ecb(_get(ECB.format(tenors=tenors), startPeriod=start, format="csvdata"))
    raise DataError(f"No daily yield curve for {country}")


def load_curve(country: str) -> Curve:
    """The curve from the source, or the last saved copy if the source is down."""
    def fetch() -> dict:
        curve = _fetch_curve(country)
        rows = curve.history.round(6).astype(object).where(curve.history.notna(), None)
        return {"source": curve.source, "day": [f"{d:%Y-%m-%d}" for d in rows.index],
                "years": [float(y) for y in rows.columns], "yields": rows.values.tolist()}

    raw = store.latest(f"curve-{country}", [fetch], (DataError,))
    return Curve(country, raw["source"], pd.DataFrame(
        raw["yields"], index=pd.to_datetime(raw["day"]), columns=raw["years"], dtype=float))


def parse_fred(text: str) -> pd.Series:
    raw = pd.read_csv(io.StringIO(text), index_col=0, parse_dates=True, na_values=".")
    return raw.iloc[:, 0].dropna() / 100


def load_ten_year(country: str) -> pd.Series:
    """Monthly ten-year yield for countries without a daily curve here."""
    def fetch() -> dict:
        series = parse_fred(_get(FRED, id=f"IRLTLT01{country}M156N")).iloc[-120:]
        if series.empty:
            raise DataError(f"Found no yield for {country}")
        return {"day": [f"{d:%Y-%m-%d}" for d in series.index], "yield": series.tolist()}

    raw = store.latest(f"yield-{country}", [fetch], (DataError,))
    return pd.Series(raw["yield"], index=pd.to_datetime(raw["day"]), dtype=float)


def demo_curve(country: str) -> Curve:
    """A fictional curve, so the app works offline."""
    level = {"NO": 3.9, "US": 4.2, "EU": 2.7}[country]
    days = pd.bdate_range(end="2026-12-18", periods=260)
    drift = np.cumsum(np.random.default_rng(ord(country[0])).normal(0, 0.03, len(days)))
    drift -= drift[-1]
    slope = {0.25: 0.15, 1: 0.0, 2: -0.1, 3: -0.1, 5: 0.0, 7: 0.1, 10: 0.2, 30: 0.5}
    return Curve(country, "Fictional", pd.DataFrame(
        {years: (level + add + drift) / 100 for years, add in slope.items()}, index=days))
