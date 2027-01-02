"""No test uses the internet, and none leaves files behind."""

import shutil
from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest
import requests
import yfinance as yf

from screener import demo, store, yahoo
from terminal import market
from tools.save_snapshot import TICKERS

OPEN_DATA = store.BUNDLED


@pytest.fixture(scope="session")
def earlier_visit(tmp_path_factory):
    """A folder with open data and invented prices and accounts, as after an earlier visit."""
    folder = tmp_path_factory.mktemp("saved")
    shutil.copytree(OPEN_DATA, folder, dirs_exist_ok=True)
    days = pd.bdate_range(end=date.today(), periods=1800)
    rng, companies = np.random.default_rng(1), list(demo.COMPANIES.values())
    common = rng.normal(0.0003, 0.008, len(days))
    for i, symbol in enumerate([*TICKERS, *market.INDICES]):
        prices = (100 * np.exp(np.cumsum(common + rng.normal(0, 0.012, len(days))))).round(4).tolist()
        currency = "NOK" if symbol.endswith(".OL") else "USD"
        name, sector = yahoo.directory().get(symbol, (symbol, ""))
        store.write(folder, f"prices-{symbol}", {
            "currency": currency, "price": prices[-1], "name": name,
            "day": [f"{d:%Y-%m-%d}" for d in days], "close": prices, "adjusted": prices,
            "volume": rng.integers(1_000, 9_000, len(days)).tolist()}, date.today())
        if symbol in TICKERS:
            store.write(folder, f"company-{symbol}", yahoo.to_saved(replace(
                companies[i % len(companies)], ticker=symbol, name=name, sector=sector,
                currency=currency)), date.today())
    return folder


@pytest.fixture(autouse=True)
def every_source_is_down(monkeypatch, tmp_path, earlier_visit):
    def down(*args, **kwargs):
        raise requests.ConnectionError("no connection")

    monkeypatch.setattr(requests, "request", down)
    monkeypatch.setattr(yf, "Ticker", down)
    monkeypatch.setattr(yf, "Search", down)
    monkeypatch.setattr(store, "BUNDLED", earlier_visit)
    monkeypatch.setattr(store, "RECENT", tmp_path / "recent")
    monkeypatch.setattr(store, "SAVED", {})
    monkeypatch.setattr(store, "_fetches", {})
    monkeypatch.setattr(yahoo, "_paused", {})
    monkeypatch.setattr(yahoo, "_recent", {})
    yahoo._kroner.cache_clear()
