"""What happens when sources fail: the order, the saved copies and the messages."""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pandas as pd
import pytest
import requests

from screener import reports, store, yahoo
from screener.reports import NewsItem
from screener.yahoo import DataError, NotFound
from terminal import rates

CHART = {"chart": {"result": [{
    "meta": {"currency": "NOK", "longName": "Tomra Systems ASA", "regularMarketPrice": 101.0,
             "exchangeTimezoneName": "Europe/Oslo"},
    "timestamp": [1767250800, 1767337200, 1767366000, 1767596400],
    "indicators": {"quote": [{"close": [100.0, None, 102.0, 103.0], "volume": [5, 0, 7, None]}],
                   "adjclose": [{"adjclose": [90.0, None, 92.0, 93.0]}]}}]}}


def answer(monkeypatch, reply):
    """Let `reply(url, params)` stand in for the internet."""
    monkeypatch.setattr(yahoo, "download", lambda url, *a, **k: reply(url, k.get("params") or {}))


def refused(status):
    response = requests.Response()
    response.status_code = status
    return requests.HTTPError(response=response)


def test_chart_is_parsed_by_local_day_and_empty_days_are_left_out():
    data = yahoo.parse_chart(CHART)
    assert data["day"] == ["2026-01-01", "2026-01-02", "2026-01-05"]
    assert data["adjusted"] == [90.0, 92.0, 93.0] and data["volume"] == [5, 7, 0]
    with pytest.raises(NotFound):
        yahoo.parse_chart({"chart": {"result": None}})


def test_second_server_is_used_when_the_first_refuses(monkeypatch):
    asked = []

    def reply(url, params):
        asked.append(url)
        if "query1" in url:
            raise refused(429)
        return json.dumps(CHART).encode()

    answer(monkeypatch, reply)
    assert yahoo._series("TOM.OL")["price"] == 101.0
    assert ["query1" in u for u in asked] == [True, False] and not store.SAVED


def test_library_is_used_when_yahoo_refuses_directly(monkeypatch):
    monkeypatch.setattr(yahoo, "_library_prices", lambda symbol: {"price": 7.0})
    assert yahoo._series("NEW.OL") == {"price": 7.0}


def test_newest_copy_is_used_when_everything_is_down():
    data = yahoo._series("TOM.OL")
    assert data["name"] == "Tomra Systems ASA" and "prices-TOM.OL" in store.SAVED
    store.write(store.RECENT, "prices-TOM.OL", {"price": 1.0}, date(2100, 1, 1))
    yahoo._recent.clear()
    store._fetches.clear()
    assert yahoo._series("TOM.OL") == {"price": 1.0}
    assert store.SAVED["prices-TOM.OL"] == date(2100, 1, 1)


def test_damaged_copy_is_ignored():
    store.RECENT.mkdir()
    (store.RECENT / "x-1.json.gz").write_bytes(b"not gzip")
    assert store.read("x-1") is None


def test_old_copies_are_removed(monkeypatch):
    monkeypatch.setattr(store, "MAX_FILES", 3)
    for i in range(6):
        store._remember(f"x-{i}", i)
    assert len(list(store.RECENT.iterdir())) == 3


def test_names_cannot_leave_the_folder():
    assert store._path(store.RECENT, "prices-../../etc").parent == store.RECENT
    assert store._path(store.RECENT, "a^b") != store._path(store.RECENT, "a=b")


def test_no_new_attempts_for_a_while_after_a_refusal(monkeypatch):
    asked = []

    def reply(url, params):
        asked.append(url)
        raise refused(429)

    answer(monkeypatch, reply)
    yahoo._series("TOM.OL")
    yahoo._series("DNB.OL")
    assert len(asked) == 2  # both servers once


def test_unknown_ticker_and_silent_source_give_different_messages(monkeypatch):
    with pytest.raises(DataError, match="No source has prices"):
        yahoo._series("NEW.OL")
    yahoo._paused.clear()
    store._fetches.clear()

    def unknown(url, params):
        raise refused(404)

    answer(monkeypatch, unknown)
    with pytest.raises(DataError, match="Check the ticker"):
        yahoo._series("NEW.OL")
    assert "yahoo" not in yahoo._paused  # an unknown ticker is not a refusal


def test_company_from_saved_accounts_gets_the_fresh_price(monkeypatch):
    def reply(url, params):
        if "/chart/" in url:
            return json.dumps(CHART).encode()
        raise refused(429)

    answer(monkeypatch, reply)
    company = yahoo.load_company("TOM.OL")
    assert company.price == 101.0 and company.revenue > 10_000
    assert "company-TOM.OL" in store.SAVED and "prices-TOM.OL" not in store.SAVED


def test_saved_company_is_restored_unchanged():
    company = yahoo.from_saved(store.read("company-EQNR.OL")[0])
    assert yahoo.from_saved(json.loads(json.dumps(yahoo.to_saved(company)))) == company


def test_basics_come_without_a_session_key():
    raw = {"timeseries": {"result": [
        {"meta": {"type": ["quarterlyTotalAssets"]}, "quarterlyTotalAssets": [
            None, {"asOfDate": "2026-09-30", "currencyCode": "EUR", "reportedValue": {"raw": 5}}]},
        {"meta": {"type": ["annualOrdinarySharesNumber"]}, "annualOrdinarySharesNumber": [
            {"asOfDate": "2025-12-31", "currencyCode": "EUR", "reportedValue": {"raw": 290}}]},
        {"meta": {"type": ["quarterlyOrdinarySharesNumber"]}, "quarterlyOrdinarySharesNumber": [
            {"asOfDate": "2026-09-30", "currencyCode": "EUR", "reportedValue": {"raw": 295}}]},
        {"meta": {"type": ["annualTotalAssets"]}}]}}
    assert yahoo.parse_basics(raw) == {"financialCurrency": "EUR", "sharesOutstanding": 295}


def test_exchange_rates_per_hundred_and_through_the_krone(monkeypatch):
    text = ("BASE_CUR;UNIT_MULT;TIME_PERIOD;OBS_VALUE\nSEK;2;2026-01-02;1,050.50\n")
    assert yahoo.parse_norges_bank_fx(text)["close"] == [pytest.approx(10.505)]
    monkeypatch.setattr(yahoo, "_kroner", lambda currency, hour: pd.Series(
        {"USD": 10.0, "EUR": 12.0}[currency], index=pd.to_datetime(["2026-01-02"])))
    assert yahoo.fx_rate("EUR", "USD") == pytest.approx(1.2)
    assert yahoo.fx_rate("NOK", "USD") == pytest.approx(0.1)


@pytest.mark.parametrize("query, ticker", [
    ("TOM.OL", "TOM.OL"), ("tom.ol", "TOM.OL"), ("tom", "TOM.OL"), ("tomra", "TOM.OL"),
    ("Tomra Systems", "TOM.OL"), ("equinor", "EQNR.OL"), ("apple", "AAPL"), ("volvo", "VOLV-B.ST"),
    ("dnb", "DNB.OL"), ("kongsberg gruppen", "KOG.OL"), ("novo nordisk", "NOVO-B.CO")])
def test_companies_are_found_without_internet(query, ticker):
    assert yahoo.search(query)[0][0] == ticker


def test_exact_ticker_no_search_knows_is_still_tried(monkeypatch):
    def reply(url, params):
        return json.dumps(CHART if "/chart/NEW.OL" in url else {}).encode()

    answer(monkeypatch, reply)
    assert yahoo.search("new.ol") == [("NEW.OL", "Tomra Systems ASA")]


def test_one_news_source_is_enough(monkeypatch):
    item = NewsItem(date(2026, 1, 2), "Tomra wins", "Paper", "")
    monkeypatch.setattr(reports, "media_news", lambda name: [item])
    assert reports.load_news("TOM.OL", "Tomra") == [item]  # NewsWeb is down here

    def down(name):
        raise DataError("down")

    monkeypatch.setattr(reports, "media_news", down)
    assert reports.load_news("TOM.OL", "Tomra") == [item]  # the last copy
    with pytest.raises(DataError):
        reports.load_news("DNB.OL", "DNB")


def test_yields_have_saved_copies():
    for country in rates.CURVES:
        assert 0 < rates.load_curve(country).at(10) < 0.15
    for country in rates.MONTHLY:
        assert -0.02 < rates.load_ten_year(country).iloc[-1] < 0.15
    assert "curve-NO" in store.SAVED


def test_repository_has_only_open_data():
    from conftest import OPEN_DATA
    kinds = {p.name.split("-")[0] for p in OPEN_DATA.iterdir()}
    assert kinds == {"companies.csv", "README.md", "curve", "fx", "yield"}


def test_slow_source_is_not_waited_for_when_there_is_a_copy(monkeypatch):
    monkeypatch.setattr(store, "WITH_COPY", 0.05)
    go = threading.Event()

    def slow():
        go.wait(5)
        return "fresh"

    store.write(store.RECENT, "x-1", "old", date(2026, 1, 1))
    assert store.latest("x-1", [slow], (DataError,)) == "old" and "x-1" in store.SAVED
    go.set()
    store._fetches["x-1"].ready.wait(5)
    assert store.latest("x-1", [slow], (DataError,)) == "fresh" and "x-1" not in store.SAVED


def test_slow_source_without_a_copy_gives_up(monkeypatch):
    monkeypatch.setattr(store, "WITH_COPY", 0.01)
    monkeypatch.setattr(store, "WITHOUT_COPY", 0.01)
    go = threading.Event()
    with pytest.raises(DataError, match="too slow"):
        store.latest("x-1", [lambda: go.wait(5)], (DataError,))
    go.set()
    store._fetches["x-1"].ready.wait(5)


def test_same_content_is_fetched_once_for_everyone():
    asked = []

    def source():
        time.sleep(0.05)
        asked.append(1)
        return "fresh"

    with ThreadPoolExecutor(5) as pool:
        found = list(pool.map(lambda _: store.latest("x-1", [source], (DataError,)), range(5)))
    assert found == ["fresh"] * 5 and len(asked) == 1


def test_a_bug_in_a_source_is_not_hidden():
    with pytest.raises(ZeroDivisionError):
        store.latest("x-1", [lambda: 1 / 0], (DataError,))
