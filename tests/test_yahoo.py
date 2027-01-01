import pandas as pd
import pytest

from screener.yahoo import build_company, pick, retained_earnings


def frame(rows):
    return pd.DataFrame({pd.Timestamp("2024-12-31"): {k: v * 0.5 for k, v in rows.items()},
                         pd.Timestamp("2025-12-31"): rows})


INCOME = frame({"Total Revenue": 100e6, "Net Income": 10e6, "EBIT": 15e6})
BALANCE = frame({"Total Assets": 200e6, "Total Debt": 50e6})


def test_reporting_currency_is_converted_to_quote_currency():
    """Companies can report in USD and be listed in NOK."""
    info = {"currency": "NOK", "financialCurrency": "USD", "currentPrice": 250.0,
            "sharesOutstanding": 5e6}
    c = build_company("X.OL", info, INCOME, BALANCE, fx=10)
    assert c.currency == "NOK"
    assert c.net_income == pytest.approx(100)
    assert c.total_assets == pytest.approx(2000)
    assert c.price == 250  # the price is already in NOK
    assert c.eps == pytest.approx(20)


def test_pence_become_pounds():
    info = {"currency": "GBp", "financialCurrency": "GBP", "currentPrice": 500,
            "sharesOutstanding": 1e6}
    c = build_company("X.L", info, INCOME, BALANCE)
    assert (c.price, c.currency) == (5, "GBP")


def test_pick_uses_latest_period_and_handles_missing():
    assert pick(BALANCE, "Does not exist", "Total Assets") == 200
    assert pick(BALANCE, "Does not exist") is None
    assert pick(None, "Total Assets") is None


def test_retained_earnings_fallback_is_flagged():
    parts = {"Common Stock Equity": 90e6, "Capital Stock": 10e6, "Additional Paid In Capital": 30e6}
    value, note = retained_earnings(frame(parts))
    assert value == 50 and note
    assert retained_earnings(frame({"Retained Earnings": 7e6})) == (7, "")
    assert retained_earnings(frame({"Common Stock Equity": 90e6})) == (None, "")
