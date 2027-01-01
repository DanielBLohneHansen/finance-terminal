"""Price loading: Yahoo Finance, a CSV file, or a bundled demo data set."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def clean_prices(prices: pd.DataFrame, max_missing: float = 0.05) -> pd.DataFrame:
    """Validate prices and align all assets on dates where every one has a price."""
    prices = prices.sort_index()
    if prices.columns.duplicated().any():
        raise ValueError("The same ticker appears more than once.")
    empty = prices.columns[prices.isna().all()].tolist()
    if empty:
        raise ValueError(f"No prices found for: {', '.join(empty)}")
    missing = prices.isna().mean()
    sparse = missing[missing > max_missing]
    if not sparse.empty:
        listed = ", ".join(f"{t} ({m:.0%})" for t, m in sparse.items())
        raise ValueError(
            f"Too many missing prices: {listed}. Remove them or use a later start date."
        )
    prices = prices.dropna()
    if (prices <= 0).any().any():
        raise ValueError("Prices must be positive.")
    if prices.shape[1] < 2:
        raise ValueError("At least two assets are needed.")
    return prices.astype(float)


def load_yahoo(tickers: list[str], start: str, end: str | None = None) -> pd.DataFrame:
    """Download prices adjusted for dividends and splits."""
    import yfinance as yf

    suffixes = {t.rsplit(".", 1)[1] if "." in t else "" for t in tickers}
    if len(suffixes) > 1:
        warnings.warn(
            "Tickers come from different exchanges. Prices are in local currency, "
            "so currency risk is not included.",
            stacklevel=2,
        )
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        raise ValueError("Yahoo Finance returned no data. Check tickers and network.")
    return clean_prices(raw["Close"].reindex(columns=tickers))


def load_csv(path: str, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """Read a CSV with dates in the first column and one price column per asset."""
    prices = pd.read_csv(path, index_col=0, parse_dates=True).sort_index()
    return clean_prices(prices.loc[start:end])


def load_demo(start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """Adjusted prices for 20 large US stocks, 1990-2022, shipped with skfolio."""
    try:
        from skfolio.datasets import load_sp500_dataset
    except ImportError as exc:
        raise ImportError('The demo needs skfolio: pip install -e ".[demo]"') from exc
    return clean_prices(load_sp500_dataset().sort_index().loc[start:end])


def to_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple daily returns."""
    returns = prices.pct_change().iloc[1:]
    if not np.isfinite(returns.to_numpy()).all():
        raise ValueError("Returns contain invalid values.")
    return returns
