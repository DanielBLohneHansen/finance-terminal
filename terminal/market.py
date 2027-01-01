"""Prices, indices and suggested peers."""

from __future__ import annotations

import pandas as pd

INDICES = {
    "OSEBX.OL": "Oslo Børs (OSEBX)", "^GSPC": "S&P 500", "^IXIC": "Nasdaq", "^STOXX": "STOXX 600",
    "^OMX": "OMX Stockholm 30", "^FTSE": "FTSE 100", "^GDAXI": "DAX", "BZ=F": "Brent crude",
}
_BY_EXCHANGE = {"OL": "OSEBX.OL", "ST": "^OMX", "L": "^FTSE", "DE": "^GDAXI",
                "PA": "^STOXX", "CO": "^STOXX", "HE": "^STOXX", "AS": "^STOXX", "MI": "^STOXX"}
PERIODS = {"1M": 30, "3M": 91, "6M": 182, "1Y": 365, "3Y": 1096, "5Y": 1827}

_NORWAY = {
    "Energy": ("EQNR.OL", "AKRBP.OL", "VAR.OL", "SUBC.OL", "TGS.OL"),
    "Financial Services": ("DNB.OL", "STB.OL", "GJF.OL", "MING.OL"),
    "Consumer Defensive": ("MOWI.OL", "SALM.OL", "LSG.OL", "ORK.OL"),
    "Basic Materials": ("NHY.OL", "YAR.OL", "ELK.OL"),
    "Industrials": ("KOG.OL", "TOM.OL", "VEI.OL", "WAWI.OL"),
    "Communication Services": ("TEL.OL", "VEND.OL", "TELIA.ST", "TEL2-B.ST"),
    "Technology": ("NOD.OL", "ATEA.OL", "KIT.OL"),
}
_WORLD = {
    "Energy": ("XOM", "CVX", "SHEL.L", "TTE.PA"),
    "Financial Services": ("JPM", "BAC", "C", "GS"),
    "Consumer Defensive": ("PG", "KO", "PEP", "WMT"),
    "Consumer Cyclical": ("AMZN", "HD", "MCD", "NKE"),
    "Basic Materials": ("LIN", "FCX", "BHP", "RIO"),
    "Industrials": ("CAT", "GE", "HON", "DE"),
    "Communication Services": ("GOOGL", "META", "NFLX", "TMUS"),
    "Technology": ("AAPL", "MSFT", "NVDA", "AVGO"),
    "Healthcare": ("LLY", "JNJ", "MRK", "PFE"),
    "Utilities": ("NEE", "DUK", "SO", "AEP"),
    "Real Estate": ("PLD", "AMT", "EQIX", "SPG"),
}


def home_index(ticker: str) -> str:
    """The index the stock is naturally measured against."""
    return _BY_EXCHANGE.get(ticker.rsplit(".", 1)[1], "^GSPC") if "." in ticker else "^GSPC"


def suggested_peers(ticker: str, sector: str, count: int = 4) -> list[str]:
    table = _NORWAY if ticker.endswith(".OL") and sector in _NORWAY else _WORLD
    return [t for t in table.get(sector, ()) if t != ticker][:count]


def window(prices: pd.DataFrame, days: int) -> pd.DataFrame:
    """The last `days` calendar days."""
    return prices.loc[prices.index[-1] - pd.Timedelta(days=days):]


def rebase(prices: pd.DataFrame) -> pd.DataFrame:
    """All series start at 100 on the same day, so they can be compared."""
    common = prices.ffill().dropna()
    if common.empty:
        raise ValueError("The series have no days in common")
    return common / common.iloc[0] * 100
