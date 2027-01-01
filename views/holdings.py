"""The portfolio the user has set up. Shared by the portfolio, deal and company pages."""

from __future__ import annotations

import streamlit as st

from screener import demo
from screener.safety import parse_tickers

from .common import is_live

LIVE_DEFAULT = "EQNR.OL, DNB.OL, MOWI.OL, TEL.OL"
DEMO_DEFAULT = ["NFI.DEMO", "FJD.DEMO", "HVS.DEMO", "SKB.DEMO"]


def tickers() -> list[str]:
    state = st.session_state
    if not is_live():
        return list(state.get("portfolio", DEMO_DEFAULT))
    raw = state.get("portfolio_live", LIVE_DEFAULT)
    return parse_tickers(raw)[0]


def weight_key(ticker: str) -> str:
    return f"w_{ticker}"


def weights() -> dict[str, float]:
    """Share per stock. Sums to 1, or is empty."""
    owned = tickers()
    raw = {t: float(st.session_state.get(weight_key(t), 100 / len(owned))) for t in owned}
    total = sum(raw.values())
    return {t: w / total for t, w in raw.items()} if total > 0 else {}


def value() -> float:
    return st.session_state.get("portfolio_value", 1_000_000)


def set_weights(new: dict[str, float]) -> None:
    for ticker, weight in new.items():
        st.session_state[weight_key(ticker)] = round(100 * weight, 1)


def add(ticker: str) -> None:
    """Add a stock with the average weight of the others."""
    owned = tickers()
    if ticker in owned:
        return
    state = st.session_state
    current = [float(state.get(weight_key(t), 100 / len(owned))) for t in owned]
    for t, w in zip(owned, current):
        state[weight_key(t)] = round(w, 1)
    state[weight_key(ticker)] = round(sum(current) / len(current), 1) if owned else 100.0
    if is_live():
        state["portfolio_live"] = ", ".join([*owned, ticker])
    else:
        state["portfolio"] = [*owned, ticker]


def name(ticker: str) -> str:
    return ticker if is_live() else demo.COMPANIES[ticker].name
