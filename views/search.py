"""Finding companies by name. Suggestions come from a list in the app, the rest from Yahoo Finance."""

from __future__ import annotations

from functools import lru_cache

import streamlit as st

from screener import yahoo
from screener.safety import MAX_TICKERS, plain_name

MAX_QUERY = 80  # characters
NOT_FOUND = ('Could not find "{}". Try another spelling, or the ticker with its exchange suffix, '
             "such as EQNR.OL.")

cached_search = st.cache_data(ttl=900, max_entries=200, show_spinner="Searching …")(yahoo.search)


def find(query: str) -> list[tuple[str, str]]:
    """(ticker, name), the best match first."""
    hits = cached_search(query[:MAX_QUERY])
    names().update(hits)
    return hits


def names() -> dict[str, str]:
    """Names of companies found outside the built-in list."""
    return st.session_state.setdefault("found_names", {})


def name(ticker: str) -> str:
    known = yahoo.directory().get(ticker)
    return known[0] if known else names().get(ticker, ticker)


def label(ticker: str) -> str:
    return ticker if name(ticker) == ticker else f"{name(ticker)} · {ticker}"


@lru_cache(maxsize=1)
def suggestions() -> dict[str, str]:
    """Label to ticker for the built-in list, in alphabetical order."""
    listed = ((f"{company} · {ticker}", ticker) for ticker, (company, _) in yahoo.directory().items())
    return dict(sorted(listed, key=lambda item: item[0].casefold()))


def _ticker(typed: str) -> str | None:
    """The ticker for something chosen or typed. Leaves a message if there is none."""
    if typed in yahoo.directory() or typed in names():
        return typed
    hits = find(typed)
    if not hits:
        st.session_state.message = NOT_FOUND.format(plain_name(typed[:MAX_QUERY]))
        return None
    return hits[0][0]


def _resolve(key: str) -> None:
    """Replace typed text with tickers, before the page is drawn."""
    state = st.session_state
    state.message = ""
    if isinstance(state[key], list):
        found = [t for typed in state[key][:MAX_TICKERS] if (t := _ticker(typed))]
        state[key] = list(dict.fromkeys(found))
    else:
        state[key] = (_ticker(state[key]) if state[key] else None) or state.get(f"{key}_last")
    state[f"{key}_last"] = state[key]


def _options(chosen: list[str]) -> list[str]:
    return list(dict.fromkeys([*chosen, *suggestions().values()]))


def pick_one(text: str, key: str, default: str) -> str:
    state = st.session_state
    state.setdefault(key, default)
    state.setdefault(f"{key}_last", default)
    return st.selectbox(text, _options([state[key]]), format_func=label, key=key,
                        accept_new_options=True, filter_mode="contains", on_change=_resolve,
                        args=(key,), help="Type a name or a ticker.")


def pick_many(container, text: str, key: str, default: list[str], limit: int = MAX_TICKERS) -> list[str]:
    state = st.session_state
    state.setdefault(key, default)
    return container.multiselect(text, _options(state[key]), format_func=label, key=key,
                                 accept_new_options=True, filter_mode="contains",
                                 max_selections=limit, on_change=_resolve, args=(key,),
                                 placeholder="Type a name or a ticker")
