"""Finance terminal. Start with: streamlit run app.py"""

import json
from pathlib import Path

import streamlit as st

from screener import demo
from screener.formatting import number, percent
from screener.safety import https_link
from screener.yahoo import DataError
from views import (
    bond, company, dashboard, dcf, deal, derivatives, graph, holdings, machine_learning, multiples,
    news, performance, portfolio, screening, stock_risk, world_rates,
)
from views.common import (
    DEFAULT_TICKER, DEMO, LIVE, active, cached_search, go_to, is_live, load_closes, markdown_safe,
)

# Code: (name, page, whether the page is about the company at the top)
PAGES = {
    "HOME": ("Dashboard", dashboard.render, True),
    "DES": ("Company and credit", company.render, True),
    "CN": ("News and reports", news.render, True),
    "GP": ("Chart", graph.render, True),
    "RV": ("Multiples and total score", multiples.render, True),
    "DCF": ("WACC and DCF", dcf.render, True),
    "RISK": ("Stock risk", stock_risk.render, True),
    "ML": ("Machine learning: up or down", machine_learning.render, True),
    "WB": ("Government yields", world_rates.render, False),
    "YAS": ("Bond", bond.render, True),
    "MA": ("Acquisition", deal.render, False),
    "EQS": ("Screener", screening.render, False),
    "PORT": ("Portfolio", portfolio.render, False),
    "PERF": ("Performance", performance.render, False),
    "CDS": ("Credit derivatives", derivatives.render, False),
}

CSS = """<style>
.block-container {padding-top: 4rem; max-width: 1500px;}
[data-testid="stMetricValue"] {font-size: 1.35rem; white-space: normal;}
h1, h2, h3 {color: #ff9f1a !important; font-size: 1.15rem !important;}
</style>"""


def run_command() -> None:
    """Understand "EQNR.OL DCF", "DCF" or a company name."""
    state = st.session_state
    words = state.command.split()
    state.command, state.message = "", ""
    if not words:
        return
    if words[-1].upper() in PAGES:
        state.page = words.pop().upper()
    query = " ".join(words)
    if not query:
        return
    try:
        hits = cached_search(query) if is_live() else demo.search(query)
    except DataError as error:
        state.message = str(error)
        return
    exact = [t for t, _ in hits if t == query.upper()]
    if hits:
        state.ticker = (exact or [hits[0][0]])[0]
    else:
        state.message = (f'Could not find "{query}". Try the ticker with its exchange suffix, '
                         "such as EQNR.OL.")


def change_source() -> None:
    st.session_state.ticker = DEFAULT_TICKER[st.session_state.source]


def header() -> None:
    c = active()
    change = None
    try:
        closes = load_closes([c.ticker])[c.ticker].dropna()
        change = closes.iloc[-1] / closes.iloc[-2] - 1
    except (DataError, IndexError):
        pass
    color = "gray" if change is None else "green" if change >= 0 else "red"
    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown(f"### {markdown_safe(c.name)} · {c.ticker}", width="content")
        if c.ticker in holdings.tickers():
            st.button("In portfolio ›", key="btn_portfolio", type="tertiary", on_click=go_to,
                      args=("PORT",))
        else:
            st.button("+ Portfolio", key="btn_add", type="tertiary", on_click=holdings.add,
                      args=(c.ticker,))
    st.markdown(f"**{number(c.price, 2)} {c.currency}** :{color}[{percent(change, 2, sign=True)}] · "
                f"{markdown_safe(c.sector)} · Market cap {number(c.market_cap)} million")


def related_projects() -> None:
    """Links to the other projects. An address that is empty in links.json is not shown."""
    projects = json.loads((Path(__file__).parent / "links.json").read_text("utf-8"))
    lines = []
    for name, urls in projects.items():
        links = [f"[{label}]({https_link(urls[key])})" for key, label in
                 (("app", "app"), ("code", "code")) if https_link(urls.get(key))]
        if links:
            lines.append(f"{name}: {', '.join(links)}")
    if lines:
        st.caption("Related projects · " + " · ".join(lines))


st.set_page_config(page_title="Finance terminal", page_icon="📈", layout="wide",
                   initial_sidebar_state="collapsed")
st.markdown(CSS, unsafe_allow_html=True)
state = st.session_state
state.setdefault("source", DEMO)  # always works, also when Yahoo Finance is down
state.setdefault("ticker", DEFAULT_TICKER[state.source])
state.setdefault("page", "HOME")
# Streamlit forgets fields that are not shown. This keeps the choices between pages.
for key in list(state):
    if not key.startswith(("btn_", "FormSubmitter")):  # the value of a button cannot be set
        state[key] = state[key]

st.text_input("Command", key="command", on_change=run_command, label_visibility="collapsed",
              max_chars=80,
              placeholder="Search for a company or type a code, for example: EQNR.OL DCF")
with st.container(horizontal=True, gap="small"):
    for code, (name, _, _) in PAGES.items():
        st.button(code, key=f"btn_nav_{code}", help=name, on_click=go_to, args=(code,),
                  type="primary" if state.page == code else "secondary")
st.radio("Data source", [DEMO, LIVE], key="source", on_change=change_source, horizontal=True,
         label_visibility="collapsed",
         help="Real data is free and may be delayed. The first load can take half a minute.")
if state.get("message"):
    st.warning(state.message)

title, render, about_company = PAGES[state.page]
try:
    if about_company:
        header()
    if state.page != "HOME":
        st.markdown(f"## {state.page}: {title}")
    render()
except (ValueError, DataError) as error:
    st.error(str(error))
related_projects()
st.caption("Made for learning, not investment advice.")
