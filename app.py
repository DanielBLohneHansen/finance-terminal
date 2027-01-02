"""LH Markets, a finance terminal. Start with: streamlit run app.py"""

import json
from pathlib import Path

import streamlit as st

from screener import demo
from screener.formatting import number, percent
from screener.safety import https_link
from screener.yahoo import DataError
from views import (
    bond, company, dashboard, dcf, deal, derivatives, graph, holdings, layout, machine_learning,
    multiples, news, performance, portfolio, screening, search, stock_risk, world_rates,
)
from views.common import (
    DEFAULT_TICKER, DEMO, LIVE, active, go_to, is_live, load_closes, markdown_safe, saved_notice,
    start_fetching,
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

PAGE_LABELS = {f"{code} · {name}": code for code, (name, _, _) in PAGES.items()}


def command_options() -> list[str]:
    demos = [] if is_live() else [f"{name} · {ticker}" for ticker, name in demo.search("")]
    return [*PAGE_LABELS, *demos, *search.suggestions()]


def show_company(ticker: str) -> None:
    """Open the company, and change between real and fictional companies when needed."""
    st.session_state.source = DEMO if ticker in demo.COMPANIES else LIVE
    st.session_state.ticker = ticker
    st.session_state.others = []


def run_command() -> None:
    """A suggestion, or typed text such as "TOM.OL DCF", "DCF" or a company name."""
    state = st.session_state
    typed = (state.command or "")[:search.MAX_QUERY].strip()
    state.command, state.message, state.others = None, "", []
    if typed in PAGE_LABELS:
        state.page = PAGE_LABELS[typed]
        return
    if typed in search.suggestions():
        show_company(search.suggestions()[typed])
        return
    words = typed.split("·")[-1].split()
    if words and words[-1].upper() in PAGES:
        state.page = words.pop().upper()
    query = " ".join(words)
    if not query:
        return
    hits = [] if is_live() else demo.search(query)
    hits = hits or search.find(query)
    if not hits:
        state.message = search.NOT_FOUND.format(markdown_safe(query))
        return
    show_company(hits[0][0])
    if hits[0][0].split(".")[0] != query.upper().split(".")[0]:
        state.others = hits[1:5]


def change_source() -> None:
    st.session_state.ticker = DEFAULT_TICKER[st.session_state.source]
    st.session_state.others, st.session_state.message = [], ""
    st.session_state.only_demo = False


def open_demo() -> None:
    st.session_state.source = DEMO
    change_source()


def header(page: str) -> None:
    c = active()
    change = None
    try:
        closes = load_closes([c.ticker])[c.ticker].dropna()
        change = closes.iloc[-1] / closes.iloc[-2] - 1
    except (DataError, IndexError):
        pass
    color = "gray" if change is None else "green" if change >= 0 else "red"
    with st.container(horizontal=True, vertical_alignment="center"):
        if page:
            st.markdown(f"## {page}", width="content")
        st.markdown(f"### {markdown_safe(c.name)} · {c.ticker}", width="content")
        st.markdown(f"**{number(c.price, 2)} {c.currency}** :{color}[{percent(change, 2, sign=True)}] · "
                    f"{markdown_safe(c.sector)} · Market cap {number(c.market_cap)} million",
                    width="content")
        if c.ticker in holdings.tickers():
            st.button("In portfolio ›", key="btn_portfolio", type="tertiary", on_click=go_to,
                      args=("PORT",))
        else:
            st.button("+ Portfolio", key="btn_add", type="tertiary", on_click=holdings.add,
                      args=(c.ticker,))


def related_projects() -> str:
    """Links to the other projects. An address that is empty in links.json is not shown."""
    projects = json.loads((Path(__file__).parent / "links.json").read_text("utf-8"))
    lines = []
    for name, urls in projects.items():
        links = [f"[{label}]({https_link(urls[key])})" for key, label in
                 (("app", "app"), ("code", "code")) if https_link(urls.get(key))]
        if links:
            lines.append(f"{name}: {', '.join(links)}")
    return " · ".join(["Related projects", *lines]) if lines else ""


st.set_page_config(page_title="LH Markets", page_icon="📈", layout="wide",
                   initial_sidebar_state="collapsed")
st.html(layout.CSS)
state = st.session_state
state.setdefault("source", LIVE)
state.setdefault("ticker", DEFAULT_TICKER[state.source])
state.setdefault("page", "HOME")
if state.pop("use_demo", False):  # nothing answered on the first visit
    state.source, state.ticker = DEMO, DEFAULT_TICKER[DEMO]
    state.only_demo = True
if state.page == "HOME":
    start_fetching()
# Streamlit forgets fields that are not shown. This keeps the choices between pages.
for key in list(state):
    if not key.startswith(("btn_", "FormSubmitter")):  # the value of a button cannot be set
        state[key] = state[key]

state.shown = set()
with st.container(horizontal=True, vertical_alignment="center", key="top"):
    st.markdown("# LH Markets", width="content")
    st.selectbox("Search", command_options(), index=None, key="command", on_change=run_command,
                 accept_new_options=True, filter_mode="contains", label_visibility="collapsed",
                 placeholder="Search for a company or a page, for example Tomra or TOM.OL DCF")
    st.radio("Data source", [LIVE, DEMO], key="source", on_change=change_source, horizontal=True,
             label_visibility="collapsed", width="content", format_func={LIVE: "Real", DEMO: "Demo"}.get,
             help="Demo shows fictional companies. Real data is free and may be delayed.")
with st.container(horizontal=True, gap="small", key="codes"):
    for code, (name, _, _) in PAGES.items():
        st.button(code, key=f"btn_nav_{code}", help=name, on_click=go_to, args=(code,),
                  type="primary" if state.page == code else "secondary")
if state.get("message"):
    st.warning(state.message)
if state.get("others"):
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        st.caption("Other matches:", width="content")
        for ticker, _ in state.others:
            st.button(markdown_safe(search.label(ticker)), key=f"btn_other_{ticker}",
                      type="tertiary", on_click=show_company, args=(ticker,))
notice = st.empty()

title, render, about_company = PAGES[state.page]
try:
    with st.container(key="title"):
        heading = "" if state.page == "HOME" else f"{state.page}: {title}"
        if about_company:
            header(heading)
        else:
            st.markdown(f"## {heading}")
    with st.container(key="body"):
        render()
    state.opened = True
except (ValueError, DataError) as error:
    if isinstance(error, DataError) and is_live() and state.page == "HOME" and not state.get("opened"):
        state.use_demo = state.opened = True
        st.rerun()
    st.error(str(error))
    if is_live():
        st.button("Look around with fictional companies", key="btn_demo", on_click=open_demo)
if state.get("only_demo"):
    notice.info("The price source is not answering right now, so these companies are fictional. "
                "Everything works the same way. Choose Real at the top to try again.")
if is_live() and (saved := saved_notice()):
    notice.info(f"Last saved copy shown for {markdown_safe(saved)}. The live source did not answer.")
st.caption(" · ".join(filter(None, ["Made for learning, not investment advice.", related_projects()])))
