import json
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from screener import store, yahoo
from screener.demo import COMPANIES
from terminal import local_ai, sentiment
from views import common
from views.common import DEMO, LIVE

APP = str(Path(__file__).parent.parent / "app.py")
PAGES = ["HOME", "DES", "CN", "GP", "RV", "DCF", "RISK", "WB", "YAS", "MA", "EQS", "PORT", "CDS", "ML", "PERF"]


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """The tests use demo data, the word list and no local language model."""
    monkeypatch.setattr(sentiment, "finbert_scores", lambda titles, wait: {})
    monkeypatch.setattr(common, "_start_fetching", lambda ticker: None)
    monkeypatch.setattr(local_ai, "installed_models", lambda: [])


@pytest.fixture(autouse=True)
def empty_cache():
    st.cache_data.clear()


def run(page, source=DEMO):
    app = AppTest.from_file(APP, default_timeout=60)
    app.session_state["source"] = source
    app.session_state["page"] = page
    app.run()
    assert not app.exception
    return app


def type_in(box, text):
    """Type free text, which the test tools only support for the listed options."""
    box.options.append(text)
    return box.set_value(text).run()


def widget(items, label):
    return next(w for w in items if w.label == label)


def texts(elements):
    return " ".join(e.value for e in elements)


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders(page):
    run(page)


@pytest.mark.parametrize("page", ["HOME", "DES", "CN", "RV", "DCF", "RISK", "YAS", "ML"])
def test_every_demo_company(page):
    app = run(page)
    for ticker in COMPANIES:
        app.session_state["ticker"] = ticker
        app.run()
        assert not app.exception, ticker


@pytest.mark.parametrize("command, ticker, page", [
    ("FJD.DEMO DCF", "FJD.DEMO", "DCF"), ("wb", "NFI.DEMO", "WB"),
    ("havstrøm", "HVS.DEMO", "HOME"), ("does-not-exist gp", "NFI.DEMO", "GP"), ("  ", "NFI.DEMO", "HOME")])
def test_command_line(command, ticker, page):
    app = run("HOME")
    type_in(app.selectbox(key="command"), command)
    assert not app.exception
    assert (app.session_state["ticker"], app.session_state["page"]) == (ticker, page)
    assert ("Could not find" in texts(app.warning)) == command.startswith("does-not")


@pytest.mark.parametrize("typed, page", [
    ("TOM.OL", "HOME"), ("tomra", "HOME"), ("Tomra Systems ASA · TOM.OL", "HOME"), ("TOM.OL DCF", "DCF")])
def test_real_company_is_found_from_the_demo(typed, page):
    app = type_in(run("HOME").selectbox(key="command"), typed)
    assert not app.exception and not app.warning
    state = app.session_state
    assert (state["ticker"], state["source"], state["page"]) == ("TOM.OL", LIVE, page)


def test_page_suggestion_opens_the_page():
    app = run("HOME")
    app.selectbox(key="command").set_value("RISK · Stock risk").run()
    assert app.session_state["page"] == "RISK" and app.session_state["source"] == DEMO


def test_vague_search_offers_the_other_matches():
    app = type_in(run("HOME", LIVE).selectbox(key="command"), "kongsberg")
    others = [b for b in app.button if b.key.startswith("btn_other_")]
    assert others and not app.exception
    others[0].click().run()
    assert app.session_state["ticker"] == others[0].key.removeprefix("btn_other_")


@pytest.mark.parametrize("page", PAGES)
def test_every_page_works_with_all_sources_down(page):
    app = run(page, LIVE)
    # MA warns about the deal and CDS about the collateral. News has no copy in the repository.
    assert not app.error or page in ("MA", "CDS", "CN"), texts(app.error)
    if page != "CDS":
        assert "Last saved copy" in texts(app.info)


def test_first_visit_without_any_source_opens_the_demo(monkeypatch, tmp_path):
    for file in ("companies.csv", "curve-NO.json.gz", "curve-US.json.gz"):
        (tmp_path / file).write_bytes((store.BUNDLED / file).read_bytes())
    monkeypatch.setattr(store, "BUNDLED", tmp_path)
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception and not app.error
    assert app.session_state["source"] == DEMO and "fictional" in texts(app.info)
    app.radio(key="source").set_value(LIVE).run()  # asked for, so the reason is shown instead
    assert "No source has prices" in texts(app.error) and not app.exception
    app.button(key="btn_demo").click().run()
    assert app.session_state["source"] == DEMO and not app.error and not app.exception


def test_names_can_be_typed_in_the_portfolio():
    app = run("PORT", LIVE)
    box = app.multiselect(key="portfolio_live")
    box.set_value([*box.value, "tomra", "no such company"]).run()
    assert app.multiselect(key="portfolio_live").value[-1] == "TOM.OL"
    assert "Could not find" in texts(app.warning) and not app.exception


def test_wrong_name_keeps_the_last_company():
    app = type_in(run("MA", LIVE).selectbox(key="target_live"), "no such company")
    assert app.selectbox(key="target_live").value == "AKRBP.OL"
    app = type_in(app.selectbox(key="target_live"), "tomra")
    assert app.selectbox(key="target_live").value == "TOM.OL"


def test_dashboard_panels_open_their_pages():
    app = run("HOME")
    app.button(key="btn_Multiples_DCF").click().run()
    assert app.session_state["page"] == "DCF"


def test_bond_bought_below_par_yields_more_than_the_coupon():
    app = run("YAS")
    coupon = widget(app.number_input, "Coupon (%)").value
    widget(app.number_input, "Clean price (% of par)").set_value(90.0).run()
    shown = next(m.value for m in app.metric if m.label == "Yield to maturity")
    assert float(shown.rstrip("%")) > coupon + 1


def test_synergies_turn_the_deal_accretive():
    app = run("MA")
    assert "lowers earnings per share" in texts(app.error)
    widget(app.number_input, "Pre-tax synergies (m/year)").set_value(2000.0).run()
    assert "raises earnings per share" in texts(app.success)


def test_deal_page_rejects_overfunding():
    app = run("MA")
    widget(app.number_input, "Paid in stock (%)").set_value(100.0).run()
    assert "100%" in texts(app.error)


def test_pending_transaction_is_flagged():
    app = run("MA")
    assert "pending deal" not in texts(app.warning)
    widget(app.selectbox, "Target company").set_value("FJD.DEMO").run()
    assert "pending deal" in texts(app.warning)


def test_choices_survive_page_change():
    app = run("MA")
    widget(app.number_input, "Premium (%)").set_value(45.0).run()
    app.session_state["page"] = "DES"
    app.run()
    app.session_state["page"] = "MA"
    app.run()
    assert widget(app.number_input, "Premium (%)").value == 45


def test_zero_weights_and_empty_portfolio():
    app = run("EQS")
    for name in ("Credit", "Valuation", "EPS effect", "Profitability", "Growth", "News"):
        widget(app.number_input, name).set_value(0)
    app.run()
    assert "At least one weight" in texts(app.error)
    app = run("PORT")
    app.multiselect(key="portfolio").set_value([]).run()
    assert not app.exception


@pytest.mark.parametrize("view", ["Optimization", "SPO", "Risk", "Companies"])
def test_portfolio_views(view):
    app = run("PORT")
    app.session_state["portfolio_view"] = view
    app.run()
    assert not app.exception and not app.error


@pytest.mark.parametrize("strategy", ["max_sharpe", "min_cvar", "equal_weight"])
def test_proposed_weights_can_be_used(strategy):
    app = run("PORT")
    app.selectbox(key="strategy").set_value(strategy).run()
    wanted = [float(v.rstrip("%")) for v in app.dataframe[0].value["Proposal"]]
    app.button(key="btn_use_weights").click().run()
    assert not app.exception
    used = [float(v.rstrip("%")) for v in app.dataframe[0].value["Now"]]
    assert used == pytest.approx(wanted, abs=0.2)
    assert sum(used) == pytest.approx(100, abs=0.3)


def test_single_stock_portfolio_is_not_optimized():
    app = run("PORT")
    app.multiselect(key="portfolio").set_value(["NFI.DEMO"]).run()
    assert "at least two stocks" in texts(app.info)


def test_company_can_be_added_to_the_portfolio():
    app = run("DES")
    app.session_state["ticker"] = "BLS.DEMO"
    app.run()
    app.button(key="btn_add").click().run()
    app.button(key="btn_portfolio").click().run()
    assert not app.exception and app.session_state["page"] == "PORT"
    assert "BLS.DEMO" in app.multiselect(key="portfolio").value
    assert widget(app.number_input, "Blåskjær Shipping (%)").value == 25


def test_bid_shows_the_effect_on_the_portfolio():
    app = run("MA")
    shown = {m.label: m.value for m in app.metric}
    assert shown["Owners of Havstrøm Sjømat"].startswith("+")
    assert shown["Owners of Nordfjell Industri"].startswith("−")
    assert "Your portfolio" in shown
    widget(app.selectbox, "Target company").set_value("BLS.DEMO").run()
    app.button(key="btn_add_BLS.DEMO").click().run()
    assert not app.exception
    assert not [b for b in app.button if b.key.startswith("btn_add_")]


def test_thin_data_is_ranked_last():
    table = run("EQS").dataframe[0].value
    assert table["Company"].iloc[-1] == "Skagerbanken"  # a bank, lacks the credit numbers
    assert table["Total score"].iloc[:-1].is_monotonic_decreasing


def test_collateral_stress_responds_to_price_fall():
    app = run("CDS")
    assert "35.6bn" in texts(app.error)  # 45% of 79bn
    widget(app.number_input, "Price fall (%)").set_value(10.0).run()
    assert "7.9bn" in texts(app.success)


def test_source_failure_is_shown_not_raised(monkeypatch):
    def fail(*args, **kwargs):
        raise yahoo.DataError("the source is down")

    monkeypatch.setattr("views.common.cached_company", fail)
    app = AppTest.from_file(APP, default_timeout=60)
    app.session_state["source"] = LIVE
    app.session_state["opened"] = True  # the first visit opens the demo instead
    app.run()
    assert not app.exception
    assert "the source is down" in texts(app.error)


def test_peeking_is_shown_as_a_mistake():
    app = run("ML")
    app.toggle(key="ml_peek").set_value(True).run()
    assert "sign of a mistake" in texts(app.error)


def test_performance_follows_the_sliders():
    app = run("PERF")
    table = app.dataframe[0].value
    assert list(table["Strategy"])[0] == "Your portfolio" and len(table) == 5
    app.slider(key="perf_cost").set_value(0.5).run()
    costly = app.dataframe[0].value
    assert costly["Sharpe"][0] == table["Sharpe"][0]
    assert float(costly["Sharpe"][2].replace("−", "-")) < float(table["Sharpe"][2].replace("−", "-"))


def test_related_projects_show_only_filled_links(monkeypatch):
    def links(urls):
        text = json.dumps({"Case studies": urls})
        real = Path.read_text
        monkeypatch.setattr(Path, "read_text", lambda self, *a, **k:
                            text if self.name == "links.json" else real(self, *a, **k))
        return texts(run("CDS").caption)

    assert "Related projects" not in links({"app": "", "code": "javascript:alert(1)"})
    monkeypatch.undo()
    shown = links({"app": "https://a.streamlit.app", "code": ""})
    assert "Case studies: [app](https://a.streamlit.app)" in shown and "[code]" not in shown
