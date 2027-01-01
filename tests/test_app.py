import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from screener import yahoo
from screener.demo import COMPANIES
from terminal import local_ai, sentiment
from views.common import DEMO, LIVE

APP = str(Path(__file__).parent.parent / "app.py")
PAGES = ["HOME", "DES", "CN", "GP", "RV", "DCF", "RISK", "WB", "YAS", "MA", "EQS", "PORT", "CDS", "ML", "PERF"]


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """The tests use demo data, the word list and no local language model."""
    monkeypatch.setattr(sentiment, "load_finbert", lambda: None)
    monkeypatch.setattr(local_ai, "installed_models", lambda: [])


def run(page):
    app = AppTest.from_file(APP, default_timeout=60)
    app.session_state["source"] = DEMO
    app.session_state["page"] = page
    app.run()
    assert not app.exception
    return app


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
    app.text_input(key="command").set_value(command).run()
    assert not app.exception
    assert (app.session_state["ticker"], app.session_state["page"]) == (ticker, page)
    assert ("Could not find" in texts(app.warning)) == command.startswith("does-not")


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


@pytest.mark.parametrize("view", ["Optimization", "Risk", "Companies"])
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
