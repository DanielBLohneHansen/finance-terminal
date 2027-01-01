from datetime import date

import pytest

from screener import demo, reports
from screener.reports import NewsItem, about_company, html_to_pages, pick_attachment
from screener.signals import (
    DEAL, Signal, news_balance, number_in_text, pending_deal, scan_item, scan_news, scan_report,
)

DAY = date(2026, 12, 1)


def item(title, body="", official=True, day=DAY):
    return NewsItem(day, title, "Test", "", body, official)


def labels(*args, **kwargs):
    return [s.label for s in scan_item(item(*args, **kwargs))]


@pytest.mark.parametrize("text, expected", [
    ("Approvals received for the proposed merger with Saipem", DEAL),
    ("CADE approves the combination of Subsea7 and Saipem", DEAL),
    ("Guidance for full year 2026 revenue raised to approximately $8 billion",
     "Raised outlook"),
    ("Equinor updates 2026 production guidance following temporary shut-ins",
     "Lowered outlook"),
    ("Positive effect of USD 262 million from an impairment reversal", "Impairment reversed"),
    ("Subsea7 awarded contract extension offshore Norway", "New contract"),
    ("Selskapet gjennomfører en rettet emisjon", "Share issue"),
])
def test_rules(text, expected):
    assert labels(text) == [expected]


@pytest.mark.parametrize("text", [
    "The combination of our vessel and the technology will deliver high-quality data",
    "There were no impairments in the quarter",
    "Lock-up undertaking includes an exception for a takeover offer",
    "Notification of major holding",
])
def test_rules_do_not_overreact(text):
    assert labels(text) == []


def test_legal_boilerplate_is_ignored():
    body = ("Good quarter.\n\nForward-looking statements: risks include corruption, lawsuits "
            "and impairments.")
    assert labels("Results", body) == []


def test_media_contract_news_is_ignored():
    assert labels("Supplier wins Equinor contract", official=False) == []


def test_repeats_within_a_week_are_merged_and_old_news_fades():
    near = [item("TGS awarded contract", day=date(2026, 12, d)) for d in (1, 4)]
    assert len(scan_news(near)) == 1
    signal = Signal("Profit warning", -3, DAY, "", "", "")
    assert news_balance([signal], DAY) == -3
    assert news_balance([signal], date(2027, 3, 31)) == pytest.approx(-1.5)


def test_pending_deal_expires():
    found = scan_news([item("Proposed merger with Saipem")])
    assert pending_deal(found, date(2027, 1, 1))
    assert pending_deal(found, date(2027, 12, 1)) is None


def test_report_topics_have_page_numbers():
    found = {f.topic: f.page for f in scan_report(demo.report("HVS.DEMO"))}
    assert found["Change of control"] == 2
    assert found["Contingent liabilities and disputes"] == 3


@pytest.mark.parametrize("value, text, found", [
    (3872.0, "Total income USD million 3 872 3 682", True),
    (1731.2, "Revenues 1 731.2", True),
    (986.4, "Net profit 986 521", True),
    (986.4, "Net profit 1,986", False),
    (147216, "147,216", True),
    (147216, "147,2161", False),
])
def test_number_in_text(value, text, found):
    assert number_in_text(value, text) is found


def test_report_is_preferred_over_presentation():
    names = ["Q3_Presentation.pdf", "esef.zip", "Q3_Report.pdf"]
    chosen = pick_attachment([{"id": i, "name": n} for i, n in enumerate(names)])
    assert chosen["name"] == "Q3_Report.pdf"
    assert pick_attachment([{"id": 1, "name": "esef.zip"}]) is None


def test_english_version_is_preferred():
    def message(title):
        return {"title": title, "category": [{"id": reports.INTERIM}], "numbAttachments": 1,
                "publishedTime": "2026-10-28T06:00:00Z"}

    both = [message("Equinors resultater for tredje kvartal 2026"),
            message("Equinor third quarter 2026 results")]
    assert reports.pick_report_message(both, reports.INTERIM)["title"].endswith("results")


def test_about_company():
    assert about_company("Subsea7 wins approval", "Subsea 7 S.A.")
    assert not about_company("Oil stocks rise", "Equinor ASA")


def test_html_report_becomes_text():
    pages = html_to_pages("<style>x{}</style><p>Net&nbsp;income</p><script>1</script><p>5</p>")
    assert pages == ("Net income\n5",)


def test_same_story_from_several_sources_counts_once(monkeypatch):
    monkeypatch.setattr(reports, "newsweb_issuer", lambda ticker: None)
    monkeypatch.setattr(reports, "media_news", lambda name: [
        item("Test wins big"), item("Test wins big!"), item("Test loses")])
    assert [n.title for n in reports.load_news("T", "Test")] == ["Test wins big", "Test loses"]


@pytest.mark.parametrize("name, short", [
    ("AB Volvo (publ)", "Volvo"), ("Tele2 AB (publ)", "Tele2"), ("Equinor ASA", "Equinor")])
def test_short_name(name, short):
    assert reports.short_name(name) == short
