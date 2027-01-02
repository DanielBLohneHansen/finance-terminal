import json
from datetime import date

import pandas as pd
import pytest
import requests

from screener.reports import NewsItem, Report
from screener.yahoo import DataError
from terminal import local_ai, market, rates, sentiment

DAY = date(2026, 12, 1)


def item(title, day=DAY):
    return NewsItem(day, title, "Test", "")


def test_norges_bank_table():
    curve = rates.parse_norges_bank(
        "TENOR;TIME_PERIOD;OBS_VALUE\n3M;2026-12-29;4.40\n10Y;2026-12-29;4.30\n"
        "3M;2026-12-30;4.41\n10Y;2026-12-30;4.36\n")
    assert curve.day == date(2026, 12, 30)
    assert curve.at(10) == pytest.approx(0.0436)
    assert curve.at(30) == pytest.approx(0.0436)  # flat beyond the longest maturity
    assert curve.change(10, 1) == pytest.approx(0.0006)
    assert curve.change(10, 100) is None


def test_treasury_table_joins_years_and_reads_months():
    head = 'Date,"1 Mo","1.5 Month","10 Yr"\n'
    curve = rates.parse_treasury([head + "12/31/2026,4.37,,5.21\n", head + "01/04/2027,4.30,,5.10\n"])
    assert curve.day == date(2027, 1, 4)
    assert curve.at(10) == pytest.approx(0.051)
    assert curve.latest.index[0] == pytest.approx(1 / 12)


def test_ecb_table():
    curve = rates.parse_ecb("DATA_TYPE_FM,TIME_PERIOD,OBS_VALUE\n"
                            "SR_2Y,2026-12-29,3.0\nSR_10Y,2026-12-29,3.4\n")
    assert curve.at(6) == pytest.approx(0.032)


def test_missing_year_file_is_only_accepted_in_january(monkeypatch):
    def get(url, **params):
        if "2027" in url:
            raise DataError("404")
        return "last year"

    monkeypatch.setattr(rates, "_get", get)
    assert rates._treasury_years(date(2027, 1, 1)) == ["last year"]
    with pytest.raises(DataError):
        rates._treasury_years(date(2027, 3, 1))


def test_rebase_starts_on_the_first_common_day():
    days = pd.date_range("2026-01-01", periods=3)
    table = market.rebase(pd.DataFrame({"a": [1, 2, 3], "b": [None, 10, 5]}, days))
    assert table.iloc[0].tolist() == [100, 100]
    assert table.iloc[-1].tolist() == [150, 50]


def test_peers_exclude_the_company():
    assert "EQNR.OL" not in market.suggested_peers("EQNR.OL", "Energy")
    assert market.home_index("EQNR.OL") == "OSEBX.OL"
    assert market.home_index("AAPL") == "^GSPC"


@pytest.mark.parametrize("title, label", [
    ("Selskapet øker utbyttet etter rekordresultat", "Positive"),
    ("Aksjen stuper etter svakt kvartal", "Negative"), ("Innkalling til generalforsamling", "Neutral")])
def test_word_list(title, label):
    assert sentiment.read([item(title)], None)[0].label == label


def test_model_reads_english_and_word_list_reads_norwegian():
    readings = sentiment.read([item("Shares plunge"), item("Aksjen øker og resultatet er bedre")],
                              lambda titles: dict.fromkeys(titles, -0.9))
    assert [r.method for r in readings] == [sentiment.FINBERT, sentiment.WORDS]
    assert readings[0].score == -0.9


def test_new_stories_count_most():
    old = sentiment.Reading(item("x", date(2026, 9, 1)), -1.0, "")
    new = sentiment.Reading(item("y"), 1.0, "")
    assert sentiment.overall([old, new], DAY) > 0.7
    assert sentiment.overall([], DAY) is None


class Answer:
    def __init__(self, content):
        self.content = content

    def raise_for_status(self):
        pass

    def json(self):
        return {"message": {"content": self.content}}


REPORT = Report("Quarterly report", "Q3", DAY, "", ("Revenue for the third quarter was 1,250 million kroner", "Outlook"))
POINT = {"text": "Growth is good", "source": "Page 1"}
GOOD = {"summary": "Revenue was 1 250 million.", "strengths": [POINT], "risks": [POINT] * 2,
        "questions": ["What now?", "Why?"]}


def test_local_review_flags_numbers_that_are_not_in_the_sources():
    sent = {}

    def post(url, **kwargs):
        sent.update(kwargs["json"])
        return Answer(json.dumps(GOOD | {"risks": [POINT, {"text": "Debt of 9 999", "source": "Page 2"}]}))

    review, unsupported = local_ai.review("Test", REPORT, [item("News")], "m", post)
    assert review.summary == GOOD["summary"]
    assert unsupported == ["9999"]
    assert "[Page 2]\nOutlook" in sent["messages"][1]["content"]


def test_prompt_leads_with_the_opening_and_skips_tables():
    table = " ".join(str(n) for n in range(300))
    report = Report("Quarterly report", "Q3", DAY, "", ("Good operations this quarter.", table))
    assert [n for n, _ in local_ai.opening_pages(report, 5000)] == [1]
    assert local_ai.opening_pages(report, 5) == []


def test_local_review_reports_failures():
    def down(url, **kwargs):
        raise requests.ConnectionError("down")

    for post in (down, lambda url, **kwargs: Answer("not json")):
        with pytest.raises(local_ai.AIError):
            local_ai.review("Test", REPORT, [], "m", post)
