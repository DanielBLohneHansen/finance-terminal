"""News and reports: what has happened, and what must be checked before a bid?"""

import re

import pandas as pd
import streamlit as st

from screener import charts
from screener.formatting import number
from screener.signals import news_balance, number_in_text, scan_news, scan_report
from terminal import local_ai, sentiment

from .common import (
    active, chart, deal_warning, load_news, load_report, markdown_safe, metrics, read_sentiment,
    today,
)


def _link_column() -> dict:
    return {"Link": st.column_config.LinkColumn(display_text="Open")}


def _points(title: str, points: list[local_ai.Point]) -> None:
    st.markdown(f"**{title}**")
    for p in points:
        text = re.sub(r"\s*\((Page|\d{1,2} )[^)]*\)", "", p.text)  # the source is shown after the point
        st.markdown(f"- {markdown_safe(text)} ({markdown_safe(p.source)})")
    if not points:
        st.caption("No findings.")


def _ai_review(company, report, items) -> None:
    models = local_ai.installed_models()
    if not models:
        st.markdown("**Only on your own machine.** An open language model can read the report and the news, and "
                    "write a summary with strengths, risks and questions to ask. It is free and runs locally, "
                    "so it is switched off on the web.")
        st.caption(f"Start the app on your own machine, install Ollama from ollama.com and run "
                   f"`ollama pull {local_ai.MODEL}`.")
        return
    st.caption("An open language model reads the news and the most important pages of the report. It is "
               "free, and nothing leaves the machine. It can take a few minutes.")
    default = models.index(local_ai.MODEL) if local_ai.MODEL in models else 0
    model = st.selectbox("Model", models, index=default, key="ai_model")
    key = f"review_{company.ticker}_{report.title if report else ''}_{model}"
    if st.button("Make a review", key="btn_review", disabled=not (report or items)):
        try:
            with st.spinner("The model is reading …"):
                st.session_state[key] = local_ai.review(company.name, report, items, model)
        except local_ai.AIError as error:
            st.error(str(error))
    if key not in st.session_state:
        return
    review, unsupported = st.session_state[key]
    if unsupported:
        st.warning("These numbers are not found in the sources: " + ", ".join(unsupported))
    st.write(markdown_safe(review.summary))
    left, right = st.columns(2)
    with left:
        _points("Strengths", review.strengths)
    with right:
        _points("Risk", review.risks)
    st.markdown("**Questions to ask**")
    for question in review.questions:
        st.markdown(f"- {markdown_safe(question)}")


def _sentiment(items) -> None:
    with st.spinner("Reading the headlines with FinBERT …"):
        readings = read_sentiment(items, wait=20)
    score = sentiment.overall(readings, today())
    if score is None:
        st.info("No news to read.")
        return
    left, right = st.columns([1, 3])
    left.metric("Sentiment now", sentiment.describe(score), number(score, 2, sign=True),
                delta_color="off")
    used = {r.method for r in readings}
    left.caption(f"From -1 to 1. Read with {' and '.join(sorted(used)).lower()
                 .replace('finbert', 'FinBERT')}. New stories count most.")
    table = pd.DataFrame({"day": pd.to_datetime([r.item.published for r in readings]),
                          "score": [r.score for r in readings]})
    weekly = table.groupby(table["day"].dt.to_period("W").dt.start_time)["score"].agg(
        ["mean", "count"])
    chart(right, charts.sentiment_bars(list(weekly.index), list(weekly["mean"]),
                                       [f"{n} stories" for n in weekly["count"]]))
    with st.container():
        st.dataframe(pd.DataFrame([{
            "Date": r.item.published, "Sentiment": r.label, "Score": r.score,
            "Title": r.item.title, "Source": r.item.source, "Read with": r.method,
            "Link": r.item.url or None} for r in readings]), hide_index=True, row_height=28, placeholder="–",
            column_config=_link_column() | {
                "Date": st.column_config.DateColumn(format="D MMM YYYY"),
                "Score": st.column_config.NumberColumn(format="%.2f")})


def render() -> None:
    company = active()
    items = load_news(company)
    found = scan_news(items)
    deal_warning(company, items)

    mood, events, latest, review = st.tabs(["Sentiment", "Events last year", "Latest report",
                                            "AI review"])
    with mood:
        _sentiment(items)
    with events:
        metrics([
            ("Stories read", number(len(items))),
            ("Positive findings", number(sum(s.weight > 0 for s in found))),
            ("Negative findings", number(sum(s.weight < 0 for s in found))),
            ("News balance", number(news_balance(found, today()), 1, sign=True)),
        ])
        if found:
            marks = {1: "▲ Positive", 0: "● Neutral", -1: "▼ Negative"}
            st.dataframe(pd.DataFrame([{
                "Date": s.published, "Finding": s.label,
                "Direction": marks[(s.weight > 0) - (s.weight < 0)],
                "Excerpt": s.excerpt, "Source": s.source, "Link": s.url or None,
            } for s in found]), hide_index=True, row_height=28, placeholder="–",
                column_config=_link_column() | {"Date": st.column_config.DateColumn(
                    format="D MMM YYYY"), "Excerpt": st.column_config.TextColumn(width="large")})
        else:
            st.info("None of the rules matched the news.")

    with latest:
        annual = st.radio("Report", ["Quarterly report", "Annual report"], horizontal=True,
                          label_visibility="collapsed", key="report_kind") == "Annual report"
        report = load_report(company, annual)
        if report is None:
            st.info("Could not find the report. The sources cover Oslo Børs and companies that report to "
                    "the US SEC.")
        else:
            link = f" · [Open the source]({report.url})" if report.url else ""
            unread = f" · {report.unreadable} pages without readable text" if report.unreadable else ""
            st.caption(f"{markdown_safe(report.title)} · {report.published:%d %b %Y} · "
                       f"{len(report.pages)} pages{unread}{link}")
            if not annual and report.url and company.reported:
                checks = [(name, number_in_text(value, report.text))
                          for name, value in company.reported if abs(value) >= 100]
                if checks:
                    st.write("**Yahoo figures checked against the report:** " + ", ".join(
                        f"{name.lower()} {'✓ found' if ok else '– not found'}"
                        for name, ok in checks) + ".")
                    st.caption("\"Not found\" means that the number is not in the report in the same form. "
                               "This can be due to a different definition, rounding or errors at Yahoo.")
            findings = scan_report(report)
            if findings:
                st.markdown("\n".join(
                    f"- **{f.topic}**, page {f.page}: {markdown_safe(f.excerpt)}" for f in findings))
                st.caption("The excerpts show where the topic is mentioned. They do not replace reading the report.")
    with review:
        _ai_review(company, report, items)
