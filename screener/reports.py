"""Exchange filings, news and reports.

Oslo Børs NewsWeb is the main source for Norwegian companies. For companies that report to
the SEC, 10-K, 10-Q and 20-F filings are found through Yahoo Finance, as is media coverage.
"""

from __future__ import annotations

import html
import io
import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from urllib.parse import urlparse

import requests
import yfinance as yf
from pypdf import PdfReader

from . import store
from .safety import download, https_link
from .yahoo import DataError, yahoo_search

NEWSWEB_API = "https://api3.oslo.oslobors.no/v1/newsreader"
NEWSWEB_PAGE = "https://newsweb.oslobors.no/message/{}"
SEC_HOST = "cdn.yahoofinance.com"
MAX_PAGES = 400

ANNUAL, INTERIM = 1001, 1002  # NewsWeb categories
# Routine filings that say nothing about operations.
ROUTINE = {1003, 1004, 1007, 1008, 1101, 1102, 1105, 1201, 1205, 1206}
SEC_FORMS = {"10-K": "Annual report", "20-F": "Annual report", "10-Q": "Quarterly report"}


@dataclass(frozen=True)
class NewsItem:
    published: date
    title: str
    source: str
    url: str
    body: str = ""
    official: bool = False  # exchange filing from the company, not media coverage

    def __post_init__(self):
        object.__setattr__(self, "url", https_link(self.url))


@dataclass(frozen=True)
class Report:
    kind: str                # "Annual report" or "Quarterly report"
    title: str
    published: date
    url: str
    pages: tuple[str, ...]   # text per page

    def __post_init__(self):
        object.__setattr__(self, "url", https_link(self.url))

    @property
    def unreadable(self) -> int:
        """Pages without text, such as images or pages that could not be read."""
        return sum(not page.strip() for page in self.pages)

    @property
    def text(self) -> str:
        return "\n".join(self.pages)


# --- Oslo Børs NewsWeb --------------------------------------------------------

def _newsweb(path: str, **params) -> dict:
    try:
        # The API uses POST for read-only lookups too.
        return json.loads(download(f"{NEWSWEB_API}/{path}", "POST", timeout=8, params=params))["data"]
    except (requests.RequestException, ValueError, KeyError) as error:
        raise DataError("No news source answered. Try again in a few minutes.") from error


def newsweb_issuer(ticker: str) -> int | None:
    """Issuer ID for a ticker on Oslo Børs, otherwise None."""
    if not ticker.upper().endswith(".OL"):
        return None
    sign = ticker[:-3].upper()
    hits = [i for i in _newsweb("issuers")["issuers"] if i.get("issuerSign") == sign]
    hits.sort(key=lambda i: -i.get("isActive", 0))
    return hits[0]["issuerId"] if hits else None


def newsweb_messages(issuer: int, days: int = 365) -> list[dict]:
    today = datetime.now(timezone.utc).date()
    data = _newsweb("list", issuer=issuer, fromDate=(today - timedelta(days=days)).isoformat(),
                    toDate=today.isoformat(), category="", market="", messageTitle="")
    return [m for m in data["messages"] if not m.get("correctedByMessageId")]


def _categories(message: dict) -> set[int]:
    return {c["id"] for c in message.get("category", [])}


def _message_date(message: dict) -> date:
    return date.fromisoformat(message["publishedTime"][:10])


def is_norwegian(text: str) -> bool:
    return bool(re.search(r"[æøå]|\b(og|for|kvartal|årsrapport|resultater|av)\b", text.lower())
                and not re.search(r"\b(the|and|of|results|quarter|report)\b", text.lower()))


def pick_report_message(messages: list[dict], category: int) -> dict | None:
    """Newest report. English is preferred when a company files in two languages on one day."""
    hits = [m for m in messages if category in _categories(m) and m.get("numbAttachments")]
    if not hits:
        return None
    newest = max(_message_date(m) for m in hits)
    same_day = [m for m in hits if _message_date(m) == newest]
    return min(same_day, key=lambda m: is_norwegian(m["title"]))


def pick_attachment(attachments: list[dict]) -> dict | None:
    """The report itself, not the presentation or other attachments."""
    pdfs = [a for a in attachments if a["name"].lower().endswith(".pdf")]

    def rank(attachment: dict) -> int:
        name = attachment["name"].lower()
        if re.search(r"presentation|presentasjon|slides|statement of reserves|remuneration|"
                     r"lederl[øo]nn|governance|factbook|press", name.replace("_", " ")):
            return 2
        return 0 if re.search(r"report|rapport|release|results", name) else 1

    return min(pdfs, key=rank, default=None)


def read_pdf(content: bytes) -> tuple[str, ...]:
    def text(page) -> str:
        try:
            return page.extract_text() or ""
        except Exception:  # one heavy or broken page should not stop the rest
            return ""

    try:
        pages = tuple(text(page) for page in PdfReader(io.BytesIO(content)).pages[:MAX_PAGES])
    except Exception as error:  # pypdf raises many different errors on broken files
        raise DataError(f"Could not read the PDF: {error}") from error
    if not any(pages):
        raise DataError("The PDF contains no readable text")
    return pages


def newsweb_report(messages: list[dict], category: int) -> Report | None:
    chosen = pick_report_message(messages, category)
    if chosen is None:
        return None
    message = _newsweb("message", messageId=chosen["messageId"])["message"]
    attachment = pick_attachment(message.get("attachments", []))
    if attachment is None:
        return None
    try:
        content = download(
            f"{NEWSWEB_API}/attachment", timeout=60,
            params={"messageId": chosen["messageId"], "attachmentId": attachment["id"]})
    except requests.RequestException as error:
        raise DataError(f"Could not download the report: {error}") from error
    return Report("Annual report" if category == ANNUAL else "Quarterly report",
                  message["title"].strip(), _message_date(chosen),
                  NEWSWEB_PAGE.format(chosen["messageId"]), read_pdf(content))


def newsweb_news(messages: list[dict], with_body: int = 12) -> list[NewsItem]:
    """Exchange filings without routine filings. Full text is fetched for the newest."""
    relevant = [m for m in messages if not _categories(m) <= ROUTINE]
    relevant.sort(key=lambda m: m["publishedTime"], reverse=True)

    def body(message: dict) -> str:
        return _newsweb("message", messageId=message["messageId"])["message"].get("body") or ""

    with ThreadPoolExecutor(max_workers=4) as pool:
        bodies = list(pool.map(body, relevant[:with_body]))
    bodies += [""] * (len(relevant) - len(bodies))
    return [NewsItem(_message_date(m), m["title"].strip(), "Oslo Børs",
                     NEWSWEB_PAGE.format(m["messageId"]), text, official=True)
            for m, text in zip(relevant, bodies)]


# --- Yahoo Finance and SEC ----------------------------------------------------

def short_name(name: str) -> str:
    """The company name without its legal form, as used in headlines."""
    name = re.sub(r"\s*\(publ\)|^(AB|Telefonaktiebolaget LM)\s+", "", name.strip())  # Swedish names
    return re.sub(r"[\s,]+(asa|as|a/s|s\.a\.|sa|ab|abp|oyj|plc|inc\.?|corp\.?|corporation|"
                  r"company|co\.?|ltd\.?|limited|group|holding|holdings|n\.v\.|se|ag)$", "",
                  name.strip(), flags=re.IGNORECASE).strip()


def about_company(title: str, name: str) -> bool:
    """Whether the headline names the company, and not just the same industry."""
    compact = re.sub(r"\W", "", short_name(name)).lower()
    return bool(compact) and compact in re.sub(r"\W", "", title).lower()


def media_news(name: str) -> list[NewsItem]:
    query = short_name(name)
    try:
        raw = yahoo_search(query, quotes=1, news=25)["news"]
    except DataError:
        try:
            raw = yf.Search(query, max_results=1, news_count=25).news
        except Exception as error:
            raise DataError("Could not fetch news from Yahoo Finance") from error
    return [NewsItem(datetime.fromtimestamp(n["providerPublishTime"], timezone.utc).date(),
                     n["title"], n.get("publisher") or "Yahoo Finance", n.get("link", ""))
            for n in raw if about_company(n["title"], name)]


def html_to_pages(source: str, size: int = 4000) -> tuple[str, ...]:
    """Plain text from HTML, split into parts. HTML reports have no fixed pages."""
    source = re.sub(r"(?is)<(script|style|ix:header)\b.*?</\1>", " ", source)
    source = re.sub(r"(?i)<(/p|/div|br|/tr|/li|/h\d)\b[^>]*>", "\n", source)
    text = html.unescape(re.sub(r"<[^>]+>", " ", source))
    text = re.sub(r"[ \t\xa0]+", " ", text)
    text = re.sub(r"\s*\n\s*", "\n", text).strip()
    return tuple(text[i:i + size] for i in range(0, len(text), size))


def sec_report(ticker: str, kinds: tuple[str, ...]) -> Report | None:
    try:
        filings = yf.Ticker(ticker).sec_filings or []
    except Exception:  # companies that do not report to the SEC give an error, not an empty list
        return None
    for filing in sorted(filings, key=lambda f: f["date"], reverse=True):
        url = filing.get("exhibits", {}).get(filing["type"])
        if filing["type"] not in kinds or not url or urlparse(url).hostname != SEC_HOST:
            continue
        try:
            content = download(url, timeout=60)
        except requests.RequestException as error:
            raise DataError(f"Could not download the report: {error}") from error
        pages = (read_pdf(content) if content[:4] == b"%PDF"
                 else html_to_pages(content.decode("utf-8", errors="replace")))
        return Report(SEC_FORMS[filing["type"]], f"{filing['type']} {filing['date']:%d %b %Y}",
                      filing["date"], url, pages)
    return None


# --- Combined -----------------------------------------------------------------

def _fetch_news(ticker: str, name: str) -> list[NewsItem]:
    """Exchange filings and media coverage, newest first. One of the two sources is enough."""
    def filings() -> list[NewsItem]:
        issuer = newsweb_issuer(ticker)
        return newsweb_news(newsweb_messages(issuer)) if issuer else []

    found, problems = [], []
    for source in (filings, lambda: media_news(name)):
        try:
            found.append(source())
        except DataError as error:
            problems.append(error)
    items = sum(found, [])
    if problems and not items:
        raise problems[0]
    unique: dict[str, NewsItem] = {}  # the same story from several sources counts once, the exchange first
    for n in items:
        unique.setdefault(re.sub(r"\W", "", n.title).casefold(), n)
    return sorted(unique.values(), key=lambda n: n.published, reverse=True)


def load_news(ticker: str, name: str) -> list[NewsItem]:
    """The news, or the headlines from the last time a source answered."""
    def fetch() -> list[dict]:
        return [asdict(n) | {"published": n.published.isoformat()} for n in _fetch_news(ticker, name)]

    return [NewsItem(**n | {"published": date.fromisoformat(n["published"])})
            for n in store.latest(f"news-{ticker}", [fetch], (DataError,))]


def load_report(ticker: str, annual: bool = False) -> Report | None:
    """Latest quarterly or annual report, or None when the sources do not have it."""
    issuer = newsweb_issuer(ticker)
    if issuer:
        return newsweb_report(newsweb_messages(issuer, days=450), ANNUAL if annual else INTERIM)
    return sec_report(ticker, ("10-K", "20-F") if annual else ("10-Q",))
