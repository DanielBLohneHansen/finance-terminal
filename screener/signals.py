"""Rule-based review of news and reports.

The rules are simple on purpose: every finding can be traced to a sentence and a source.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from datetime import date

from .reports import NewsItem, Report

HALF_LIFE_DAYS = 120


@dataclass(frozen=True)
class Rule:
    label: str
    weight: int      # from -3 (serious) to +2 (positive)
    pattern: str


@dataclass(frozen=True)
class Signal:
    label: str
    weight: int
    published: date
    excerpt: str
    source: str
    url: str


@dataclass(frozen=True)
class Finding:
    topic: str
    page: int
    excerpt: str
    report: str
    url: str


DEAL = "Possible pending deal"
CONTRACT = "New contract"

# The first match wins within a group, so the most specific come first.
RULES = (
    Rule(DEAL, 0,
         r"\b(proposed|planned|pending|announced|recommended|agreed)\s+(\w+\s+){0,2}"
         r"(merger|combination|takeover)\b|\bmerger (agreement|plan|with)\b|"
         r"\bcombination (of|between|with) (?-i:[A-ZÆØÅ])|\b(tender|takeover|mandatory|voluntary) offer\b|"
         r"\boffer to acquire all\b|\bfusjon(en|splan|savtale)?\b|"
         r"\b(pliktig|frivillig) tilbud\b|\boppkjøpstilbud\b"),
    Rule("Going concern doubt", -3,
         r"\bmaterial uncertainty\b|\bsubstantial doubt\b|\bvesentlig usikkerhet\b|"
         r"\bbankruptcy\b|\bkonkurs\b"),
    Rule("Profit warning", -3, r"\bprofit warning\b|\bresultatvarsel\b"),
    Rule("Covenant breach", -3,
         r"\b(breach|waiver) of .{0,30}covenants?\b|\bcovenant (breach|waiver)\b"),
    Rule("Lowered outlook", -2,
         r"\b(lower(s|ed)?|cuts?|reduce[sd]?|downgrade[sd]?)\b.{0,40}\b(guidance|outlook)\b|"
         r"\b(guidance|outlook)\b.{0,40}\b(lowered|cut|reduced|revised down)\b|"
         r"\bnedjuster\w*\b|\bproduction guidance following .{0,30}shut-ins\b"),
    Rule("Raised outlook", 2,
         r"\b(raise[sd]?|increase[sd]?|lift(s|ed)?|upgrade[sd]?)\b.{0,40}\b(guidance|outlook)\b|"
         r"\b(guidance|outlook)\b.{0,60}\b(raised|increased|lifted|revised up)\b|"
         r"\boppjuster\w*\b"),
    Rule("Impairment reversed", 1,
         r"\b(impairment|write-?down) reversal\b|\breversal of .{0,20}impairment\b|"
         r"\breversering av .{0,20}nedskrivning"),
    Rule("Impairment", -1,
         r"\bimpairments?( charges?| loss(es)?)?\b|\bwrite-?downs?\b|\bnedskrivning(er)?\b"),
    Rule("Investigation or lawsuit", -2,
         r"\b(investigation|lawsuit|indicted|corruption|antitrust (probe|complaint))\b|"
         r"\b(gransking|søksmål|siktet|tiltalt|korrupsjon)\b"),
    Rule(CONTRACT, 1,
         r"\bawarded\b.{0,50}\bcontracts?\b|\bcontract (award|extension)\b|"
         r"\btildelt\b.{0,40}\bkontrakt|\bwins\b.{0,40}\bcontract\b"),
    Rule("Share issue", -1,
         r"\bprivate placement\b|\brights issue\b|\brettet emisjon\b|\bfortrinnsrettsemisjon\b"),
    Rule("Record result", 1,
         r"\brecord[- ](high|quarter|results?|earnings|revenues?)\b|\brekord(høy\w*|resultat\w*)"),
    Rule("Change of CEO", -1,
         r"\b(new|appoints?|appointed|resigns?|steps? down)\b.{0,40}\b(CEO|chief executive)\b|"
         r"\b(CEO|chief executive)\b.{0,40}\b(resigns?|steps? down|to leave)\b|\bny konsernsjef\b"),
    Rule("Business divested", 0,
         r"\b(divestment|divests?|sale of .{0,40}\b(business|division|stake|subsidiary))\b|"
         r"\bsalg av .{0,40}(virksomhet|divisjon|datterselskap)"),
    Rule("Block sale by large owner", -1, r"\bblock sale\b|\bsale of existing shares\b"),
)

# Topics to check in the report before an acquisition. No sign: the text must be read.
TOPICS = {
    "Change of control": r"\bchange[- ]of[- ]control\b|\bkontrollskifte\b|\beierskifte\b",
    "Covenants": r"\b(financial )?covenants?\b|\b(lånevilkår|lånebetingelser|covenantkrav)\b",
    "Contingent liabilities and disputes":
        r"\bcontingent liabilit(y|ies)\b|\b(litigation|legal proceedings|tax assessments?)\b|"
        r"\bbetingede forpliktelser\b|\brettstvist",
    "Impairments": r"\bimpairment (charge|loss|reversal|test)s?\b|\bnedskrivning(er|stest)?\b",
    "Outlook": r"\bguidance\b|\boutlook\b|\butsikter\b",
    "Debt maturities": r"\b(debt maturit|maturity profile|maturing in|refinanc)\w*|\bforfallsstruktur",
    "Going concern": r"\bgoing concern\b|\bfortsatt drift\b",
    "Events after the balance sheet date":
        r"\b(events after|subsequent events?)\b|\bhendelser etter balansedagen\b",
    "Decommissioning and pensions":
        r"\b(abandonment provision|decommissioning|asset retirement|pension (obligation|liabilit))"
        r"\w*|\b(fjerningsforpliktelse|pensjonsforpliktelse)",
}

_NEGATED = re.compile(
    r"\b(no|not|without|nor|ingen|ikke|uten)\b[^.]{0,50}$", re.IGNORECASE)


def sentences(text: str) -> list[str]:
    """Split into sentences and bullets. Line breaks inside a sentence are joined."""
    text = re.sub(r"\s*\n\s*(?=[-–•*]\s)|\n\s*\n", "\x00", text)
    text = re.sub(r"\s+", " ", text)
    parts = re.split(r"\x00|(?<=[.!?])\s+(?=[A-ZÆØÅ«“\"])", text)
    return [p.strip(" -–•*\t") for p in parts if len(p.strip(" -–•*\t")) > 3]


def shorten(text: str, match: re.Match | None = None, limit: int = 280) -> str:
    """Excerpt around the match, so long paragraphs stay readable."""
    if len(text) <= limit:
        return text
    center = (match.start() + match.end()) // 2 if match else 0
    start = max(0, min(center - limit // 2, len(text) - limit))
    return ("…" if start else "") + text[start:start + limit].strip() + (
        "…" if start + limit < len(text) else "")


def scan_item(item: NewsItem) -> list[Signal]:
    """Each rule gives at most one finding per item."""
    found: dict[str, Signal] = {}
    # Legal text at the end of filings gives false matches.
    body = re.split(r"\n\s*(?:About |Om |This information is subject|Denne opplysningen|"
                    r"IMPORTANT|Important)|(?i:forward-looking statement)", item.body)[0]
    for sentence in [item.title, *sentences(body)]:
        for rule in RULES:
            match = re.search(rule.pattern, sentence, re.IGNORECASE)
            if not match or (rule.label == CONTRACT and not item.official):
                continue  # media coverage is often about the supplier's contract
            if rule.label == DEAL and re.search(r"lock-?up", sentence, re.IGNORECASE):
                continue
            if _NEGATED.search(sentence[:match.start()]):
                continue
            found.setdefault(rule.label, Signal(
                rule.label, rule.weight, item.published, shorten(sentence, match),
                item.source, item.url))
            break
    return list(found.values())


def scan_news(items: list[NewsItem]) -> list[Signal]:
    """All findings, without repeats of the same matter in the same week."""
    signals: list[Signal] = []
    for item in sorted(items, key=lambda i: (i.published, i.official), reverse=True):
        for signal in scan_item(item):
            repeated = any(s.label == signal.label and (s.published - signal.published).days < 7
                           for s in signals)
            if not repeated:
                signals.append(signal)
    return signals


def pending_deal(signals: list[Signal], today: date, days: int = 270) -> Signal | None:
    """Newest sign that the company is already part of a deal."""
    hits = [s for s in signals if s.label == DEAL and (today - s.published).days <= days]
    return max(hits, key=lambda s: s.published, default=None)


def news_balance(signals: list[Signal], today: date) -> float:
    """Sum of weights. Older items count less, and so do repeats of the same kind.

    Without the latter, a company that announces every contract would always look best.
    """
    total, seen = 0.0, Counter()
    for s in sorted(signals, key=lambda s: s.published, reverse=True):
        seen[s.label] += 1
        age = max(0, (today - s.published).days)
        total += s.weight * 0.5 ** (age / HALF_LIFE_DAYS) / seen[s.label]
    return total


def scan_report(report: Report, per_topic: int = 2) -> list[Finding]:
    """Excerpts for each topic, from the pages that mention it most."""
    findings = []
    for topic, pattern in TOPICS.items():
        regex = re.compile(pattern, re.IGNORECASE)
        hits = []
        for number, page in enumerate(report.pages, start=1):
            count = len(regex.findall(page))
            if not count:
                continue
            # Tables of contents and headings are too short to say anything.
            options = [(s, m) for s in sentences(page) if len(s) > 60 and (m := regex.search(s))
                       and not re.search(r"\.{5,}", s)
                       # Tables become unreadable as running text.
                       and sum(ch.isdigit() for ch in s) < 0.12 * len(s)
                       # Headings in capitals mean page headers or contents.
                       and sum(ch.isupper() for ch in s) < 0.3 * len(s)]
            if options:
                hits.append((count, number, shorten(*options[0])))
        hits.sort(key=lambda h: (-h[0], h[1]))
        findings += [Finding(topic, number, excerpt, report.title, report.url)
                     for _, number, excerpt in hits[:per_topic]]
    return findings


def number_in_text(value_millions: float, text: str) -> bool:
    """Whether a figure from Yahoo is in the report, written in millions or thousands."""
    candidates = set()
    value = abs(value_millions)
    for scaled, decimals in ((value, 0), (value, 1), (value * 1000, 0)):
        rounded = round(scaled, decimals)
        if rounded < 100:  # small numbers can almost always be found somewhere
            continue
        whole, _, fraction = f"{rounded:,.{decimals}f}".partition(".")
        pattern = r"[ ,.\u00a0\u202f]?".join(whole.split(","))
        candidates.add(pattern + (rf"[.,]{fraction}" if fraction else ""))
    return any(re.search(rf"(?<![\d.,]){c}(?!\d|[.,]\d)", text) for c in candidates)
