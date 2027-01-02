"""News sentiment, free and on your own machine.

FinBERT is an open language model trained on financial news. It is downloaded once and then runs
offline without a key. The model needs 200 MB of memory, so it is only held while it reads. It only knows English, so Norwegian stories are read with a word list.
The word list is also used when the model is not available.
"""

from __future__ import annotations

import ctypes
import gc
import json
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

import numpy as np

from screener.reports import NewsItem, is_norwegian
from screener.signals import scan_item

MODEL = "Xenova/finbert"  # ONNX version of ProsusAI/finbert
REVISION = "8f269abebfdd9009d7d9b5e96af7e5c6bfe50b20"  # pinned, so the model does not change
HALF_LIFE_DAYS = 30
NEUTRAL = 0.15
BATCH = 16
RETRY = 300        # seconds before the model is tried again after a failure
MAX_KNOWN = 5000  # headlines
FINBERT, WORDS = "FinBERT", "Word list"

POSITIVE = re.compile(
    r"\b(beats?|beat|surges?|jumps?|gains?|rises?|rall(y|ies)|soars?|climbs?|strong(er)?|record|"
    r"growth|profitable|upgrades?d?|outperforms?|raises?d?|wins?|awarded|approval|approved|"
    r"successful(ly)?|higher|dividend|buyback|expands?|"
    r"stiger|steg|øker|økte|økning|vekst|rekord\w*|sterk(t|ere|e)?|oppgang|hopper|klatrer|"
    r"bedre|overskudd|utbytte|vinner|vant|tildelt|lønnsom\w*|tilbakekjøp)\b", re.IGNORECASE)
NEGATIVE = re.compile(
    r"\b(miss(es|ed)?|falls?|fell|drops?|plunges?|slumps?|sinks?|tumbles?|slides?|weak(er)?|loss(es)?|"
    r"declines?d?|downgrades?d?|cuts?|lowers?|lowered|lawsuit|probe|fraud|warns?|warning|delays?|"
    r"delayed|layoffs?|default|bankruptcy|lower|outage|strike|shut-?ins?|"
    r"faller|falt|fall|nedgang|svak(t|ere|e)?|tap|taper|tapte|underskudd|synker|stuper|raser|"
    r"kutter|nedbemann\w*|varsler|svikt\w*|forsinke\w*|permitter\w*|konkurs|streik|lavere)\b",
    re.IGNORECASE)


@dataclass(frozen=True)
class Reading:
    item: NewsItem
    score: float   # -1 is very negative, 1 is very positive
    method: str

    @property
    def label(self) -> str:
        return describe(self.score)


def describe(score: float) -> str:
    return "Positive" if score > NEUTRAL else "Negative" if score < -NEUTRAL else "Neutral"


def word_score(item: NewsItem) -> float:
    """Words in the headline, plus the findings from the rules for exchange filings."""
    hits = len(POSITIVE.findall(item.title)) - len(NEGATIVE.findall(item.title))
    return float(np.tanh(0.5 * hits + 0.4 * sum(s.weight for s in scan_item(item))))


class FinBert:
    """Runs the model with ONNX Runtime, without PyTorch."""

    def __init__(self):
        import onnxruntime
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer, Truncation

        def fetch(name: str) -> str:
            return hf_hub_download(MODEL, name, revision=REVISION)

        tokenizer = Tokenizer.from_file(fetch("tokenizer.json"))
        tokenizer.truncation = Truncation(max_length=128)
        tokenizer.padding = None  # padded here, so all rows in a batch have the same length
        self.tokenizer = tokenizer.compile()
        options = onnxruntime.SessionOptions()
        options.enable_cpu_mem_arena = False  # gives the memory back when the model is done
        options.intra_op_num_threads = 2
        self.session = onnxruntime.InferenceSession(
            fetch("onnx/model_quantized.onnx"), options, providers=["CPUExecutionProvider"])
        with open(fetch("config.json"), encoding="utf-8") as file:
            labels = {name.lower(): int(i) for i, name in json.load(file)["id2label"].items()}
        self.positive, self.negative = labels["positive"], labels["negative"]

    def __call__(self, texts: list[str]) -> list[float]:
        scores = []
        for start in range(0, len(texts), BATCH):
            scores += self._batch(texts[start:start + BATCH])
        return scores

    def _batch(self, texts: list[str]) -> list[float]:
        ids = [list(self.tokenizer.encode(t).ids) for t in texts]
        tokens = np.zeros((len(ids), max(map(len, ids))), dtype=np.int64)
        mask = np.zeros_like(tokens)
        for row, values in enumerate(ids):
            tokens[row, :len(values)], mask[row, :len(values)] = values, 1
        arrays = {"input_ids": tokens, "attention_mask": mask,
                  "token_type_ids": np.zeros_like(tokens)}
        names = {i.name for i in self.session.get_inputs()}
        logits = self.session.run(None, {k: v for k, v in arrays.items() if k in names})[0]
        odds = np.exp(logits - logits.max(axis=1, keepdims=True))
        odds /= odds.sum(axis=1, keepdims=True)
        return [float(v) for v in odds[:, self.positive] - odds[:, self.negative]]


_known: dict[str, float] = {}  # headline -> score
_failed_at: float | None = None
_one_reader = threading.Lock()


def _free_memory() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):  # only needed, and only found, on Linux
        pass


def _read_with_finbert(titles: list[str]) -> None:
    global _failed_at
    with _one_reader:  # two models in memory would be one too many
        new = [t for t in titles if t not in _known]
        if not new or (_failed_at is not None and time.monotonic() - _failed_at < RETRY):
            return
        try:
            scores = FinBert()(new)
        except Exception:  # network, disk and missing packages give many different errors
            _failed_at = time.monotonic()
            return
        finally:
            _free_memory()
        if len(_known) > MAX_KNOWN:
            _known.clear()
        _known.update(zip(new, scores))


def finbert_scores(titles: list[str], wait: float) -> dict[str, float]:
    """Scores that are ready within `wait` seconds. The reading goes on in the background."""
    if any(t not in _known for t in titles):
        reader = threading.Thread(target=_read_with_finbert, args=(titles,), daemon=True)
        reader.start()
        reader.join(wait)
    return {t: _known[t] for t in titles if t in _known}


def read(items: list[NewsItem], scorer: Callable[[list[str]], dict[str, float]] | None) -> list[Reading]:
    """The sentiment of each story, in the same order."""
    english = [n.title for n in items if not is_norwegian(n.title)]
    scores = scorer(english) if scorer and english else {}
    return [Reading(n, scores[n.title], FINBERT) if n.title in scores
            else Reading(n, word_score(n), WORDS) for n in items]


def overall(readings: list[Reading], today: date) -> float | None:
    """Average where a story counts half as much after 30 days."""
    if not readings:
        return None
    weights = np.array([0.5 ** (max((today - r.item.published).days, 0) / HALF_LIFE_DAYS)
                        for r in readings])
    return float(weights @ [r.score for r in readings] / weights.sum())
