"""The last good copy of everything that is fetched.

Every successful fetch is written to a temporary folder on the machine. When all sources fail,
the newest copy is used: first from that folder, then from `saved/`. What comes with the app in `saved/`
is open data: yields and exchange rates.
`SAVED` tells which names are shown from a copy, and from which day.
"""

from __future__ import annotations

import gzip
import json
import os
import tempfile
import threading
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path

BUNDLED = Path(__file__).parent.parent / "saved"
RECENT = Path(os.environ.get("LH_CACHE") or Path(tempfile.gettempdir()) / "lh-markets")
MAX_FILES = 500
SAVED: dict[str, date] = {}
WITH_COPY = 4      # seconds to wait for a source when there is a saved copy to show
WITHOUT_COPY = 20  # extra seconds when there is not
SHARED = 60        # seconds a finished fetch is shared with others who ask for the same
_fetches: dict[str, _Fetch] = {}
_lock = threading.Lock()


def _path(folder: Path, name: str) -> Path:
    # ^, = and & are allowed in tickers, but not in file names everywhere.
    safe = "".join(ch if ch.isalnum() or ch in "-_." else f"~{ord(ch):x}" for ch in name)
    return folder / f"{safe}.json.gz"


def write(folder: Path, name: str, content, day: date) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"day": day.isoformat(), "content": content}, ensure_ascii=False,
                      separators=(",", ":"))
    path = _path(folder, name)
    temporary = path.with_suffix(f".{os.getpid()}.{id(content)}")
    temporary.write_bytes(gzip.compress(text.encode("utf-8"), mtime=0))
    temporary.replace(path)


def read(name: str) -> tuple[object, date] | None:
    """The newest copy, or None."""
    found = []
    for folder in (RECENT, BUNDLED):
        try:
            raw = json.loads(gzip.decompress(_path(folder, name).read_bytes()))
            found.append((raw["content"], date.fromisoformat(raw["day"])))
        except (OSError, EOFError, ValueError, KeyError):  # missing or damaged
            continue
    return max(found, key=lambda f: f[1], default=None)


def _remember(name: str, content) -> None:
    try:
        write(RECENT, name, content, date.today())
        files = sorted(RECENT.glob("*.json.gz"), key=lambda p: p.stat().st_mtime)
        for old in files[:-MAX_FILES]:
            old.unlink(missing_ok=True)
    except OSError:  # a full or read-only disk must not stop the app
        pass


class _Fetch:
    """One fetch running in the background. Everyone who needs the same name waits for the same one."""

    def __init__(self, name: str, sources: list[Callable[[], object]], errors: tuple[type[Exception], ...]):
        self.content, self.error, self.ready = None, None, threading.Event()
        self.finished = 0.0
        threading.Thread(target=self._run, args=(name, sources, errors), daemon=True).start()

    def _run(self, name, sources, errors) -> None:
        try:
            for source in sources:
                try:
                    self.content = source()
                except errors as error:
                    self.error = self.error or error
                    continue
                self.error = None
                SAVED.pop(name, None)
                _remember(name, self.content)
                break
        except Exception as error:  # a bug: shown to the one who waits, not lost in the thread
            self.error = error
        finally:
            self.finished = time.monotonic()
            self.ready.set()


def _join(name: str, sources, errors) -> _Fetch:
    """The fetch that is running or just finished, otherwise a new one."""
    with _lock:
        now = time.monotonic()
        for old in [n for n, f in _fetches.items() if f.ready.is_set() and now - f.finished > SHARED]:
            del _fetches[old]
        if name not in _fetches:
            _fetches[name] = _Fetch(name, sources, errors)
        return _fetches[name]


def latest(name: str, sources: list[Callable[[], object]], errors: tuple[type[Exception], ...]):
    """The first source that answers, otherwise the newest copy. Raises the first error if none.

    A slow source is not waited for when there is a copy. It continues in the background, so the
    next visit gets the fresh content.
    """
    fetch = _join(name, sources, errors)
    copy = None
    if not fetch.ready.wait(WITH_COPY):
        copy = read(name)
        if copy is None:
            fetch.ready.wait(WITHOUT_COPY)
    if fetch.ready.is_set() and fetch.error is None:
        return fetch.content
    if fetch.error is not None and not isinstance(fetch.error, errors):
        raise fetch.error
    copy = copy or read(name)
    if copy is None:
        raise fetch.error or errors[0]("The source is too slow right now")
    SAVED[name] = copy[1]
    return copy[0]
