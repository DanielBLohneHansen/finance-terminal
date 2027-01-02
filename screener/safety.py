"""Checks on everything that comes from outside: typed tickers, links, names and downloads."""

from __future__ import annotations

import re
from urllib.parse import urlsplit

import requests

MAX_TICKERS = 20
MAX_DOWNLOAD = 60_000_000  # bytes, room for a long annual report with pictures
_TICKER = re.compile(r"[A-Z0-9^][A-Z0-9.\-=^&]{0,19}")


def valid_ticker(ticker: str) -> bool:
    return bool(_TICKER.fullmatch(ticker))


def https_link(url: str | None) -> str:
    """The link if it is plain https, otherwise an empty string."""
    if not url or not re.fullmatch(r"https://[^\s<>\"'`\\()\[\]]+", url):
        return ""
    try:
        parts = urlsplit(url)
        parts.port  # raises on an invalid port
    except ValueError:
        return ""
    return "" if not parts.hostname or parts.username is not None else url


def plain_name(text: str) -> str:
    """A name from an outside source without characters that Markdown or HTML would interpret."""
    return re.sub(r"\s+", " ", re.sub(r"[\x00-\x1f\\`*_\[\]<>$#|~]", " ", text)).strip()[:120]


def download(url: str, method: str = "GET", limit: int = MAX_DOWNLOAD, timeout: int = 30,
             **kwargs) -> bytes:
    """The content, without following redirects and never more than `limit` bytes."""
    if not https_link(url):
        raise requests.exceptions.InvalidURL("only https addresses are allowed")
    with requests.request(method, url, timeout=timeout, stream=True, allow_redirects=False,
                          **kwargs) as response:
        response.raise_for_status()
        if response.is_redirect:
            raise requests.exceptions.InvalidURL("the address redirects to another one")
        content = bytearray()
        for chunk in response.iter_content(65_536):
            content += chunk
            if len(content) > limit:
                raise requests.exceptions.ContentDecodingError("the file is too large")
    return bytes(content)
