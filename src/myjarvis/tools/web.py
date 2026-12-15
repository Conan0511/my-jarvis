"""Lightweight web search and safe webpage fetching tools."""

from __future__ import annotations

import ipaddress
import re
import socket
from html.parser import HTMLParser
from urllib.parse import parse_qs, unquote, urlparse

import httpx

USER_AGENT = "MyJarvis/0.1 (+local-first personal assistant)"


class _TextExtractor(HTMLParser):
    """Minimal HTML-to-plain-text extractor using Python's stdlib."""

    _SKIP_TAGS = {"script", "style", "noscript", "svg"}

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in self._SKIP_TAGS:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            stripped = data.strip()
            if stripped:
                self._chunks.append(stripped)

    def text(self) -> str:
        raw = "\n".join(self._chunks)
        return re.sub(r"\n{3,}", "\n\n", raw).strip()


class _DuckDuckGoParser(HTMLParser):
    """Extracts result titles, URLs, and snippets from DuckDuckGo HTML search."""

    def __init__(self) -> None:
        super().__init__()
        self.results: list[dict[str, str]] = []
        self._in_link = False
        self._in_snippet = False
        self._current: dict[str, str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        classes = (attr_map.get("class") or "").split()

        if tag == "a" and "result__a" in classes:
            href = attr_map.get("href") or ""
            # Unwrap DuckDuckGo redirect links (?uddg=...)
            parsed = urlparse(href)
            if parsed.path.startswith("/l/"):
                qs = parse_qs(parsed.query)
                if "uddg" in qs:
                    href = unquote(qs["uddg"][0])
            self._current = {"title": "", "url": href, "snippet": ""}
            self.results.append(self._current)
            self._in_link = True
        elif "result__snippet" in classes and self._current is not None:
            self._in_snippet = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_link:
            self._in_link = False
        if self._in_snippet and tag in {"a", "div", "span"}:
            self._in_snippet = False

    def handle_data(self, data: str) -> None:
        if self._current is None:
            return
        if self._in_link:
            self._current["title"] += data
        elif self._in_snippet:
            self._current["snippet"] += data


def _validate_public_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"Only http(s) URLs with a valid hostname are allowed: {url}")

    host = parsed.hostname.lower()
    if host in {"localhost", "localhost.localdomain"}:
        raise ValueError(f"Fetching local host '{host}' is blocked for safety.")

    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return url

    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            raise ValueError(f"Fetching private/internal address '{ip}' is blocked.")
    return url


async def fetch_webpage(url: str, max_chars: int = 10_000, timeout: float = 15.0) -> str:
    """Fetch a public web page and return extracted plain text."""
    safe_url = _validate_public_url(url)
    async with httpx.AsyncClient(
        follow_redirects=True,
        timeout=timeout,
        headers={"User-Agent": USER_AGENT},
    ) as client:
        resp = await client.get(safe_url)
        resp.raise_for_status()

    content_type = resp.headers.get("content-type", "")
    if "html" in content_type.lower():
        parser = _TextExtractor()
        parser.feed(resp.text)
        text = parser.text()
    else:
        text = resp.text.strip()

    if len(text) > max_chars:
        text = text[:max_chars] + f"\n\n... [truncated to {max_chars} chars]"
    return text or "(empty response)"


async def search_web(query: str, max_results: int = 5, timeout: float = 15.0) -> str:
    """Search the web via DuckDuckGo HTML endpoint (no API key required)."""
    async with httpx.AsyncClient(
        follow_redirects=True,
        timeout=timeout,
        headers={"User-Agent": USER_AGENT},
    ) as client:
        resp = await client.post(
            "https://html.duckduckgo.com/html/",
            data={"q": query},
        )
        resp.raise_for_status()

    parser = _DuckDuckGoParser()
    parser.feed(resp.text)

    if not parser.results:
        return f"No web results found for: {query}"

    lines: list[str] = []
    for idx, item in enumerate(parser.results[:max_results], start=1):
        title = item["title"].strip()
        url = item["url"].strip()
        snippet = item["snippet"].strip()
        lines.append(f"{idx}. {title}\n   URL: {url}\n   {snippet}")
    return "\n\n".join(lines)
