from __future__ import annotations

import time
from dataclasses import dataclass
from mimetypes import guess_type
from pathlib import Path
import re
import ssl
import unicodedata
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urlsplit, urlunsplit
from urllib.request import Request, urlopen
from urllib.request import url2pathname
from urllib.robotparser import RobotFileParser


USER_AGENT = "deepdig/0.1 local research crawler"


@dataclass(frozen=True)
class FetchResult:
    url: str
    status_code: int | None
    content_type: str | None
    body: bytes
    elapsed_ms: int
    error: str | None = None
    robots_allowed: bool = True


class RobotsCache:
    def __init__(self, user_agent: str = USER_AGENT, timeout: int = 10) -> None:
        self.user_agent = user_agent
        self.timeout = timeout
        self._cache: dict[str, RobotFileParser | None] = {}

    def allowed(self, url: str) -> bool:
        parts = urlsplit(url)
        if parts.scheme not in {"http", "https"}:
            return True
        base = f"{parts.scheme}://{parts.netloc}"
        if base not in self._cache:
            parser = RobotFileParser()
            parser.set_url(f"{base}/robots.txt")
            try:
                parser.read()
                self._cache[base] = parser
            except Exception:
                self._cache[base] = None
        parser = self._cache[base]
        if parser is None:
            return True
        return parser.can_fetch(self.user_agent, url)


def fetch_url(
    url: str,
    *,
    timeout: int = 30,
    max_bytes: int = 5_000_000,
    robots: RobotsCache | None = None,
    check_robots: bool = True,
) -> FetchResult:
    url = clean_request_url(url)
    start = time.perf_counter()
    invalid_reason = invalid_url_reason(url)
    if invalid_reason:
        elapsed = int((time.perf_counter() - start) * 1000)
        return FetchResult(url, None, None, b"", elapsed, invalid_reason)
    if check_robots and robots is not None and not robots.allowed(url):
        elapsed = int((time.perf_counter() - start) * 1000)
        return FetchResult(url, None, None, b"", elapsed, "blocked by robots.txt", False)

    parts = urlsplit(url)
    if parts.scheme == "file":
        try:
            path = Path(url2pathname(parts.path))
            body = path.read_bytes()[:max_bytes]
            elapsed = int((time.perf_counter() - start) * 1000)
            content_type = guess_type(path.name)[0] or "application/octet-stream"
            return FetchResult(url, 200, content_type, body, elapsed)
        except OSError as exc:
            elapsed = int((time.perf_counter() - start) * 1000)
            return FetchResult(url, None, None, b"", elapsed, str(exc))

    try:
        request = Request(
            url,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "text/markdown,text/plain;q=0.95,text/html,application/xhtml+xml;q=0.9,*/*;q=0.3",
            },
        )
        with urlopen(request, timeout=timeout, context=ssl_context()) as response:
            body = response.read(max_bytes + 1)
            if len(body) > max_bytes:
                body = body[:max_bytes]
            elapsed = int((time.perf_counter() - start) * 1000)
            return FetchResult(
                url=response.geturl(),
                status_code=getattr(response, "status", 200),
                content_type=response.headers.get("content-type"),
                body=body,
                elapsed_ms=elapsed,
            )
    except HTTPError as exc:
        body = exc.read(100_000) if exc.fp else b""
        elapsed = int((time.perf_counter() - start) * 1000)
        return FetchResult(url, exc.code, exc.headers.get("content-type") if exc.headers else None, body, elapsed, str(exc))
    except (URLError, TimeoutError, OSError, UnicodeError, ValueError) as exc:
        elapsed = int((time.perf_counter() - start) * 1000)
        return FetchResult(url, None, None, b"", elapsed, str(exc))


def ssl_context() -> ssl.SSLContext | None:
    try:
        import certifi
    except Exception:
        return None
    return ssl.create_default_context(cafile=certifi.where())


def clean_request_url(url: str) -> str:
    url = re.sub(r"%e2%80%8b", "", url.strip(), flags=re.IGNORECASE)
    parts = urlsplit(strip_invisible(url))
    netloc = strip_invisible(unquote(parts.netloc))
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


def strip_invisible(value: str) -> str:
    return "".join(char for char in value if unicodedata.category(char) != "Cf")


def invalid_url_reason(url: str) -> str | None:
    if "{{" in url or "}}" in url:
        return "templated URL"
    parts = urlsplit(url)
    if " " in parts.netloc or " " in parts.path:
        return "URL contains spaces in host or path"
    if any(ord(char) < 32 for char in parts.netloc + parts.path):
        return "URL contains control characters"
    return None
