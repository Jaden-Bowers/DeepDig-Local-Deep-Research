from __future__ import annotations

import time
from dataclasses import dataclass

from .fetch import USER_AGENT


SPA_SIGNALS = (
    'id="root"',
    'id="app"',
    'id="__next"',
    "__NEXT_DATA__",
    "data-reactroot",
    'ng-version="',
    "<noscript>You need to enable JavaScript",
    "<noscript>Please enable JavaScript",
    "window.__INITIAL_STATE__",
)


@dataclass(frozen=True)
class RenderedPage:
    url: str
    html: bytes
    elapsed_ms: int
    error: str | None = None


def render_with_playwright(url: str, *, timeout_ms: int = 30000) -> RenderedPage | None:
    try:
        from playwright.sync_api import sync_playwright
    except Exception:
        return None

    start = time.perf_counter()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True, args=["--no-sandbox", "--disable-dev-shm-usage"])
            try:
                page = browser.new_page(user_agent=USER_AGENT)
                page.route(
                    "**/*.{png,jpg,jpeg,gif,webp,svg,ico,woff,woff2,ttf,eot,mp4,webm,mp3,ogg,css}",
                    lambda route: route.abort(),
                )
                page.goto(url, wait_until="networkidle", timeout=timeout_ms)
                html = page.content().encode("utf-8", errors="replace")
                final_url = page.url
            finally:
                browser.close()
            return RenderedPage(final_url, html, int((time.perf_counter() - start) * 1000))
    except Exception as exc:
        return RenderedPage(url, b"", int((time.perf_counter() - start) * 1000), str(exc))


def has_spa_signals(html: bytes | str) -> bool:
    if isinstance(html, bytes):
        sample = html[:8000].decode("utf-8", errors="ignore").lower()
    else:
        sample = html[:8000].lower()
    return any(signal.lower() in sample for signal in SPA_SIGNALS)
