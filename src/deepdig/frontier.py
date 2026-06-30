from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import parse_qsl, urlsplit


CONNECTOR_SOURCE_TYPES = {
    "arxiv",
    "github-issue",
    "local-document",
    "mailing-list-search",
    "manual",
    "openalex",
    "searxng",
    "sitemap",
    "stackexchange",
}


@dataclass(frozen=True)
class FrontierDecision:
    allowed: bool
    reason: str | None = None
    priority_delta: float = 0.0


def default_source_type_limits(target_sources: int) -> dict[str, int]:
    if target_sources <= 0:
        return {}
    return {
        "page-link": max(50, int(target_sources * 0.55)),
        "github-issue": max(50, int(target_sources * 0.35)),
    }


def default_domain_limits(target_sources: int) -> dict[str, int]:
    if target_sources <= 0:
        return {}
    return {
        "github.com": max(100, int(target_sources * 0.45)),
    }


def frontier_decision(url: str, *, source_type: str, anchor_text: str = "") -> FrontierDecision:
    parts = urlsplit(url)
    host = parts.netloc.lower()
    path = parts.path.lower()
    query = dict(parse_qsl(parts.query, keep_blank_values=True))
    haystack = f"{url} {anchor_text}".lower()

    if not parts.scheme or parts.scheme not in {"http", "https", "file"}:
        return FrontierDecision(False, "unsupported URL scheme")
    if "{{" in url or "}}" in url:
        return FrontierDecision(False, "templated URL")
    if host == "github.com":
        if path in {"/login", "/signup", "/join"}:
            return FrontierDecision(False, "github account page")
        if path.endswith("/issues") and query:
            return FrontierDecision(False, "github issue listing")
        if path.endswith("/pulls") and query:
            return FrontierDecision(False, "github pull listing")
        if "/stargazers" in path or "/forks" in path or "/watchers" in path:
            return FrontierDecision(False, "github social listing")
        if "/actions/" in path or "/security/" in path or "/pulse" in path:
            return FrontierDecision(False, "github repository chrome")
    if any(term in haystack for term in ("sign in", "sign up", "forgot password", "manage cookies")):
        return FrontierDecision(False, "account or cookie navigation")

    priority_delta = 0.0
    if source_type in CONNECTOR_SOURCE_TYPES:
        priority_delta += 2.0
    if path.endswith(("/llms.txt", "/llms-full.txt", ".md")):
        priority_delta += 4.0
    if host == "github.com" and "/files" in path:
        priority_delta -= 2.0
    return FrontierDecision(True, priority_delta=priority_delta)


def is_low_value_content(text: str, url: str) -> str | None:
    lower = text.lower()
    if len(text) < 200:
        return "too little text"
    if lower.count("there was an error while loading") >= 3 and len(text) < 2500:
        return "client-side shell without useful content"
    if lower.count("sign in") + lower.count("sign up") > 8 and "github" in url.lower():
        return "github account chrome"
    file_tree_markers = lower.count("show file tree") + lower.count("hide file tree") + lower.count("copy file name to clipboard")
    if file_tree_markers >= 4 and len(text) < 4000:
        return "github file tree chrome"
    return None
