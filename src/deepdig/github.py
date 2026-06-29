from __future__ import annotations

import json
from dataclasses import dataclass
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .fetch import USER_AGENT


API_URL = "https://api.github.com/search/issues"


@dataclass(frozen=True)
class GitHubResult:
    title: str
    url: str
    body: str


def search_github_issues(query: str, *, max_results: int = 30) -> list[GitHubResult]:
    params = urlencode({"q": query, "per_page": max(1, min(max_results, 100)), "sort": "updated", "order": "desc"})
    request = Request(
        f"{API_URL}?{params}",
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": USER_AGENT,
        },
    )
    with urlopen(request, timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8", errors="replace"))
    results = []
    for item in payload.get("items", []):
        url = item.get("html_url")
        if not url:
            continue
        results.append(
            GitHubResult(
                title=str(item.get("title") or url),
                url=str(url),
                body=str(item.get("body") or ""),
            )
        )
    return results
