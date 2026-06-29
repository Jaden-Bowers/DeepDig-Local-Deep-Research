from __future__ import annotations

import json
from dataclasses import dataclass
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .fetch import USER_AGENT


API_URL = "https://api.stackexchange.com/2.3/search/advanced"


@dataclass(frozen=True)
class StackExchangeResult:
    title: str
    url: str
    tags: list[str]


def search_stackexchange(query: str, *, site: str = "stackoverflow", max_results: int = 30) -> list[StackExchangeResult]:
    params = urlencode(
        {
            "order": "desc",
            "sort": "relevance",
            "q": query,
            "site": site,
            "pagesize": max(1, min(max_results, 100)),
            "filter": "default",
        }
    )
    request = Request(f"{API_URL}?{params}", headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8", errors="replace"))
    results = []
    for item in payload.get("items", []):
        url = item.get("link")
        if not url:
            continue
        results.append(
            StackExchangeResult(
                title=str(item.get("title") or url),
                url=str(url),
                tags=[str(tag) for tag in item.get("tags", [])],
            )
        )
    return results
