from __future__ import annotations

import json
from dataclasses import dataclass
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .fetch import USER_AGENT


API_URL = "https://api.openalex.org/works"


@dataclass(frozen=True)
class OpenAlexResult:
    title: str
    url: str
    abstract: str


def search_openalex(query: str, *, max_results: int = 25) -> list[OpenAlexResult]:
    params = urlencode({"search": query, "per-page": max(1, min(max_results, 200))})
    request = Request(f"{API_URL}?{params}", headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8", errors="replace"))
    results = []
    for item in payload.get("results", []):
        url = item.get("doi") or item.get("id")
        if not url:
            continue
        results.append(
            OpenAlexResult(
                title=str(item.get("title") or url),
                url=str(url),
                abstract=inverted_index_to_text(item.get("abstract_inverted_index")),
            )
        )
    return results


def inverted_index_to_text(value) -> str:
    if not isinstance(value, dict):
        return ""
    words: list[tuple[int, str]] = []
    for word, positions in value.items():
        if not isinstance(positions, list):
            continue
        for position in positions:
            if isinstance(position, int):
                words.append((position, str(word)))
    words.sort(key=lambda item: item[0])
    return " ".join(word for _, word in words)
