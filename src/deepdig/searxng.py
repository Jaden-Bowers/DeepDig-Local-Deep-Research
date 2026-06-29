from __future__ import annotations

import json
import urllib.parse
import urllib.request


def search(searxng_url: str, query: str, *, limit: int = 10, timeout: int = 20) -> list[dict[str, str]]:
    base = searxng_url.rstrip("/")
    params = urllib.parse.urlencode({"q": query, "format": "json", "language": "en"})
    request = urllib.request.Request(f"{base}/search?{params}", headers={"Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8"))
    rows = []
    for item in data.get("results", [])[:limit]:
        url = item.get("url")
        if not url:
            continue
        rows.append({"url": url, "title": item.get("title") or "", "snippet": item.get("content") or ""})
    return rows
