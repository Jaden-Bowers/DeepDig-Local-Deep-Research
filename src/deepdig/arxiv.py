from __future__ import annotations

from dataclasses import dataclass
import ssl
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from xml.etree import ElementTree

from .fetch import USER_AGENT


API_URL = "https://export.arxiv.org/api/query"
ATOM = "{http://www.w3.org/2005/Atom}"


@dataclass(frozen=True)
class ArxivResult:
    title: str
    summary: str
    url: str
    pdf_url: str | None


def search_arxiv(query: str, *, max_results: int = 50) -> list[ArxivResult]:
    params = urlencode(
        {
            "search_query": f"all:{query}",
            "start": 0,
            "max_results": max(1, min(max_results, 100)),
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
    )
    request = Request(f"{API_URL}?{params}", headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=30, context=ssl_context()) as response:
        root = ElementTree.fromstring(response.read())
    results: list[ArxivResult] = []
    for entry in root.findall(f"{ATOM}entry"):
        title = clean_text(entry.findtext(f"{ATOM}title") or "")
        summary = clean_text(entry.findtext(f"{ATOM}summary") or "")
        url = clean_text(entry.findtext(f"{ATOM}id") or "")
        pdf_url = None
        for link in entry.findall(f"{ATOM}link"):
            if link.attrib.get("title") == "pdf" or link.attrib.get("type") == "application/pdf":
                pdf_url = link.attrib.get("href")
                break
        if url:
            results.append(ArxivResult(title=title, summary=summary, url=url, pdf_url=pdf_url))
    return results


def clean_text(value: str) -> str:
    return " ".join(value.split())


def ssl_context() -> ssl.SSLContext | None:
    try:
        import certifi
    except Exception:
        return None
    return ssl.create_default_context(cafile=certifi.where())
