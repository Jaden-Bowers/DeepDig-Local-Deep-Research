from __future__ import annotations

import gzip
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit
from urllib.request import Request, urlopen

from .fetch import USER_AGENT


@dataclass(frozen=True)
class SitemapUrl:
    url: str
    source: str


def discover_from_sitemap(base_url: str, *, limit: int = 500, timeout: int = 20) -> list[SitemapUrl]:
    roots = sitemap_roots(base_url)
    found: list[SitemapUrl] = []
    seen: set[str] = set()
    queue = list(roots)
    while queue and len(found) < limit:
        sitemap_url = queue.pop(0)
        if sitemap_url in seen:
            continue
        seen.add(sitemap_url)
        try:
            body = fetch_sitemap(sitemap_url, timeout=timeout)
            root = ET.fromstring(body)
        except Exception:
            continue
        tag = strip_namespace(root.tag)
        if tag == "sitemapindex":
            for loc in root.findall(".//{*}loc"):
                if loc.text:
                    queue.append(loc.text.strip())
        elif tag == "urlset":
            for loc in root.findall(".//{*}loc"):
                if loc.text and len(found) < limit:
                    found.append(SitemapUrl(url=loc.text.strip(), source=sitemap_url))
    return found


def sitemap_roots(base_url: str) -> list[str]:
    parts = urlsplit(base_url)
    if parts.scheme in {"http", "https"} and parts.netloc:
        origin = f"{parts.scheme}://{parts.netloc}"
        return [urljoin(origin, "/sitemap.xml"), urljoin(origin, "/sitemap_index.xml")]
    return []


def fetch_sitemap(url: str, *, timeout: int) -> bytes:
    request = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/xml,text/xml,*/*;q=0.2"})
    with urlopen(request, timeout=timeout) as response:
        body = response.read(5_000_000)
    if url.endswith(".gz"):
        return gzip.decompress(body)
    return body


def strip_namespace(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag
