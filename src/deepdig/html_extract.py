from __future__ import annotations

import html
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import urljoin


@dataclass(frozen=True)
class ExtractedLink:
    url: str
    text: str


@dataclass(frozen=True)
class ExtractedPage:
    title: str
    text: str
    links: list[ExtractedLink]


class _Extractor(HTMLParser):
    def __init__(self, base_url: str) -> None:
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []
        self.links: list[ExtractedLink] = []
        self._skip_depth = 0
        self._in_title = False
        self._active_href: str | None = None
        self._active_link_text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        attrs_dict = {key.lower(): value for key, value in attrs if value is not None}
        if tag in {"script", "style", "noscript", "svg", "canvas"}:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if tag == "title":
            self._in_title = True
        if tag == "a" and attrs_dict.get("href"):
            self._active_href = urljoin(self.base_url, attrs_dict["href"])
            self._active_link_text = []
        if tag in {"p", "div", "section", "article", "br", "li", "tr", "h1", "h2", "h3", "h4", "pre"}:
            self.text_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in {"script", "style", "noscript", "svg", "canvas"} and self._skip_depth:
            self._skip_depth -= 1
            return
        if self._skip_depth:
            return
        if tag == "title":
            self._in_title = False
        if tag == "a" and self._active_href:
            text = normalize_space(" ".join(self._active_link_text))
            self.links.append(ExtractedLink(self._active_href, text))
            self._active_href = None
            self._active_link_text = []
        if tag in {"p", "div", "section", "article", "li", "tr", "h1", "h2", "h3", "h4", "pre"}:
            self.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        value = html.unescape(data)
        if self._in_title:
            self.title_parts.append(value)
        if self._active_href:
            self._active_link_text.append(value)
        self.text_parts.append(value)


def normalize_space(text: str) -> str:
    text = text.replace("\r", "\n")
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)
    return text.strip()


def extract_html(content: bytes, base_url: str, content_type: str | None) -> ExtractedPage:
    charset = "utf-8"
    if content_type:
        match = re.search(r"charset=([^;\s]+)", content_type, flags=re.I)
        if match:
            charset = match.group(1)
    text = content.decode(charset, errors="replace")
    parser = _Extractor(base_url)
    parser.feed(text)
    title = normalize_space(" ".join(parser.title_parts))
    body = normalize_space(" ".join(parser.text_parts))
    seen: set[str] = set()
    links: list[ExtractedLink] = []
    for link in parser.links:
        if link.url in seen:
            continue
        seen.add(link.url)
        links.append(link)
    return ExtractedPage(title=title, text=body, links=links)


def text_to_markdown(title: str, url: str, text: str) -> str:
    heading = title.strip() or url
    return f"# {heading}\n\nSource: {url}\n\n{text.strip()}\n"
