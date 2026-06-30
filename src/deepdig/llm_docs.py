from __future__ import annotations

from urllib.parse import urlsplit, urlunsplit


def llm_doc_candidates(url: str) -> list[str]:
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        return []
    root = urlunsplit((parts.scheme, parts.netloc, "", "", ""))
    candidates = [
        f"{root}/llms.txt",
        f"{root}/llms-full.txt",
        f"{root}/full-documentation.txt",
    ]
    path = parts.path.rstrip("/")
    if path and not path.endswith((".pdf", ".zip", ".gz")):
        candidates.append(urlunsplit((parts.scheme, parts.netloc, f"{path}.md", "", "")))
    return candidates
