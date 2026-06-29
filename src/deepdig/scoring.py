from __future__ import annotations

import re
from urllib.parse import urlsplit


POSITIVE_TERMS = {
    "bug",
    "edge",
    "regression",
    "workaround",
    "patch",
    "flag",
    "undocumented",
    "internal",
    "source",
    "implementation",
    "benchmark",
    "failure",
    "trace",
    "issue",
    "comment",
    "discussion",
    "forum",
    "error",
    "exception",
    "stack",
    "config",
}

NEGATIVE_TERMS = {
    "getting started",
    "introduction",
    "pricing",
    "newsletter",
    "marketing",
    "cookie policy",
    "privacy policy",
    "terms of service",
}

HIGH_SIGNAL_HOST_PARTS = (
    "github.com",
    "gitlab.",
    "sourcehut.",
    "stackoverflow.com",
    "stackexchange.com",
    "discourse.",
    "forum.",
    "groups.google.com",
    "lists.",
    "arxiv.org",
    "openreview.net",
)


def score_url(url: str, goal: str, anchor_text: str = "") -> float:
    haystack = f"{url} {anchor_text}".lower()
    score = 0.0
    goal_terms = {term for term in re.findall(r"[a-zA-Z0-9_]{4,}", goal.lower())}
    score += sum(1.5 for term in goal_terms if term in haystack)
    score += sum(2.0 for term in POSITIVE_TERMS if term in haystack)
    score -= sum(2.5 for term in NEGATIVE_TERMS if term in haystack)
    host = urlsplit(url).netloc.lower()
    if any(part in host for part in HIGH_SIGNAL_HOST_PARTS):
        score += 5.0
    if any(piece in haystack for piece in ("/issues/", "/pull/", "/discussions/", "/forum/", "/docs/", "filetype:pdf")):
        score += 3.0
    if len(url) > 140:
        score -= 0.5
    return score


def novelty_score(text: str, goal: str, source_url: str) -> float:
    lower = text.lower()
    score = 0.0
    score += min(10.0, len(text) / 1200.0)
    score += 4.0 * lower.count("```")
    score += 2.0 * len(re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_]{2,}\.[a-zA-Z_][a-zA-Z0-9_]{2,}\b", text))
    score += 2.0 * len(re.findall(r"\b(error|exception|traceback|stack trace|segfault|deadlock|race condition)\b", lower))
    score += 1.5 * sum(1 for term in POSITIVE_TERMS if term in lower)
    score -= 2.0 * sum(1 for term in NEGATIVE_TERMS if term in lower)
    goal_terms = {term for term in re.findall(r"[a-zA-Z0-9_]{4,}", goal.lower())}
    score += 0.7 * sum(1 for term in goal_terms if term in lower)
    if any(part in source_url.lower() for part in HIGH_SIGNAL_HOST_PARTS):
        score += 3.0
    return round(score, 3)


def chunk_text(text: str, *, max_chars: int = 4500, overlap_chars: int = 500) -> list[str]:
    clean = text.strip()
    if not clean:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(clean):
        end = min(len(clean), start + max_chars)
        if end < len(clean):
            split_at = clean.rfind("\n\n", start, end)
            if split_at > start + max_chars // 2:
                end = split_at
        chunk = clean[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(clean):
            break
        start = max(0, end - overlap_chars)
    return chunks
