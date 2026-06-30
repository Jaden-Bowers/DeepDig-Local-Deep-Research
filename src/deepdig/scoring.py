from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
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

ARCHIVAL_HOST_PARTS = (
    "webcache.",
    "archive.",
    "web.archive.org",
    "mail-archive.com",
    "marc.info",
    "narkive.com",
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
    if any(part in host for part in ARCHIVAL_HOST_PARTS):
        score += 4.0
    if any(piece in haystack for piece in ("/issues/", "/pull/", "/discussions/", "/forum/", "/docs/", "filetype:pdf")):
        score += 3.0
    if any(piece in haystack for piece in ("/pdf", ".pdf", "arxiv", "openreview", "paper", "proceedings")):
        score += 2.5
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
    if any(part in source_url.lower() for part in ARCHIVAL_HOST_PARTS):
        score += 2.0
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


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in re.findall(r"[a-zA-Z][a-zA-Z0-9_./:-]{2,}", text)]


def sparse_hash_vector(text: str, dimensions: int = 256) -> dict[str, float]:
    counts = Counter(tokenize(text))
    if not counts:
        return {}
    vector: dict[str, float] = {}
    for token, count in counts.items():
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
        bucket = int.from_bytes(digest, "big") % dimensions
        key = str(bucket)
        vector[key] = vector.get(key, 0.0) + 1.0 + math.log(count)
    norm = sum(value * value for value in vector.values()) ** 0.5
    if not norm:
        return vector
    return {key: round(value / norm, 6) for key, value in vector.items()}


def semantic_hash_vector(text: str, dimensions: int = 768) -> dict[str, float]:
    tokens = tokenize(text)
    if not tokens:
        return {}
    features = Counter(tokens)
    for left, right in zip(tokens, tokens[1:]):
        features[f"{left} {right}"] += 0.65
    vector: dict[str, float] = {}
    for token, count in features.items():
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4, person=b"semantic").digest()
        bucket = int.from_bytes(digest, "big") % dimensions
        key = str(bucket)
        vector[key] = vector.get(key, 0.0) + 1.0 + math.log(float(count))
    norm = sum(value * value for value in vector.values()) ** 0.5
    if not norm:
        return vector
    return {key: round(value / norm, 6) for key, value in vector.items()}


def simhash(text: str) -> int:
    tokens = tokenize(text)
    if not tokens:
        return 0
    weights = Counter(tokens)
    bits = [0.0] * 64
    for token, weight in weights.items():
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "big")
        for index in range(64):
            if value & (1 << index):
                bits[index] += weight
            else:
                bits[index] -= weight
    result = 0
    for index, bit in enumerate(bits):
        if bit > 0:
            result |= 1 << index
    return result
