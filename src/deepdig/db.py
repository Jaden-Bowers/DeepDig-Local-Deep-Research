from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlsplit

from .util import canonicalize_url, utc_now


SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    goal TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    status TEXT NOT NULL,
    config_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS frontier_urls (
    id INTEGER PRIMARY KEY,
    url TEXT NOT NULL UNIQUE,
    canonical_url TEXT NOT NULL,
    domain TEXT NOT NULL,
    parent_url TEXT,
    discovery_query TEXT,
    source_type TEXT NOT NULL,
    depth INTEGER NOT NULL DEFAULT 0,
    priority_score REAL NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'pending',
    http_status INTEGER,
    retry_count INTEGER NOT NULL DEFAULT 0,
    content_hash TEXT,
    last_seen TEXT NOT NULL,
    robots_allowed INTEGER,
    error TEXT
);

CREATE INDEX IF NOT EXISTS idx_frontier_status_score
ON frontier_urls(status, priority_score DESC, id);

CREATE INDEX IF NOT EXISTS idx_frontier_domain
ON frontier_urls(domain);

CREATE TABLE IF NOT EXISTS fetches (
    id INTEGER PRIMARY KEY,
    url_id INTEGER NOT NULL REFERENCES frontier_urls(id),
    fetched_at TEXT NOT NULL,
    status_code INTEGER,
    content_type TEXT,
    byte_count INTEGER NOT NULL DEFAULT 0,
    elapsed_ms INTEGER NOT NULL DEFAULT 0,
    error TEXT
);

CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY,
    url_id INTEGER NOT NULL REFERENCES frontier_urls(id),
    url TEXT NOT NULL,
    title TEXT,
    content TEXT NOT NULL,
    raw_path TEXT,
    markdown_path TEXT,
    content_hash TEXT NOT NULL UNIQUE,
    fetched_at TEXT NOT NULL,
    metadata_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS links (
    id INTEGER PRIMARY KEY,
    from_url TEXT NOT NULL,
    to_url TEXT NOT NULL,
    anchor_text TEXT,
    depth INTEGER NOT NULL DEFAULT 0,
    score REAL NOT NULL DEFAULT 0,
    UNIQUE(from_url, to_url)
);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    document_id INTEGER NOT NULL REFERENCES documents(id),
    chunk_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    token_estimate INTEGER NOT NULL,
    novelty_score REAL NOT NULL DEFAULT 0,
    metadata_json TEXT NOT NULL,
    UNIQUE(document_id, chunk_index)
);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts
USING fts5(content, url UNINDEXED, title UNINDEXED);

CREATE TABLE IF NOT EXISTS chunk_vectors (
    chunk_id INTEGER PRIMARY KEY REFERENCES chunks(id),
    vector_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS semantic_vectors (
    chunk_id INTEGER PRIMARY KEY REFERENCES chunks(id),
    model_id TEXT NOT NULL,
    dim INTEGER NOT NULL,
    body_hash TEXT NOT NULL,
    vector_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS document_fingerprints (
    document_id INTEGER PRIMARY KEY REFERENCES documents(id),
    simhash TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS claims (
    id INTEGER PRIMARY KEY,
    chunk_id INTEGER REFERENCES chunks(id),
    claim TEXT NOT NULL,
    why_it_matters TEXT,
    applicability TEXT,
    source_url TEXT NOT NULL,
    evidence_span TEXT,
    risk TEXT,
    related_symbols_json TEXT NOT NULL DEFAULT '[]',
    followup_queries_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS artifacts (
    id INTEGER PRIMARY KEY,
    kind TEXT NOT NULL,
    path TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=30000")
    conn.executescript(SCHEMA)
    return conn


def initialize(conn: sqlite3.Connection, goal: str, config: dict[str, Any]) -> None:
    conn.executescript(SCHEMA)
    now = utc_now()
    conn.execute(
        """
        INSERT INTO runs(id, goal, created_at, updated_at, status, config_json)
        VALUES(1, ?, ?, ?, 'running', ?)
        ON CONFLICT(id) DO NOTHING
        """,
        (goal, now, now, json.dumps(config, sort_keys=True)),
    )
    conn.commit()


def get_run(conn: sqlite3.Connection) -> sqlite3.Row:
    row = conn.execute("SELECT * FROM runs WHERE id = 1").fetchone()
    if row is None:
        raise RuntimeError("research.sqlite is not initialized")
    return row


def update_run_status(conn: sqlite3.Connection, status: str) -> None:
    conn.execute("UPDATE runs SET status = ?, updated_at = ? WHERE id = 1", (status, utc_now()))
    conn.commit()


def add_frontier_url(
    conn: sqlite3.Connection,
    url: str,
    *,
    parent_url: str | None,
    discovery_query: str | None,
    source_type: str,
    depth: int,
    priority_score: float,
) -> bool:
    canonical = canonicalize_url(url)
    domain = urlsplit(canonical).netloc.lower()
    if not domain and not canonical.startswith("file:"):
        return False
    if canonical.startswith("file:"):
        domain = "local-file"
    now = utc_now()
    cur = conn.execute(
        """
        INSERT OR IGNORE INTO frontier_urls(
            url, canonical_url, domain, parent_url, discovery_query, source_type,
            depth, priority_score, last_seen
        )
        VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (canonical, canonical, domain, parent_url, discovery_query, source_type, depth, priority_score, now),
    )
    if cur.rowcount == 0:
        conn.execute(
            """
            UPDATE frontier_urls
            SET last_seen = ?, priority_score = MAX(priority_score, ?)
            WHERE canonical_url = ?
            """,
            (now, priority_score, canonical),
        )
        return False
    return True


def add_many_frontier(conn: sqlite3.Connection, rows: Iterable[dict[str, Any]]) -> int:
    count = 0
    with conn:
        for row in rows:
            if add_frontier_url(conn, **row):
                count += 1
    return count


def next_pending(
    conn: sqlite3.Connection,
    *,
    source_type_limits: dict[str, int] | None = None,
    domain_limits: dict[str, int] | None = None,
) -> sqlite3.Row | None:
    rows = conn.execute(
        """
        SELECT * FROM frontier_urls
        WHERE status = 'pending'
        ORDER BY priority_score DESC, depth ASC, id ASC
        LIMIT 5000
        """
    ).fetchall()
    if not rows:
        return None
    source_counts = fetched_counts_by(conn, "source_type") if source_type_limits else {}
    domain_counts = fetched_counts_by(conn, "domain") if domain_limits else {}
    for row in rows:
        source_type = row["source_type"]
        domain = row["domain"]
        if source_type_limits and source_counts.get(source_type, 0) >= source_type_limits.get(source_type, 10**9):
            continue
        if domain_limits and domain_counts.get(domain, 0) >= domain_limits.get(domain, 10**9):
            continue
        return row
    return None


def fetched_counts_by(conn: sqlite3.Connection, column: str) -> dict[str, int]:
    if column not in {"source_type", "domain"}:
        raise ValueError("unsupported frontier count column")
    rows = conn.execute(
        f"SELECT {column} AS name, COUNT(*) AS count FROM frontier_urls WHERE status = 'fetched' GROUP BY {column}"
    ).fetchall()
    return {str(row["name"]): int(row["count"]) for row in rows}


def set_frontier_status(
    conn: sqlite3.Connection,
    url_id: int,
    status: str,
    *,
    http_status: int | None = None,
    robots_allowed: bool | None = None,
    error: str | None = None,
    content_hash: str | None = None,
) -> None:
    conn.execute(
        """
        UPDATE frontier_urls
        SET status = ?, http_status = COALESCE(?, http_status),
            robots_allowed = COALESCE(?, robots_allowed),
            error = ?, content_hash = COALESCE(?, content_hash),
            last_seen = ?
        WHERE id = ?
        """,
        (
            status,
            http_status,
            None if robots_allowed is None else int(robots_allowed),
            error,
            content_hash,
            utc_now(),
            url_id,
        ),
    )
    conn.commit()


def increment_retry(conn: sqlite3.Connection, url_id: int, error: str) -> None:
    conn.execute(
        """
        UPDATE frontier_urls
        SET retry_count = retry_count + 1, error = ?, last_seen = ?
        WHERE id = ?
        """,
        (error, utc_now(), url_id),
    )
    conn.commit()


def insert_fetch(
    conn: sqlite3.Connection,
    *,
    url_id: int,
    status_code: int | None,
    content_type: str | None,
    byte_count: int,
    elapsed_ms: int,
    error: str | None,
) -> None:
    conn.execute(
        """
        INSERT INTO fetches(url_id, fetched_at, status_code, content_type, byte_count, elapsed_ms, error)
        VALUES(?, ?, ?, ?, ?, ?, ?)
        """,
        (url_id, utc_now(), status_code, content_type, byte_count, elapsed_ms, error),
    )
    conn.commit()


def insert_document(
    conn: sqlite3.Connection,
    *,
    url_id: int,
    url: str,
    title: str,
    content: str,
    raw_path: str | None,
    markdown_path: str | None,
    content_hash: str,
    metadata: dict[str, Any],
) -> int | None:
    cur = conn.execute(
        """
        INSERT OR IGNORE INTO documents(
            url_id, url, title, content, raw_path, markdown_path,
            content_hash, fetched_at, metadata_json
        )
        VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            url_id,
            url,
            title,
            content,
            raw_path,
            markdown_path,
            content_hash,
            utc_now(),
            json.dumps(metadata, sort_keys=True),
        ),
    )
    conn.commit()
    if cur.rowcount == 0:
        return None
    return int(cur.lastrowid)


def insert_link(conn: sqlite3.Connection, from_url: str, to_url: str, anchor_text: str, depth: int, score: float) -> None:
    conn.execute(
        """
        INSERT OR IGNORE INTO links(from_url, to_url, anchor_text, depth, score)
        VALUES(?, ?, ?, ?, ?)
        """,
        (from_url, canonicalize_url(to_url), anchor_text[:500], depth, score),
    )


def insert_chunk(
    conn: sqlite3.Connection,
    *,
    document_id: int,
    chunk_index: int,
    content: str,
    token_estimate: int,
    novelty_score: float,
    metadata: dict[str, Any],
    url: str,
    title: str,
) -> int:
    cur = conn.execute(
        """
        INSERT INTO chunks(document_id, chunk_index, content, token_estimate, novelty_score, metadata_json)
        VALUES(?, ?, ?, ?, ?, ?)
        """,
        (document_id, chunk_index, content, token_estimate, novelty_score, json.dumps(metadata, sort_keys=True)),
    )
    chunk_id = int(cur.lastrowid)
    conn.execute(
        "INSERT INTO chunks_fts(rowid, content, url, title) VALUES(?, ?, ?, ?)",
        (chunk_id, content, url, title),
    )
    return chunk_id


def insert_chunk_vector(conn: sqlite3.Connection, chunk_id: int, vector: dict[str, float]) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO chunk_vectors(chunk_id, vector_json) VALUES(?, ?)",
        (chunk_id, json.dumps(vector, sort_keys=True)),
    )


def insert_semantic_vector(
    conn: sqlite3.Connection,
    chunk_id: int,
    *,
    model_id: str,
    dim: int,
    body_hash: str,
    vector: dict[str, float],
) -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO semantic_vectors(chunk_id, model_id, dim, body_hash, vector_json)
        VALUES(?, ?, ?, ?, ?)
        """,
        (chunk_id, model_id, dim, body_hash, json.dumps(vector, sort_keys=True)),
    )


def insert_document_fingerprint(conn: sqlite3.Connection, document_id: int, simhash: int) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO document_fingerprints(document_id, simhash) VALUES(?, ?)",
        (document_id, str(simhash)),
    )


def near_duplicate_document(conn: sqlite3.Connection, simhash: int, max_distance: int = 6) -> sqlite3.Row | None:
    rows = conn.execute(
        """
        SELECT d.id, d.url, d.title, f.simhash
        FROM document_fingerprints f
        JOIN documents d ON d.id = f.document_id
        """
    ).fetchall()
    for row in rows:
        if hamming_distance(int(row["simhash"]), simhash) <= max_distance:
            return row
    return None


def hamming_distance(left: int, right: int) -> int:
    return int(left ^ right).bit_count()


def counts(conn: sqlite3.Connection) -> dict[str, int]:
    names = ["frontier_urls", "fetches", "documents", "links", "chunks", "claims", "chunk_vectors", "semantic_vectors"]
    result = {}
    for name in names:
        result[name] = int(conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0])
    for status in ["pending", "fetched", "skipped", "failed"]:
        result[f"frontier_{status}"] = int(
            conn.execute("SELECT COUNT(*) FROM frontier_urls WHERE status = ?", (status,)).fetchone()[0]
        )
    return result


def search_chunks(conn: sqlite3.Connection, query: str, limit: int = 24) -> list[sqlite3.Row]:
    safe_query = " OR ".join(token for token in re.findall(r"[A-Za-z0-9_]{3,}", query))
    if safe_query:
        rows = conn.execute(
            """
            SELECT c.id, c.content, c.novelty_score, c.metadata_json, d.url, d.title
            FROM chunks_fts f
            JOIN chunks c ON c.id = f.rowid
            JOIN documents d ON d.id = c.document_id
            WHERE chunks_fts MATCH ?
            ORDER BY bm25(chunks_fts), c.novelty_score DESC
            LIMIT ?
            """,
            (safe_query, limit),
        ).fetchall()
        if rows:
            return rows
    return conn.execute(
        """
        SELECT c.id, c.content, c.novelty_score, c.metadata_json, d.url, d.title
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        ORDER BY c.novelty_score DESC, c.id ASC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()


def top_novel_chunks(conn: sqlite3.Connection, limit: int = 24, min_score: float = 0.0) -> list[sqlite3.Row]:
    return conn.execute(
        """
        SELECT c.id, c.content, c.novelty_score, c.metadata_json, d.url, d.title
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        WHERE c.novelty_score >= ?
        ORDER BY c.novelty_score DESC, c.id ASC
        LIMIT ?
        """,
        (min_score, limit),
    ).fetchall()


def insert_claim(
    conn: sqlite3.Connection,
    *,
    chunk_id: int | None,
    claim: str,
    why_it_matters: str,
    applicability: str,
    source_url: str,
    evidence_span: str,
    risk: str,
    related_symbols: list[str],
    followup_queries: list[str],
) -> int:
    existing = conn.execute(
        """
        SELECT id FROM claims
        WHERE lower(trim(claim)) = lower(trim(?))
          AND source_url = ?
        LIMIT 1
        """,
        (claim, source_url),
    ).fetchone()
    if existing is not None:
        return int(existing["id"])
    cur = conn.execute(
        """
        INSERT INTO claims(
            chunk_id, claim, why_it_matters, applicability, source_url,
            evidence_span, risk, related_symbols_json, followup_queries_json, created_at
        )
        VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            chunk_id,
            claim,
            why_it_matters,
            applicability,
            source_url,
            evidence_span,
            risk,
            json.dumps(related_symbols, sort_keys=True),
            json.dumps(followup_queries, sort_keys=True),
            utc_now(),
        ),
    )
    return int(cur.lastrowid)


def hybrid_search_chunks(conn: sqlite3.Connection, query: str, query_vector: dict[str, float], limit: int = 24) -> list[sqlite3.Row]:
    candidates: dict[int, float] = {}
    lexical_rows = search_chunks(conn, query, limit=max(limit * 3, 30))
    for rank, row in enumerate(lexical_rows, start=1):
        candidates[int(row["id"])] = candidates.get(int(row["id"]), 0.0) + 1.0 / (60 + rank)

    vector_rows = conn.execute(
        """
        SELECT c.id, c.content, c.novelty_score, c.metadata_json, d.url, d.title, v.vector_json
        FROM chunk_vectors v
        JOIN chunks c ON c.id = v.chunk_id
        JOIN documents d ON d.id = c.document_id
        """
    ).fetchall()
    scored = []
    for row in vector_rows:
        score = cosine_similarity(query_vector, json.loads(row["vector_json"]))
        if score > 0:
            scored.append((score, row))
    scored.sort(key=lambda item: item[0], reverse=True)
    for rank, (_, row) in enumerate(scored[: max(limit * 3, 30)], start=1):
        candidates[int(row["id"])] = candidates.get(int(row["id"]), 0.0) + 1.0 / (60 + rank)

    if not candidates:
        return lexical_rows[:limit]

    ordered_ids = [chunk_id for chunk_id, _ in sorted(candidates.items(), key=lambda item: item[1], reverse=True)[:limit]]
    placeholders = ",".join("?" for _ in ordered_ids)
    rows = conn.execute(
        f"""
        SELECT c.id, c.content, c.novelty_score, c.metadata_json, d.url, d.title
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        WHERE c.id IN ({placeholders})
        """,
        ordered_ids,
    ).fetchall()
    by_id = {int(row["id"]): row for row in rows}
    return [by_id[chunk_id] for chunk_id in ordered_ids if chunk_id in by_id]


def hybrid_search_chunk_details(
    conn: sqlite3.Connection,
    query: str,
    query_vector: dict[str, float],
    semantic_query_vector: dict[str, float] | None,
    limit: int = 24,
) -> list[dict[str, Any]]:
    if limit <= 0:
        return []
    candidates: dict[int, dict[str, Any]] = {}

    lexical_rows = search_chunks(conn, query, limit=max(limit * 4, 40))
    for rank, row in enumerate(lexical_rows, start=1):
        add_rank_signal(candidates, int(row["id"]), "bm25", rank, 1.0 / (60 + rank))

    vector_rows = conn.execute(
        """
        SELECT c.id, c.content, c.novelty_score, c.metadata_json, d.url, d.title, v.vector_json
        FROM chunk_vectors v
        JOIN chunks c ON c.id = v.chunk_id
        JOIN documents d ON d.id = c.document_id
        """
    ).fetchall()
    scored = []
    for row in vector_rows:
        score = cosine_similarity(query_vector, json.loads(row["vector_json"]))
        if score > 0:
            scored.append((score, row))
    scored.sort(key=lambda item: item[0], reverse=True)
    for rank, (_, row) in enumerate(scored[: max(limit * 4, 40)], start=1):
        add_rank_signal(candidates, int(row["id"]), "sparse-vector", rank, 1.0 / (60 + rank))

    if semantic_query_vector:
        semantic_rows = conn.execute(
            """
            SELECT c.id, s.vector_json
            FROM semantic_vectors s
            JOIN chunks c ON c.id = s.chunk_id
            """
        ).fetchall()
        semantic_scored = []
        for row in semantic_rows:
            score = cosine_similarity(semantic_query_vector, json.loads(row["vector_json"]))
            if score > 0:
                semantic_scored.append((score, row))
        semantic_scored.sort(key=lambda item: item[0], reverse=True)
        for rank, (_, row) in enumerate(semantic_scored[: max(limit * 4, 40)], start=1):
            add_rank_signal(candidates, int(row["id"]), "semantic-vector", rank, 1.0 / (60 + rank))

    if not candidates:
        rows = lexical_rows[:limit]
        return [row_to_detail(row, 0.0, ["fallback"]) for row in rows]

    ordered = sorted(candidates.items(), key=lambda item: item[1]["score"], reverse=True)[:limit]
    ordered_ids = [chunk_id for chunk_id, _ in ordered]
    placeholders = ",".join("?" for _ in ordered_ids)
    rows = conn.execute(
        f"""
        SELECT c.id, c.content, c.novelty_score, c.metadata_json, d.url, d.title
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        WHERE c.id IN ({placeholders})
        """,
        ordered_ids,
    ).fetchall()
    by_id = {int(row["id"]): row for row in rows}
    details = []
    for chunk_id, trace in ordered:
        row = by_id.get(chunk_id)
        if row is not None:
            details.append(row_to_detail(row, float(trace["score"]), trace["signals"]))
    return details


def add_rank_signal(candidates: dict[int, dict[str, Any]], chunk_id: int, signal: str, rank: int, score: float) -> None:
    item = candidates.setdefault(chunk_id, {"score": 0.0, "signals": []})
    item["score"] += score
    item["signals"].append({"signal": signal, "rank": rank})


def row_to_detail(row: sqlite3.Row, retrieval_score: float, signals: list[Any]) -> dict[str, Any]:
    return {
        "chunk_id": int(row["id"]),
        "title": row["title"] or row["url"],
        "url": row["url"],
        "novelty_score": float(row["novelty_score"]),
        "retrieval_score": retrieval_score,
        "retrieval_signals": signals,
        "content": row["content"],
    }


def cosine_similarity(left: dict[str, float], right: dict[str, float]) -> float:
    if not left or not right:
        return 0.0
    dot = sum(value * right.get(key, 0.0) for key, value in left.items())
    left_norm = sum(value * value for value in left.values()) ** 0.5
    right_norm = sum(value * value for value in right.values()) ** 0.5
    if not left_norm or not right_norm:
        return 0.0
    return dot / (left_norm * right_norm)
