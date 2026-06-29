from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from . import db
from .fetch import RobotsCache, fetch_url
from .html_extract import extract_html, text_to_markdown
from .llm import LLMClient, extract_finding_cards, plan_queries, synthesize_report
from .scoring import chunk_text, novelty_score, score_url, simhash, sparse_hash_vector
from .searxng import search as searxng_search
from .sitemap import discover_from_sitemap
from .util import estimate_tokens, read_json, safe_filename, sha256_bytes, sha256_text, slugify, utc_now, write_json


@dataclass(frozen=True)
class RunConfig:
    goal: str
    run_dir: Path
    max_urls: int
    min_sources: int
    max_depth: int
    seed_urls: list[str]
    sitemap_urls: list[str]
    searxng_url: str | None
    llm_base_url: str | None
    llm_model: str | None
    disable_llm: bool
    check_robots: bool
    request_delay: float
    extract_claims: bool
    claim_score_threshold: float
    claim_limit: int


def create_run_dir(goal: str, out: str | None) -> Path:
    if out:
        run_dir = Path(out)
    else:
        stamp = utc_now().replace(":", "").replace("-", "").replace("Z", "")
        run_dir = Path("runs") / f"{stamp}-{slugify(goal, 48)}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "raw").mkdir(exist_ok=True)
    (run_dir / "markdown").mkdir(exist_ok=True)
    return run_dir


def open_client(config: RunConfig) -> LLMClient | None:
    if config.disable_llm:
        return None
    base = config.llm_base_url
    if not base:
        return None
    from .llm import LLMConfig

    return LLMClient(LLMConfig(base_url=base, model=config.llm_model))


def run_config_dict(config: RunConfig) -> dict[str, Any]:
    return {
        "goal": config.goal,
        "max_urls": config.max_urls,
        "min_sources": config.min_sources,
        "effective_source_target": max(config.max_urls, config.min_sources),
        "max_depth": config.max_depth,
        "seed_urls": config.seed_urls,
        "sitemap_urls": config.sitemap_urls,
        "searxng_url": config.searxng_url,
        "llm_base_url": config.llm_base_url,
        "llm_model": config.llm_model,
        "disable_llm": config.disable_llm,
        "check_robots": config.check_robots,
        "request_delay": config.request_delay,
        "extract_claims": config.extract_claims,
        "claim_score_threshold": config.claim_score_threshold,
        "claim_limit": config.claim_limit,
    }


def start_run(config: RunConfig) -> dict[str, Any]:
    conn = db.connect(config.run_dir / "research.sqlite")
    effective_config = run_config_dict(config)
    db.initialize(conn, config.goal, effective_config)
    write_json(config.run_dir / "run_config.json", effective_config)
    client = open_client(config)
    plan = plan_queries(config.goal, client)
    write_json(config.run_dir / "plan.json", plan)
    seed_frontier(conn, config, plan)
    crawl_loop(conn, config)
    claim_count = extract_claims_for_run(conn, config, client)
    write_metrics(conn, config.run_dir, config)
    report_path = generate_report(config.run_dir, client)
    return {"run_dir": str(config.run_dir), "report": str(report_path), "claims_extracted": claim_count, "counts": db.counts(conn)}


def resume_run(run_dir: Path, *, llm_base_url: str | None, llm_model: str | None, disable_llm: bool) -> dict[str, Any]:
    conn = db.connect(run_dir / "research.sqlite")
    run = db.get_run(conn)
    stored = json.loads(run["config_json"])
    config = RunConfig(
        goal=run["goal"],
        run_dir=run_dir,
        max_urls=int(stored.get("max_urls", 100)),
        min_sources=int(stored.get("min_sources", 0)),
        max_depth=int(stored.get("max_depth", 2)),
        seed_urls=list(stored.get("seed_urls", [])),
        sitemap_urls=list(stored.get("sitemap_urls", [])),
        searxng_url=stored.get("searxng_url"),
        llm_base_url=llm_base_url or stored.get("llm_base_url"),
        llm_model=llm_model or stored.get("llm_model"),
        disable_llm=disable_llm,
        check_robots=bool(stored.get("check_robots", True)),
        request_delay=float(stored.get("request_delay", 1.0)),
        extract_claims=bool(stored.get("extract_claims", True)),
        claim_score_threshold=float(stored.get("claim_score_threshold", 8.0)),
        claim_limit=int(stored.get("claim_limit", 24)),
    )
    client = open_client(config)
    db.update_run_status(conn, "running")
    crawl_loop(conn, config)
    claim_count = extract_claims_for_run(conn, config, client)
    write_metrics(conn, run_dir, config)
    report_path = generate_report(run_dir, client)
    return {"run_dir": str(run_dir), "report": str(report_path), "claims_extracted": claim_count, "counts": db.counts(conn)}


def seed_frontier(conn, config: RunConfig, plan: dict[str, Any]) -> None:
    rows = []
    for url in config.seed_urls:
        rows.append(
            {
                "url": url,
                "parent_url": None,
                "discovery_query": "manual seed",
                "source_type": "manual",
                "depth": 0,
                "priority_score": score_url(url, config.goal),
            }
        )
    if config.searxng_url:
        for query in plan.get("queries", [])[:12]:
            try:
                results = searxng_search(config.searxng_url, str(query), limit=10)
            except Exception:
                continue
            for item in results:
                rows.append(
                    {
                        "url": item["url"],
                        "parent_url": None,
                        "discovery_query": str(query),
                        "source_type": "searxng",
                        "depth": 0,
                        "priority_score": score_url(item["url"], config.goal, item.get("title", "")),
                    }
                )
    for sitemap_url in config.sitemap_urls:
        for item in discover_from_sitemap(sitemap_url, limit=500):
            rows.append(
                {
                    "url": item.url,
                    "parent_url": None,
                    "discovery_query": item.source,
                    "source_type": "sitemap",
                    "depth": 0,
                    "priority_score": score_url(item.url, config.goal),
                }
            )
    db.add_many_frontier(conn, rows)


def crawl_loop(conn, config: RunConfig) -> None:
    robots = RobotsCache()
    processed = db.counts(conn)["frontier_fetched"]
    target_sources = max(config.max_urls, config.min_sources)
    last_host = None
    exhausted_before_minimum = False
    while processed < target_sources:
        row = db.next_pending(conn)
        if row is None:
            exhausted_before_minimum = processed < config.min_sources
            break
        url = row["url"]
        host = urlsplit(url).netloc
        if last_host == host and config.request_delay > 0:
            time.sleep(config.request_delay)
        last_host = host
        result = fetch_url(url, robots=robots, check_robots=config.check_robots)
        db.insert_fetch(
            conn,
            url_id=row["id"],
            status_code=result.status_code,
            content_type=result.content_type,
            byte_count=len(result.body),
            elapsed_ms=result.elapsed_ms,
            error=result.error,
        )
        if not result.robots_allowed:
            db.set_frontier_status(conn, row["id"], "skipped", robots_allowed=False, error=result.error)
            continue
        if result.error and not result.body:
            if row["retry_count"] < 2:
                db.increment_retry(conn, row["id"], result.error)
            else:
                db.set_frontier_status(conn, row["id"], "failed", http_status=result.status_code, error=result.error)
            continue
        if result.status_code and result.status_code >= 400 and not result.body:
            db.set_frontier_status(conn, row["id"], "failed", http_status=result.status_code, error=result.error)
            continue
        content_hash = sha256_bytes(result.body)
        raw_path = save_raw(config.run_dir, content_hash, result.body, result.content_type)
        if not is_text_like(result.content_type):
            db.set_frontier_status(conn, row["id"], "skipped", http_status=result.status_code, content_hash=content_hash, error="non-text content")
            continue
        page = extract_html(result.body, result.url, result.content_type)
        if len(page.text) < 200:
            db.set_frontier_status(conn, row["id"], "skipped", http_status=result.status_code, content_hash=content_hash, error="too little text")
            continue
        document_simhash = simhash(page.text)
        duplicate = db.near_duplicate_document(conn, document_simhash)
        if duplicate is not None:
            db.set_frontier_status(
                conn,
                row["id"],
                "skipped",
                http_status=result.status_code,
                content_hash=content_hash,
                error=f"near duplicate of {duplicate['url']}",
            )
            continue
        markdown = text_to_markdown(page.title, result.url, page.text)
        markdown_path = save_markdown(config.run_dir, content_hash, markdown)
        document_id = db.insert_document(
            conn,
            url_id=row["id"],
            url=result.url,
            title=page.title,
            content=page.text,
            raw_path=str(raw_path.relative_to(config.run_dir)),
            markdown_path=str(markdown_path.relative_to(config.run_dir)),
            content_hash=sha256_text(page.text),
            metadata={"content_type": result.content_type, "source_frontier_id": row["id"]},
        )
        if document_id is None:
            db.set_frontier_status(conn, row["id"], "skipped", http_status=result.status_code, content_hash=content_hash, error="duplicate content")
            continue
        with conn:
            db.insert_document_fingerprint(conn, document_id, document_simhash)
            for index, chunk in enumerate(chunk_text(page.text)):
                score = novelty_score(chunk, config.goal, result.url)
                chunk_id = db.insert_chunk(
                    conn,
                    document_id=document_id,
                    chunk_index=index,
                    content=chunk,
                    token_estimate=estimate_tokens(chunk),
                    novelty_score=score,
                    metadata={"source_url": result.url},
                    url=result.url,
                    title=page.title,
                )
                db.insert_chunk_vector(conn, chunk_id, sparse_hash_vector(chunk))
            if row["depth"] < config.max_depth:
                for link in page.links:
                    link_score = score_url(link.url, config.goal, link.text)
                    db.insert_link(conn, result.url, link.url, link.text, row["depth"] + 1, link_score)
                    db.add_frontier_url(
                        conn,
                        link.url,
                        parent_url=result.url,
                        discovery_query=row["discovery_query"],
                        source_type="page-link",
                        depth=row["depth"] + 1,
                        priority_score=link_score,
                    )
        db.set_frontier_status(conn, row["id"], "fetched", http_status=result.status_code, content_hash=content_hash)
        processed += 1
    if exhausted_before_minimum:
        db.update_run_status(conn, "frontier_exhausted_before_min_sources")
    else:
        db.update_run_status(conn, "completed" if db.next_pending(conn) is None or processed >= target_sources else "paused")


def extract_claims_for_run(conn, config: RunConfig, client: LLMClient | None) -> int:
    if not config.extract_claims or client is None:
        return 0
    existing = db.counts(conn)["claims"]
    if existing >= config.claim_limit:
        return 0
    rows = db.top_novel_chunks(
        conn,
        limit=max(config.claim_limit - existing, 0),
        min_score=config.claim_score_threshold,
    )
    inserted = 0
    with conn:
        for row in rows:
            cards = extract_finding_cards(
                config.goal,
                {
                    "content": row["content"],
                    "url": row["url"],
                    "title": row["title"] or row["url"],
                    "novelty_score": str(row["novelty_score"]),
                },
                client,
            )
            for card in cards:
                db.insert_claim(
                    conn,
                    chunk_id=int(row["id"]),
                    claim=card["claim"],
                    why_it_matters=card["why_it_matters"],
                    applicability=card["applicability"],
                    source_url=row["url"],
                    evidence_span=card["evidence_span"],
                    risk=card["risk"],
                    related_symbols=card["related_symbols"],
                    followup_queries=card["followup_queries"],
                )
                inserted += 1
                if db.counts(conn)["claims"] >= config.claim_limit:
                    return inserted
    return inserted


def write_metrics(conn, run_dir: Path, config: RunConfig) -> None:
    current = db.counts(conn)
    fetched = current["frontier_fetched"]
    useful_chunks = int(
        conn.execute("SELECT COUNT(*) FROM chunks WHERE novelty_score >= ?", (config.claim_score_threshold,)).fetchone()[0]
    )
    metrics = {
        "created_at": utc_now(),
        "max_urls": config.max_urls,
        "min_sources": config.min_sources,
        "effective_source_target": max(config.max_urls, config.min_sources),
        "fetched_sources": fetched,
        "minimum_met": fetched >= config.min_sources,
        "useful_chunks": useful_chunks,
        "useful_chunks_per_100_sources": round((useful_chunks / fetched) * 100, 3) if fetched else 0,
        "frontier_pending": current["frontier_pending"],
        "frontier_failed": current["frontier_failed"],
        "frontier_skipped": current["frontier_skipped"],
        "claims": current["claims"],
    }
    write_json(run_dir / "metrics.json", metrics)


def is_text_like(content_type: str | None) -> bool:
    if not content_type:
        return True
    lower = content_type.lower()
    return any(value in lower for value in ("text/html", "application/xhtml", "text/plain", "text/markdown", "application/xml", "text/xml"))


def save_raw(run_dir: Path, content_hash: str, body: bytes, content_type: str | None) -> Path:
    suffix = ".html" if is_text_like(content_type) else ".bin"
    path = run_dir / "raw" / safe_filename(content_hash, suffix)
    if not path.exists():
        path.write_bytes(body)
    return path


def save_markdown(run_dir: Path, content_hash: str, markdown: str) -> Path:
    path = run_dir / "markdown" / safe_filename(content_hash, ".md")
    if not path.exists():
        path.write_text(markdown, encoding="utf-8")
    return path


def status(run_dir: Path) -> dict[str, Any]:
    conn = db.connect(run_dir / "research.sqlite")
    run = db.get_run(conn)
    metrics = read_json(run_dir / "metrics.json", default={})
    return {
        "run_dir": str(run_dir),
        "goal": run["goal"],
        "status": run["status"],
        "created_at": run["created_at"],
        "updated_at": run["updated_at"],
        "counts": db.counts(conn),
        "metrics": metrics,
    }


def generate_report(run_dir: Path, client: LLMClient | None) -> Path:
    conn = db.connect(run_dir / "research.sqlite")
    run = db.get_run(conn)
    rows = db.hybrid_search_chunks(conn, run["goal"], sparse_hash_vector(run["goal"]), limit=24)
    chunks = [
        {
            "content": row["content"],
            "url": row["url"],
            "title": row["title"] or row["url"],
            "novelty_score": str(row["novelty_score"]),
        }
        for row in rows
    ]
    report = synthesize_report(run["goal"], chunks, client)
    path = run_dir / "report.md"
    path.write_text(report.strip() + "\n", encoding="utf-8")
    conn.execute(
        "INSERT INTO artifacts(kind, path, metadata_json, created_at) VALUES(?, ?, ?, ?)",
        ("report", "report.md", json.dumps({"chunk_count": len(chunks)}, sort_keys=True), utc_now()),
    )
    conn.commit()
    return path


def export_bundle(run_dir: Path, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ["research.sqlite", "report.md", "plan.json", "metrics.json", "run_config.json"]:
        src = run_dir / name
        if src.exists():
            shutil.copy2(src, out_dir / name)
    for name in ["raw", "markdown"]:
        src_dir = run_dir / name
        dst_dir = out_dir / name
        if dst_dir.exists():
            shutil.rmtree(dst_dir)
        if src_dir.exists():
            shutil.copytree(src_dir, dst_dir)
    manifest = {
        "created_at": utc_now(),
        "source_run": str(run_dir),
        "files": ["research.sqlite", "report.md", "plan.json", "metrics.json", "run_config.json", "raw/", "markdown/"],
        "retrieval": "SQLite FTS5 plus local sparse hash vectors fused with reciprocal rank fusion",
    }
    write_json(out_dir / "manifest.json", manifest)
    return out_dir
