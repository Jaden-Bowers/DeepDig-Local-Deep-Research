from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from . import db
from .arxiv import search_arxiv
from .browser_fetch import has_spa_signals, render_with_playwright
from .compression import compress_evidence_text
from .documents import convert_local_document, suffix_for_document
from .fetch import RobotsCache, fetch_url
from .frontier import default_domain_limits, default_source_type_limits, frontier_decision, is_low_value_content
from .github import search_github_issues
from .html_extract import extract_html, text_to_markdown
from .llm_docs import llm_doc_candidates
from .llm import LLMClient, extract_finding_cards, plan_queries, synthesize_report
from .openalex import search_openalex
from .scoring import chunk_text, novelty_score, score_url, semantic_hash_vector, simhash, sparse_hash_vector
from .searxng import search as searxng_search
from .sitemap import discover_from_sitemap
from .stackexchange import search_stackexchange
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
    local_documents: list[str] = field(default_factory=list)
    arxiv_enabled: bool = False
    arxiv_queries: list[str] = field(default_factory=list)
    arxiv_max_results: int = 50
    github_enabled: bool = False
    github_queries: list[str] = field(default_factory=list)
    github_max_results: int = 30
    openalex_enabled: bool = False
    openalex_queries: list[str] = field(default_factory=list)
    openalex_max_results: int = 25
    stackexchange_enabled: bool = False
    stackexchange_queries: list[str] = field(default_factory=list)
    stackexchange_site: str = "stackoverflow"
    stackexchange_max_results: int = 30
    mailing_list_queries: list[str] = field(default_factory=list)
    discover_llm_docs: bool = True
    playwright_fallback: bool = False
    source_type_limits: dict[str, int] = field(default_factory=dict)
    domain_limits: dict[str, int] = field(default_factory=dict)
    claim_chunk_limit: int = 12
    claim_time_budget_seconds: int = 300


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
        "local_documents": config.local_documents,
        "sitemap_urls": config.sitemap_urls,
        "searxng_url": config.searxng_url,
        "arxiv_enabled": config.arxiv_enabled,
        "arxiv_queries": config.arxiv_queries,
        "arxiv_max_results": config.arxiv_max_results,
        "github_enabled": config.github_enabled,
        "github_queries": config.github_queries,
        "github_max_results": config.github_max_results,
        "openalex_enabled": config.openalex_enabled,
        "openalex_queries": config.openalex_queries,
        "openalex_max_results": config.openalex_max_results,
        "stackexchange_enabled": config.stackexchange_enabled,
        "stackexchange_queries": config.stackexchange_queries,
        "stackexchange_site": config.stackexchange_site,
        "stackexchange_max_results": config.stackexchange_max_results,
        "mailing_list_queries": config.mailing_list_queries,
        "discover_llm_docs": config.discover_llm_docs,
        "playwright_fallback": config.playwright_fallback,
        "source_type_limits": config.source_type_limits,
        "domain_limits": config.domain_limits,
        "claim_chunk_limit": config.claim_chunk_limit,
        "claim_time_budget_seconds": config.claim_time_budget_seconds,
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
    try:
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
        counts = db.counts(conn)
        return {"run_dir": str(config.run_dir), "report": str(report_path), "claims_extracted": claim_count, "counts": counts}
    finally:
        conn.close()


def resume_run(run_dir: Path, *, llm_base_url: str | None, llm_model: str | None, disable_llm: bool) -> dict[str, Any]:
    conn = db.connect(run_dir / "research.sqlite")
    try:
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
            local_documents=list(stored.get("local_documents", [])),
            arxiv_enabled=bool(stored.get("arxiv_enabled", False)),
            arxiv_queries=list(stored.get("arxiv_queries", [])),
            arxiv_max_results=int(stored.get("arxiv_max_results", 50)),
            github_enabled=bool(stored.get("github_enabled", False)),
            github_queries=list(stored.get("github_queries", [])),
            github_max_results=int(stored.get("github_max_results", 30)),
            openalex_enabled=bool(stored.get("openalex_enabled", False)),
            openalex_queries=list(stored.get("openalex_queries", [])),
            openalex_max_results=int(stored.get("openalex_max_results", 25)),
            stackexchange_enabled=bool(stored.get("stackexchange_enabled", False)),
            stackexchange_queries=list(stored.get("stackexchange_queries", [])),
            stackexchange_site=str(stored.get("stackexchange_site", "stackoverflow")),
            stackexchange_max_results=int(stored.get("stackexchange_max_results", 30)),
            mailing_list_queries=list(stored.get("mailing_list_queries", [])),
            discover_llm_docs=bool(stored.get("discover_llm_docs", True)),
            playwright_fallback=bool(stored.get("playwright_fallback", False)),
            source_type_limits=dict(stored.get("source_type_limits", {})),
            domain_limits=dict(stored.get("domain_limits", {})),
            claim_chunk_limit=int(stored.get("claim_chunk_limit", 12)),
            claim_time_budget_seconds=int(stored.get("claim_time_budget_seconds", 300)),
        )
        client = open_client(config)
        db.update_run_status(conn, "running")
        crawl_loop(conn, config)
        claim_count = extract_claims_for_run(conn, config, client)
        write_metrics(conn, run_dir, config)
        report_path = generate_report(run_dir, client)
        counts = db.counts(conn)
        return {"run_dir": str(run_dir), "report": str(report_path), "claims_extracted": claim_count, "counts": counts}
    finally:
        conn.close()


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
    for document in config.local_documents:
        path = Path(document).expanduser().resolve()
        if not path.exists():
            append_event(config.run_dir, "local_document_missing", {"path": str(path)})
            continue
        url = path.as_uri()
        rows.append(
            {
                "url": url,
                "parent_url": None,
                "discovery_query": "local document",
                "source_type": "local-document",
                "depth": 0,
                "priority_score": score_url(url, config.goal, path.name),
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
        for query in config.mailing_list_queries:
            scoped_query = f"({query}) (site:mail-archive.com OR site:marc.info OR site:lists.gnu.org OR site:lore.kernel.org)"
            try:
                results = searxng_search(config.searxng_url, scoped_query, limit=20)
            except Exception as exc:
                append_event(config.run_dir, "connector_error", {"connector": "mailing-list", "query": query, "error": str(exc)})
                continue
            for item in results:
                rows.append(
                    {
                        "url": item["url"],
                        "parent_url": None,
                        "discovery_query": scoped_query,
                        "source_type": "mailing-list-search",
                        "depth": 0,
                        "priority_score": score_url(item["url"], config.goal, item.get("title", "")),
                    }
                )
    for query in connector_queries(config.arxiv_enabled, config.arxiv_queries, plan):
        try:
            results = search_arxiv(query, max_results=config.arxiv_max_results)
        except Exception as exc:
            append_event(config.run_dir, "connector_error", {"connector": "arxiv", "query": query, "error": str(exc)})
            continue
        for item in results:
            url = item.pdf_url or item.url
            rows.append(
                {
                    "url": url,
                    "parent_url": None,
                    "discovery_query": query,
                    "source_type": "arxiv",
                    "depth": 0,
                    "priority_score": score_url(url, config.goal, f"{item.title} {item.summary}"),
                }
            )
    for query in connector_queries(config.github_enabled, config.github_queries, plan):
        try:
            results = search_github_issues(query, max_results=config.github_max_results)
        except Exception as exc:
            append_event(config.run_dir, "connector_error", {"connector": "github", "query": query, "error": str(exc)})
            continue
        for item in results:
            rows.append(
                {
                    "url": item.url,
                    "parent_url": None,
                    "discovery_query": query,
                    "source_type": "github-issue",
                    "depth": 0,
                    "priority_score": score_url(item.url, config.goal, f"{item.title} {item.body}"),
                }
            )
    for query in connector_queries(config.openalex_enabled, config.openalex_queries, plan):
        try:
            results = search_openalex(query, max_results=config.openalex_max_results)
        except Exception as exc:
            append_event(config.run_dir, "connector_error", {"connector": "openalex", "query": query, "error": str(exc)})
            continue
        for item in results:
            rows.append(
                {
                    "url": item.url,
                    "parent_url": None,
                    "discovery_query": query,
                    "source_type": "openalex",
                    "depth": 0,
                    "priority_score": score_url(item.url, config.goal, f"{item.title} {item.abstract}"),
                }
            )
    for query in connector_queries(config.stackexchange_enabled, config.stackexchange_queries, plan):
        try:
            results = search_stackexchange(
                query,
                site=config.stackexchange_site,
                max_results=config.stackexchange_max_results,
            )
        except Exception as exc:
            append_event(config.run_dir, "connector_error", {"connector": "stackexchange", "query": query, "error": str(exc)})
            continue
        for item in results:
            rows.append(
                {
                    "url": item.url,
                    "parent_url": None,
                    "discovery_query": query,
                    "source_type": "stackexchange",
                    "depth": 0,
                    "priority_score": score_url(item.url, config.goal, f"{item.title} {' '.join(item.tags)}"),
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
    rows = prepare_frontier_rows(rows, config)
    added = db.add_many_frontier(conn, rows)
    append_event(config.run_dir, "frontier_seeded", {"discovered": len(rows), "added": added})


def prepare_frontier_rows(rows: list[dict[str, Any]], config: RunConfig) -> list[dict[str, Any]]:
    prepared: list[dict[str, Any]] = []
    seen_llm_domains: set[str] = set()
    for row in rows:
        decision = frontier_decision(
            str(row["url"]),
            source_type=str(row["source_type"]),
            anchor_text=str(row.get("discovery_query") or ""),
        )
        if not decision.allowed:
            append_event(config.run_dir, "frontier_filtered", {"url": row["url"], "reason": decision.reason})
            continue
        row = {**row, "priority_score": float(row["priority_score"]) + decision.priority_delta}
        prepared.append(row)
        if not config.discover_llm_docs:
            continue
        parts = urlsplit(str(row["url"]))
        domain_key = f"{parts.scheme}://{parts.netloc}".lower()
        if not parts.netloc or domain_key in seen_llm_domains:
            continue
        seen_llm_domains.add(domain_key)
        for candidate in llm_doc_candidates(str(row["url"])):
            prepared.append(
                {
                    "url": candidate,
                    "parent_url": row["url"],
                    "discovery_query": "llm docs probe",
                    "source_type": "llm-docs",
                    "depth": 0,
                    "priority_score": score_url(candidate, config.goal, "llms.txt markdown documentation") + 6.0,
                }
            )
    return prepared


def connector_queries(enabled: bool, explicit_queries: list[str], plan: dict[str, Any]) -> list[str]:
    queries = [query for query in explicit_queries if query.strip()]
    if enabled:
        queries.extend(str(query) for query in plan.get("queries", [])[:8])
    seen = set()
    unique = []
    for query in queries:
        normalized = " ".join(query.split())
        if normalized and normalized.lower() not in seen:
            seen.add(normalized.lower())
            unique.append(normalized)
    return unique


def effective_source_type_limits(config: RunConfig, target_sources: int) -> dict[str, int]:
    limits = default_source_type_limits(target_sources)
    for name, value in config.source_type_limits.items():
        limits[str(name)] = max(0, int(value))
    return limits


def effective_domain_limits(config: RunConfig, target_sources: int) -> dict[str, int]:
    limits = default_domain_limits(target_sources)
    for name, value in config.domain_limits.items():
        limits[str(name).lower()] = max(0, int(value))
    return limits


def should_try_playwright(text: str, url: str, raw_html: bytes | str | None = None) -> bool:
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"}:
        return False
    lower = text.lower()
    return (
        len(text) < 1200
        or (raw_html is not None and has_spa_signals(raw_html))
        or lower.count("enable javascript") > 0
        or lower.count("there was an error while loading") > 0
        or lower.count("loading...") >= 3
    )


def crawl_loop(conn, config: RunConfig) -> None:
    robots = RobotsCache()
    processed = db.counts(conn)["frontier_fetched"]
    target_sources = max(config.max_urls, config.min_sources)
    source_type_limits = effective_source_type_limits(config, target_sources)
    domain_limits = effective_domain_limits(config, target_sources)
    last_request_by_host: dict[str, float] = {}
    exhausted_before_minimum = False
    while processed < target_sources:
        row = db.next_pending(conn, source_type_limits=source_type_limits, domain_limits=domain_limits)
        if row is None:
            exhausted_before_minimum = processed < config.min_sources
            break
        url = row["url"]
        host = urlsplit(url).netloc or "local-file"
        if config.request_delay > 0 and host in last_request_by_host:
            remaining = config.request_delay - (time.monotonic() - last_request_by_host[host])
            if remaining > 0:
                time.sleep(remaining)
        last_request_by_host[host] = time.monotonic()
        append_event(config.run_dir, "fetch_start", {"url": url, "frontier_id": row["id"], "processed": processed, "target": target_sources})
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
            append_event(config.run_dir, "fetch_skip", {"url": url, "reason": result.error or "robots"})
            continue
        if result.error and not result.body:
            if row["retry_count"] < 2:
                db.increment_retry(conn, row["id"], result.error)
                append_event(config.run_dir, "fetch_retry", {"url": url, "error": result.error, "retry_count": row["retry_count"] + 1})
            else:
                db.set_frontier_status(conn, row["id"], "failed", http_status=result.status_code, error=result.error)
                append_event(config.run_dir, "fetch_failed", {"url": url, "error": result.error})
            continue
        if result.status_code and result.status_code >= 400 and not result.body:
            db.set_frontier_status(conn, row["id"], "failed", http_status=result.status_code, error=result.error)
            append_event(config.run_dir, "fetch_failed", {"url": url, "status_code": result.status_code, "error": result.error})
            continue
        content_hash = sha256_bytes(result.body)
        raw_path = save_raw(config.run_dir, content_hash, result.body, result.content_type, result.url)
        conversion_engine = "html-extract"
        if is_text_like(result.content_type):
            page = extract_html(result.body, result.url, result.content_type)
            markdown = text_to_markdown(page.title, result.url, page.text)
            if config.playwright_fallback and should_try_playwright(page.text, result.url, result.body):
                rendered = render_with_playwright(result.url)
                if rendered and rendered.html and not rendered.error:
                    rendered_page = extract_html(rendered.html, rendered.url, "text/html; charset=utf-8")
                    if len(rendered_page.text) > len(page.text):
                        page = rendered_page
                        markdown = text_to_markdown(page.title, rendered.url, page.text)
                        result = result.__class__(
                            url=rendered.url,
                            status_code=result.status_code,
                            content_type=result.content_type,
                            body=result.body,
                            elapsed_ms=result.elapsed_ms + rendered.elapsed_ms,
                            error=result.error,
                            robots_allowed=result.robots_allowed,
                        )
                        conversion_engine = "playwright-html-extract"
                        append_event(config.run_dir, "playwright_fallback_used", {"url": url, "rendered_url": rendered.url})
                elif rendered and rendered.error:
                    append_event(config.run_dir, "playwright_fallback_failed", {"url": url, "error": rendered.error})
        else:
            try:
                converted = convert_local_document(raw_path, source_url=result.url)
            except Exception as exc:
                db.set_frontier_status(
                    conn,
                    row["id"],
                    "skipped",
                    http_status=result.status_code,
                    content_hash=content_hash,
                    error=str(exc),
                )
                append_event(config.run_dir, "document_conversion_failed", {"url": url, "error": str(exc)})
                continue
            from .html_extract import ExtractedPage

            page = ExtractedPage(title=converted.title, text=converted.markdown, links=[])
            markdown = converted.markdown
            conversion_engine = converted.engine
        low_value_reason = is_low_value_content(page.text, result.url)
        if low_value_reason:
            db.set_frontier_status(conn, row["id"], "skipped", http_status=result.status_code, content_hash=content_hash, error=low_value_reason)
            append_event(config.run_dir, "fetch_skip", {"url": url, "reason": low_value_reason})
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
            append_event(config.run_dir, "fetch_skip", {"url": url, "reason": f"near duplicate of {duplicate['url']}"})
            continue
        markdown_path = save_markdown(config.run_dir, content_hash, markdown if markdown.startswith("#") else text_to_markdown(page.title, result.url, markdown))
        document_id = db.insert_document(
            conn,
            url_id=row["id"],
            url=result.url,
            title=page.title,
            content=page.text,
            raw_path=str(raw_path.relative_to(config.run_dir)),
            markdown_path=str(markdown_path.relative_to(config.run_dir)),
            content_hash=sha256_text(page.text),
            metadata={"content_type": result.content_type, "source_frontier_id": row["id"], "conversion_engine": conversion_engine},
        )
        if document_id is None:
            db.set_frontier_status(conn, row["id"], "skipped", http_status=result.status_code, content_hash=content_hash, error="duplicate content")
            append_event(config.run_dir, "fetch_skip", {"url": url, "reason": "duplicate content"})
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
                db.insert_semantic_vector(
                    conn,
                    chunk_id,
                    model_id="deepdig-semantic-hash-v1",
                    dim=768,
                    body_hash=sha256_text(chunk),
                    vector=semantic_hash_vector(chunk),
                )
            if row["depth"] < config.max_depth:
                for link in page.links:
                    decision = frontier_decision(link.url, source_type="page-link", anchor_text=link.text)
                    if not decision.allowed:
                        append_event(config.run_dir, "frontier_filtered", {"url": link.url, "reason": decision.reason, "parent_url": result.url})
                        continue
                    link_score = score_url(link.url, config.goal, link.text)
                    db.insert_link(conn, result.url, link.url, link.text, row["depth"] + 1, link_score)
                    db.add_frontier_url(
                        conn,
                        link.url,
                        parent_url=result.url,
                        discovery_query=row["discovery_query"],
                        source_type="page-link",
                        depth=row["depth"] + 1,
                        priority_score=link_score + decision.priority_delta,
                    )
        db.set_frontier_status(conn, row["id"], "fetched", http_status=result.status_code, content_hash=content_hash)
        processed += 1
        if processed % 25 == 0 or processed >= target_sources:
            append_event(config.run_dir, "progress", {"fetched": processed, "target": target_sources, "counts": db.counts(conn)})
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
    remaining = max(config.claim_limit - existing, 0)
    row_limit = min(remaining, max(1, config.claim_chunk_limit))
    rows = db.top_novel_chunks(
        conn,
        limit=row_limit,
        min_score=config.claim_score_threshold,
    )
    inserted = 0
    followup_queries: list[str] = []
    started = time.monotonic()
    append_event(
        config.run_dir,
        "claim_extract_start",
        {"candidate_chunks": len(rows), "claim_limit": config.claim_limit, "time_budget_seconds": config.claim_time_budget_seconds},
    )
    for index, row in enumerate(rows, start=1):
        if config.claim_time_budget_seconds > 0 and time.monotonic() - started >= config.claim_time_budget_seconds:
            append_event(config.run_dir, "claim_extract_time_budget", {"processed_chunks": index - 1, "inserted": inserted})
            break
        cards = extract_finding_cards(
            config.goal,
            {
                "content": compress_evidence_text(row["content"], max_chars=4500),
                "url": row["url"],
                "title": row["title"] or row["url"],
                "novelty_score": str(row["novelty_score"]),
            },
            client,
        )
        for card in cards:
            before_claims = db.counts(conn)["claims"]
            with conn:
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
            if db.counts(conn)["claims"] > before_claims:
                inserted += 1
                followup_queries.extend(str(query) for query in card["followup_queries"])
            if db.counts(conn)["claims"] >= config.claim_limit:
                enqueue_followup_queries(conn, config, followup_queries)
                append_event(config.run_dir, "claim_extract_done", {"processed_chunks": index, "inserted": inserted})
                return inserted
        append_event(config.run_dir, "claim_extract_progress", {"processed_chunks": index, "candidate_chunks": len(rows), "inserted": inserted})
    enqueue_followup_queries(conn, config, followup_queries)
    append_event(config.run_dir, "claim_extract_done", {"processed_chunks": len(rows), "inserted": inserted})
    return inserted


def enqueue_followup_queries(conn, config: RunConfig, queries: list[str]) -> int:
    if not queries or not config.searxng_url:
        return 0
    rows = []
    for query in connector_queries(False, queries, {}):
        try:
            results = searxng_search(config.searxng_url, query, limit=10)
        except Exception as exc:
            append_event(config.run_dir, "connector_error", {"connector": "claim-followup", "query": query, "error": str(exc)})
            continue
        for item in results:
            rows.append(
                {
                    "url": item["url"],
                    "parent_url": None,
                    "discovery_query": query,
                    "source_type": "claim-followup",
                    "depth": 0,
                    "priority_score": score_url(item["url"], config.goal, item.get("title", "")) + 1.0,
                }
            )
    added = db.add_many_frontier(conn, rows)
    if added:
        append_event(config.run_dir, "followup_frontier_seeded", {"discovered": len(rows), "added": added})
    return added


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


def save_raw(run_dir: Path, content_hash: str, body: bytes, content_type: str | None, url: str) -> Path:
    suffix = ".html" if is_text_like(content_type) else suffix_for_document(url, content_type)
    path = run_dir / "raw" / safe_filename(content_hash, suffix)
    if not path.exists():
        path.write_bytes(body)
    return path


def save_markdown(run_dir: Path, content_hash: str, markdown: str) -> Path:
    path = run_dir / "markdown" / safe_filename(content_hash, ".md")
    if not path.exists():
        path.write_text(markdown, encoding="utf-8")
    return path


def append_event(run_dir: Path, kind: str, payload: dict[str, Any]) -> None:
    event = {"created_at": utc_now(), "kind": kind, **payload}
    with (run_dir / "events.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, sort_keys=True) + "\n")


def status(run_dir: Path) -> dict[str, Any]:
    conn = db.connect(run_dir / "research.sqlite")
    try:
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
    finally:
        conn.close()


def generate_report(run_dir: Path, client: LLMClient | None) -> Path:
    conn = db.connect(run_dir / "research.sqlite")
    try:
        run = db.get_run(conn)
        rows = db.hybrid_search_chunk_details(conn, run["goal"], sparse_hash_vector(run["goal"]), semantic_hash_vector(run["goal"]), limit=24)
        chunks = [
            {
                "content": compress_evidence_text(row["content"], max_chars=3500),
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
    finally:
        conn.close()


def retrieve_chunks(run_dir: Path, query: str, *, limit: int = 10) -> list[dict[str, Any]]:
    conn = db.connect(run_dir / "research.sqlite")
    try:
        return db.hybrid_search_chunk_details(conn, query, sparse_hash_vector(query), semantic_hash_vector(query), limit=limit)
    finally:
        conn.close()


def export_bundle(run_dir: Path, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ["research.sqlite", "report.md", "plan.json", "metrics.json", "run_config.json", "events.jsonl"]:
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
        "files": ["research.sqlite", "report.md", "plan.json", "metrics.json", "run_config.json", "events.jsonl", "raw/", "markdown/"],
        "retrieval": "SQLite FTS5 plus local sparse and semantic hash vectors fused with reciprocal rank fusion. Results include retrieval_signals provenance.",
    }
    write_json(out_dir / "manifest.json", manifest)
    write_airgap_readme(out_dir)
    return out_dir


def write_airgap_readme(out_dir: Path) -> None:
    readme = """# deepdig airgap bundle

This bundle contains the report, preserved source markdown, raw source files, and `research.sqlite`.

## Retrieve evidence

From a machine with `deepdig` installed:

```bash
deepdig retrieve --run . --query "implementation detail to investigate" --limit 10
```

The retrieval command uses only local SQLite FTS5 plus local sparse and semantic hash vectors stored in `research.sqlite`.
Results include `retrieval_signals`, which explain whether a chunk matched through BM25, sparse vectors, semantic vectors, or fallback novelty.

## Use with an airgapped coding model

Give the local model:

1. `report.md` as the synthesis.
2. `metrics.json` to understand crawl depth and whether the minimum source target was met.
3. Retrieved chunks from `deepdig retrieve` for task-specific evidence.
4. Relevant files from `markdown/` when the model needs full-source context.

The raw source files are preserved in `raw/` for audit or re-conversion.
"""
    (out_dir / "AIRGAP_USAGE.md").write_text(readme, encoding="utf-8")
