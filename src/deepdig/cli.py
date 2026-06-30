from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .config import list_from_config, load_config, value_from_args_or_config
from .llm import LLMClient, LLMConfig
from .research import RunConfig, create_run_dir, export_bundle, generate_report, retrieve_chunks, resume_run, start_run, status


DEFAULT_LLM_BASE_URLS = ("http://localhost:1234", "http://192.168.1.36:1234")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            return command_run(args)
        if args.command == "resume":
            return command_resume(args)
        if args.command == "status":
            return command_status(args)
        if args.command == "report":
            return command_report(args)
        if args.command == "export":
            return command_export(args)
        if args.command == "retrieve":
            return command_retrieve(args)
        if args.command == "doctor":
            return command_doctor(args)
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    parser.print_help()
    return 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="deepdig", description="Local-first research frontier CLI")
    sub = parser.add_subparsers(dest="command")

    run = sub.add_parser("run", help="Start a new research run")
    run.add_argument("--config", help="JSON config file for reproducible long runs")
    run.add_argument("--goal", required=True)
    run.add_argument("--out")
    run.add_argument("--max-urls", type=int)
    run.add_argument("--min-sources", type=int)
    run.add_argument("--max-depth", type=int)
    run.add_argument("--seed-url", action="append", default=[])
    run.add_argument("--local-document", action="append", default=[])
    run.add_argument("--sitemap-url", action="append", default=[])
    run.add_argument("--searxng-url", default=os.getenv("DEEPDIG_SEARXNG_URL"))
    run.add_argument("--arxiv", action="store_true", help="Seed arXiv from LLM-planned queries")
    run.add_argument("--arxiv-query", action="append", default=[])
    run.add_argument("--arxiv-max-results", type=int)
    run.add_argument("--github", action="store_true", help="Seed GitHub issue search from LLM-planned queries")
    run.add_argument("--github-query", action="append", default=[])
    run.add_argument("--github-max-results", type=int)
    run.add_argument("--openalex", action="store_true", help="Seed OpenAlex works from LLM-planned queries")
    run.add_argument("--openalex-query", action="append", default=[])
    run.add_argument("--openalex-max-results", type=int)
    run.add_argument("--stackexchange", action="store_true", help="Seed Stack Exchange from LLM-planned queries")
    run.add_argument("--stackexchange-query", action="append", default=[])
    run.add_argument("--stackexchange-site", default=None)
    run.add_argument("--stackexchange-max-results", type=int)
    run.add_argument("--mailing-list-query", action="append", default=[])
    run.add_argument("--no-llm-docs", action="store_true", help="Disable /llms.txt and markdown mirror probes")
    run.add_argument("--playwright-fallback", action="store_true", help="Try Playwright rendering for JavaScript-heavy pages")
    run.add_argument("--source-type-limit", action="append", default=[], metavar="TYPE=N", help="Limit fetched sources for a source type")
    run.add_argument("--domain-limit", action="append", default=[], metavar="DOMAIN=N", help="Limit fetched sources from a domain")
    add_llm_args(run)
    run.add_argument("--no-robots", action="store_true")
    run.add_argument("--request-delay", type=float)
    run.add_argument("--no-claims", action="store_true")
    run.add_argument("--claim-score-threshold", type=float)
    run.add_argument("--claim-limit", type=int)
    run.add_argument("--claim-chunk-limit", type=int)
    run.add_argument("--claim-time-budget", type=int, help="Seconds to spend extracting finding cards after crawl")

    resume = sub.add_parser("resume", help="Resume a run")
    resume.add_argument("--run", required=True)
    add_llm_args(resume)

    stat = sub.add_parser("status", help="Show run status")
    stat.add_argument("--run", required=True)

    report = sub.add_parser("report", help="Regenerate report for a run")
    report.add_argument("--run", required=True)
    add_llm_args(report)

    export = sub.add_parser("export", help="Export an airgap bundle")
    export.add_argument("--run", required=True)
    export.add_argument("--out", required=True)

    retrieve = sub.add_parser("retrieve", help="Retrieve chunks from a run or exported bundle")
    retrieve.add_argument("--run", required=True)
    retrieve.add_argument("--query", required=True)
    retrieve.add_argument("--limit", type=int, default=10)

    doctor = sub.add_parser("doctor", help="Check local model endpoint")
    add_llm_args(doctor)

    return parser


def add_llm_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--llm-base-url", default=os.getenv("DEEPDIG_LLM_BASE_URL"))
    parser.add_argument("--llm-model", default=os.getenv("DEEPDIG_LLM_MODEL"))
    parser.add_argument("--disable-llm", action="store_true")


def resolve_llm_base_url(value: str | None) -> str | None:
    if value:
        return value
    return os.getenv("DEEPDIG_LLM_BASE_URL") or DEFAULT_LLM_BASE_URLS[0]


def parse_limit_pairs(values: list[str]) -> dict[str, int]:
    parsed: dict[str, int] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Expected NAME=N, got {value!r}")
        name, raw_count = value.split("=", 1)
        name = name.strip()
        if not name:
            raise ValueError(f"Missing name in limit {value!r}")
        try:
            count = int(raw_count)
        except ValueError as exc:
            raise ValueError(f"Limit count must be an integer in {value!r}") from exc
        if count < 0:
            raise ValueError(f"Limit count must be non-negative in {value!r}")
        parsed[name] = count
    return parsed


def config_limit_map(file_config: dict, key: str) -> dict[str, int]:
    value = file_config.get(key, {})
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be an object of name to integer limits")
    result: dict[str, int] = {}
    for name, count in value.items():
        result[str(name)] = max(0, int(count))
    return result


def command_run(args: argparse.Namespace) -> int:
    file_config = load_config(args.config)
    run_dir = create_run_dir(args.goal, args.out)
    seed_urls = list_from_config(file_config, "seed_urls") + args.seed_url
    local_documents = list_from_config(file_config, "local_documents") + args.local_document
    sitemap_urls = list_from_config(file_config, "sitemap_urls") + args.sitemap_url
    max_urls = int(value_from_args_or_config(args.max_urls, file_config, "max_urls", 1000))
    min_sources = int(value_from_args_or_config(args.min_sources, file_config, "min_sources", 1000))
    source_type_limits = config_limit_map(file_config, "source_type_limits")
    source_type_limits.update(parse_limit_pairs(args.source_type_limit))
    domain_limits = config_limit_map(file_config, "domain_limits")
    domain_limits.update({name.lower(): value for name, value in parse_limit_pairs(args.domain_limit).items()})
    config = RunConfig(
        goal=args.goal,
        run_dir=run_dir,
        max_urls=max_urls,
        min_sources=min_sources,
        max_depth=int(value_from_args_or_config(args.max_depth, file_config, "max_depth", 2)),
        seed_urls=seed_urls,
        local_documents=local_documents,
        sitemap_urls=sitemap_urls,
        searxng_url=value_from_args_or_config(args.searxng_url, file_config, "searxng_url"),
        arxiv_enabled=bool(args.arxiv or file_config.get("arxiv_enabled", False)),
        arxiv_queries=list_from_config(file_config, "arxiv_queries") + args.arxiv_query,
        arxiv_max_results=int(value_from_args_or_config(args.arxiv_max_results, file_config, "arxiv_max_results", 50)),
        github_enabled=bool(args.github or file_config.get("github_enabled", False)),
        github_queries=list_from_config(file_config, "github_queries") + args.github_query,
        github_max_results=int(value_from_args_or_config(args.github_max_results, file_config, "github_max_results", 30)),
        openalex_enabled=bool(args.openalex or file_config.get("openalex_enabled", False)),
        openalex_queries=list_from_config(file_config, "openalex_queries") + args.openalex_query,
        openalex_max_results=int(value_from_args_or_config(args.openalex_max_results, file_config, "openalex_max_results", 25)),
        stackexchange_enabled=bool(args.stackexchange or file_config.get("stackexchange_enabled", False)),
        stackexchange_queries=list_from_config(file_config, "stackexchange_queries") + args.stackexchange_query,
        stackexchange_site=str(value_from_args_or_config(args.stackexchange_site, file_config, "stackexchange_site", "stackoverflow")),
        stackexchange_max_results=int(value_from_args_or_config(args.stackexchange_max_results, file_config, "stackexchange_max_results", 30)),
        mailing_list_queries=list_from_config(file_config, "mailing_list_queries") + args.mailing_list_query,
        discover_llm_docs=bool(file_config.get("discover_llm_docs", True)) and not args.no_llm_docs,
        playwright_fallback=bool(args.playwright_fallback or file_config.get("playwright_fallback", False)),
        source_type_limits=source_type_limits,
        domain_limits=domain_limits,
        llm_base_url=None if args.disable_llm else resolve_llm_base_url(args.llm_base_url),
        llm_model=args.llm_model,
        disable_llm=args.disable_llm,
        check_robots=not args.no_robots,
        request_delay=float(value_from_args_or_config(args.request_delay, file_config, "request_delay", 1.0)),
        extract_claims=not args.no_claims and bool(file_config.get("extract_claims", True)),
        claim_score_threshold=float(value_from_args_or_config(args.claim_score_threshold, file_config, "claim_score_threshold", 8.0)),
        claim_limit=int(value_from_args_or_config(args.claim_limit, file_config, "claim_limit", 24)),
        claim_chunk_limit=int(value_from_args_or_config(args.claim_chunk_limit, file_config, "claim_chunk_limit", 12)),
        claim_time_budget_seconds=int(value_from_args_or_config(args.claim_time_budget, file_config, "claim_time_budget_seconds", 300)),
    )
    result = start_run(config)
    print(json.dumps(result, indent=2))
    return 0


def command_resume(args: argparse.Namespace) -> int:
    result = resume_run(
        Path(args.run),
        llm_base_url=None if args.disable_llm else resolve_llm_base_url(args.llm_base_url),
        llm_model=args.llm_model,
        disable_llm=args.disable_llm,
    )
    print(json.dumps(result, indent=2))
    return 0


def command_status(args: argparse.Namespace) -> int:
    print(json.dumps(status(Path(args.run)), indent=2))
    return 0


def command_report(args: argparse.Namespace) -> int:
    client = None
    if not args.disable_llm:
        client = LLMClient(LLMConfig(base_url=resolve_llm_base_url(args.llm_base_url), model=args.llm_model))
    path = generate_report(Path(args.run), client)
    print(str(path))
    return 0


def command_export(args: argparse.Namespace) -> int:
    path = export_bundle(Path(args.run), Path(args.out))
    print(str(path))
    return 0


def command_retrieve(args: argparse.Namespace) -> int:
    rows = retrieve_chunks(Path(args.run), args.query, limit=args.limit)
    print(json.dumps(rows, indent=2))
    return 0


def command_doctor(args: argparse.Namespace) -> int:
    if args.disable_llm:
        print("LLM disabled")
        return 0
    urls = [args.llm_base_url] if args.llm_base_url else list(DEFAULT_LLM_BASE_URLS)
    for url in urls:
        if not url:
            continue
        try:
            client = LLMClient(LLMConfig(base_url=url, model=args.llm_model))
            model = client.discover_model()
            print(json.dumps({"base_url": url, "ok": True, "model": model}, indent=2))
            return 0
        except Exception as exc:
            print(json.dumps({"base_url": url, "ok": False, "error": str(exc)}, indent=2))
    return 1
