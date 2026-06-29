from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .config import list_from_config, load_config, value_from_args_or_config
from .llm import LLMClient, LLMConfig
from .research import RunConfig, create_run_dir, export_bundle, generate_report, resume_run, start_run, status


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
    run.add_argument("--sitemap-url", action="append", default=[])
    run.add_argument("--searxng-url", default=os.getenv("DEEPDIG_SEARXNG_URL"))
    add_llm_args(run)
    run.add_argument("--no-robots", action="store_true")
    run.add_argument("--request-delay", type=float)
    run.add_argument("--no-claims", action="store_true")
    run.add_argument("--claim-score-threshold", type=float)
    run.add_argument("--claim-limit", type=int)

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


def command_run(args: argparse.Namespace) -> int:
    file_config = load_config(args.config)
    run_dir = create_run_dir(args.goal, args.out)
    seed_urls = list_from_config(file_config, "seed_urls") + args.seed_url
    sitemap_urls = list_from_config(file_config, "sitemap_urls") + args.sitemap_url
    max_urls = int(value_from_args_or_config(args.max_urls, file_config, "max_urls", 1000))
    min_sources = int(value_from_args_or_config(args.min_sources, file_config, "min_sources", 1000))
    config = RunConfig(
        goal=args.goal,
        run_dir=run_dir,
        max_urls=max_urls,
        min_sources=min_sources,
        max_depth=int(value_from_args_or_config(args.max_depth, file_config, "max_depth", 2)),
        seed_urls=seed_urls,
        sitemap_urls=sitemap_urls,
        searxng_url=value_from_args_or_config(args.searxng_url, file_config, "searxng_url"),
        llm_base_url=None if args.disable_llm else resolve_llm_base_url(args.llm_base_url),
        llm_model=args.llm_model,
        disable_llm=args.disable_llm,
        check_robots=not args.no_robots,
        request_delay=float(value_from_args_or_config(args.request_delay, file_config, "request_delay", 1.0)),
        extract_claims=not args.no_claims and bool(file_config.get("extract_claims", True)),
        claim_score_threshold=float(value_from_args_or_config(args.claim_score_threshold, file_config, "claim_score_threshold", 8.0)),
        claim_limit=int(value_from_args_or_config(args.claim_limit, file_config, "claim_limit", 24)),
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
