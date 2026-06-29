# deepdig

`deepdig` is a local-first research frontier CLI. It is designed to crawl a bounded source frontier, preserve evidence in SQLite, and produce an exportable bundle for later use with a local coding model.

Current status: early implementation. The CLI supports seed URL crawling, sitemap discovery, SQLite frontier persistence, FTS5 plus local sparse-vector chunk search, basic novelty scoring, near-duplicate detection, LM Studio planning/report calls, structured finding-card extraction, status inspection, resume, and bundle export.

## Local model

The default model endpoint is LM Studio compatible:

```bash
deepdig doctor --llm-base-url http://localhost:1234
deepdig doctor --llm-base-url http://192.168.1.36:1234
```

If no model name is supplied, `deepdig` tries to discover one from `/v1/models`.

## Basic use

```bash
deepdig run --goal "find obscure implementation strategies for local AI research tools" --seed-url https://example.com --max-urls 1000 --min-sources 1000 --max-depth 2
deepdig status --run runs/<run-dir>
deepdig report --run runs/<run-dir>
deepdig export --run runs/<run-dir> --out exports/<bundle-name>
```

For SearXNG seed discovery:

```bash
deepdig run --goal "..." --searxng-url http://localhost:8080 --max-urls 100
```

For sitemap discovery:

```bash
deepdig run --goal "..." --sitemap-url https://example.com --max-urls 1000 --min-sources 1000
```

The default run target is intentionally deep: `--max-urls 1000` and `--min-sources 1000`. If `--min-sources` is greater than `--max-urls`, the effective target becomes the minimum. If the frontier is exhausted before the minimum is met, the run status becomes `frontier_exhausted_before_min_sources`.

For reproducible runs, use a JSON config:

```json
{
  "max_urls": 5000,
  "min_sources": 3000,
  "max_depth": 3,
  "seed_urls": ["https://example.com"],
  "sitemap_urls": ["https://example.com"],
  "searxng_url": "http://localhost:8080",
  "request_delay": 1.0,
  "claim_score_threshold": 8.0,
  "claim_limit": 50
}
```

```bash
deepdig run --goal "..." --config research.json
```

## Design

The crawler writes every durable state transition to `research.sqlite`, so interrupted runs can be resumed. Crawling is intentionally polite by default: robots.txt is checked for HTTP(S), requests are rate-limited per host, and retries use backoff.

Each run also writes:

- `run_config.json`: effective config after CLI and file config are merged
- `metrics.json`: source minimum progress, useful chunk rates, frontier counts, and claim counts
- `report.md`: final synthesis from hybrid retrieval
- `raw/` and `markdown/`: preserved source evidence
