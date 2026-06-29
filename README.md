# deepdig

`deepdig` is a local-first research frontier CLI. It is designed to crawl a bounded source frontier, preserve evidence in SQLite, and produce an exportable bundle for later use with a local coding model.

Current status: early implementation. The CLI supports seed URL crawling, SQLite frontier persistence, FTS5 chunk search, basic novelty scoring, LM Studio planning/report calls, status inspection, resume, and bundle export.

## Local model

The default model endpoint is LM Studio compatible:

```bash
deepdig doctor --llm-base-url http://localhost:1234
deepdig doctor --llm-base-url http://192.168.1.36:1234
```

If no model name is supplied, `deepdig` tries to discover one from `/v1/models`.

## Basic use

```bash
deepdig run --goal "find obscure implementation strategies for local AI research tools" --seed-url https://example.com --max-urls 25 --max-depth 1
deepdig status --run runs/<run-dir>
deepdig report --run runs/<run-dir>
deepdig export --run runs/<run-dir> --out exports/<bundle-name>
```

For SearXNG seed discovery:

```bash
deepdig run --goal "..." --searxng-url http://localhost:8080 --max-urls 100
```

## Design

The crawler writes every durable state transition to `research.sqlite`, so interrupted runs can be resumed. Crawling is intentionally polite by default: robots.txt is checked for HTTP(S), requests are rate-limited per host, and retries use backoff.
