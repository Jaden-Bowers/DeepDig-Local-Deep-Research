from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from deepdig import db
from deepdig.frontier import frontier_decision
from deepdig.llm_docs import llm_doc_candidates
from deepdig.research import RunConfig, create_run_dir, export_bundle, resume_run, retrieve_chunks, start_run, status
from deepdig.scoring import semantic_hash_vector, simhash, sparse_hash_vector
from deepdig.util import canonicalize_url


class FakeLLM:
    def discover_model(self) -> str:
        return "fake-local-model"

    def chat(self, messages, *, max_tokens=None, temperature=None) -> str:
        content = messages[-1]["content"]
        if "Generate a practical research frontier plan" in content:
            return json.dumps({"perspectives": ["implementation"], "queries": ["frontier table issue workaround"]})
        if "Extract up to 3 finding cards" in content:
            return json.dumps(
                {
                    "findings": [
                        {
                            "claim": "Duplicate canonical URLs must update last_seen without resetting retry_count.",
                            "why_it_matters": "It prevents a pending frontier loop.",
                            "applicability": "SQLite-backed frontier crawlers.",
                            "evidence_span": "update last_seen on duplicate discovery",
                            "risk": "Can hide a real retry bug if over-applied.",
                            "related_symbols": ["frontier_urls", "retry_count"],
                            "followup_queries": ["frontier_urls retry_count duplicate canonical URL"],
                        }
                    ]
                }
            )
        return "# Report\n\nA cited report."


class DeepdigCoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="deepdig-test-"))
        self.site = self.tmp / "site"
        self.site.mkdir()
        (self.site / "index.html").write_text(
            """
            <!doctype html>
            <html><head><title>Index</title></head><body>
            <p>This old forum post describes an obscure workaround for a local research crawler.</p>
            <p>The workaround is to keep a persistent frontier_urls table, store content hashes,
            avoid sending every chunk to the model, and raise novelty_score for stack traces.</p>
            <a href="second.html">Issue comment</a>
            </body></html>
            """,
            encoding="utf-8",
        )
        (self.site / "second.html").write_text(
            """
            <!doctype html>
            <html><head><title>Issue</title></head><body>
            <p>A forum user reported a regression where duplicate canonical URLs stayed pending forever.</p>
            <pre>RuntimeError: frontier_urls status stuck at pending</pre>
            <p>The patch was to update last_seen on duplicate discovery and preserve retry_count separately.</p>
            </body></html>
            """,
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def file_url(self, path: Path) -> str:
        return "file:///" + str(path.resolve()).replace("\\", "/")

    def test_canonicalize_removes_tracking(self) -> None:
        url = canonicalize_url("HTTPS://Example.COM/path?utm_source=x&a=1&fbclid=y#frag")
        self.assertEqual(url, "https://example.com/path?a=1")

    def test_sparse_vector_and_simhash_are_stable(self) -> None:
        text = "frontier_urls retry_count duplicate canonical URL workaround"
        self.assertEqual(simhash(text), simhash(text))
        vector = sparse_hash_vector(text)
        self.assertTrue(vector)
        self.assertAlmostEqual(sum(value * value for value in vector.values()), 1.0, places=4)
        semantic = semantic_hash_vector(text)
        self.assertTrue(semantic)
        self.assertAlmostEqual(sum(value * value for value in semantic.values()), 1.0, places=4)

    def test_frontier_filters_low_value_github_urls(self) -> None:
        self.assertFalse(frontier_decision("https://github.com/login", source_type="page-link").allowed)
        self.assertFalse(frontier_decision("https://github.com/org/repo/issues?q=is%3Aopen", source_type="page-link").allowed)
        self.assertFalse(frontier_decision("https://example.com/signup", source_type="page-link", anchor_text="Sign up").allowed)
        allowed = frontier_decision("https://example.com/llms.txt", source_type="searxng")
        self.assertTrue(allowed.allowed)
        self.assertGreater(allowed.priority_delta, 0)

    def test_llm_doc_candidates_probe_roots_and_markdown_mirror(self) -> None:
        candidates = llm_doc_candidates("https://example.com/docs/intro")
        self.assertIn("https://example.com/llms.txt", candidates)
        self.assertIn("https://example.com/llms-full.txt", candidates)
        self.assertIn("https://example.com/docs/intro.md", candidates)
        self.assertEqual(llm_doc_candidates("file:///tmp/notes.md"), [])

    def test_next_pending_respects_source_type_limits(self) -> None:
        conn = db.connect(self.tmp / "quota.sqlite")
        db.initialize(conn, "quota", {})
        db.add_frontier_url(conn, "https://example.com/a", parent_url=None, discovery_query=None, source_type="page-link", depth=0, priority_score=10)
        db.add_frontier_url(conn, "https://example.com/b", parent_url=None, discovery_query=None, source_type="page-link", depth=0, priority_score=9)
        first = db.next_pending(conn)
        self.assertIsNotNone(first)
        db.set_frontier_status(conn, int(first["id"]), "fetched")
        self.assertIsNone(db.next_pending(conn, source_type_limits={"page-link": 1}))

    def test_run_status_resume_export(self) -> None:
        run_dir = create_run_dir("find niche crawler facts", str(self.tmp / "run"))
        config = RunConfig(
            goal="find niche crawler facts",
            run_dir=run_dir,
            max_urls=2,
            min_sources=0,
            max_depth=1,
            seed_urls=[self.file_url(self.site / "index.html")],
            sitemap_urls=[],
            searxng_url=None,
            llm_base_url=None,
            llm_model=None,
            disable_llm=True,
            check_robots=False,
            request_delay=0,
            extract_claims=False,
            claim_score_threshold=1.0,
            claim_limit=4,
        )
        result = start_run(config)
        self.assertEqual(result["counts"]["documents"], 2)
        current = status(run_dir)
        self.assertTrue(current["metrics"]["minimum_met"])

        resumed = resume_run(run_dir, llm_base_url=None, llm_model=None, disable_llm=True)
        self.assertEqual(resumed["counts"]["documents"], 2)

        out_dir = self.tmp / "bundle"
        export_bundle(run_dir, out_dir)
        self.assertTrue((out_dir / "research.sqlite").exists())
        self.assertTrue((out_dir / "manifest.json").exists())

    def test_claim_extraction_with_fake_client(self) -> None:
        run_dir = create_run_dir("find niche crawler facts", str(self.tmp / "claims-run"))
        config = RunConfig(
            goal="find niche crawler facts",
            run_dir=run_dir,
            max_urls=2,
            min_sources=0,
            max_depth=1,
            seed_urls=[self.file_url(self.site / "index.html")],
            sitemap_urls=[],
            searxng_url=None,
            llm_base_url=None,
            llm_model=None,
            disable_llm=True,
            check_robots=False,
            request_delay=0,
            extract_claims=False,
            claim_score_threshold=1.0,
            claim_limit=4,
        )
        start_run(config)
        conn = db.connect(run_dir / "research.sqlite")
        from deepdig.research import extract_claims_for_run

        claim_config = RunConfig(**{**config.__dict__, "extract_claims": True})
        inserted = extract_claims_for_run(conn, claim_config, FakeLLM())
        self.assertGreaterEqual(inserted, 1)
        self.assertGreaterEqual(db.counts(conn)["claims"], 1)

    def test_local_document_and_retrieve(self) -> None:
        doc = self.tmp / "notes.md"
        doc.write_text(
            """
            # Local evidence

            A niche mailing list archive described a source frontier strategy where claim follow-up
            queries are re-added as high priority crawl seeds for long local research jobs.
            The same note explains that local-only systems should keep the raw evidence, markdown
            conversion, retrieval vectors, and frontier metadata together so an airgapped coding
            model can inspect the exact source material instead of relying on a short synthesis.
            """,
            encoding="utf-8",
        )
        run_dir = create_run_dir("find follow-up frontier facts", str(self.tmp / "doc-run"))
        config = RunConfig(
            goal="find follow-up frontier facts",
            run_dir=run_dir,
            max_urls=1,
            min_sources=0,
            max_depth=0,
            seed_urls=[],
            sitemap_urls=[],
            searxng_url=None,
            llm_base_url=None,
            llm_model=None,
            disable_llm=True,
            check_robots=False,
            request_delay=0,
            extract_claims=False,
            claim_score_threshold=1.0,
            claim_limit=4,
            local_documents=[str(doc)],
        )
        start_run(config)
        results = retrieve_chunks(run_dir, "claim follow-up high priority crawl seeds", limit=3)
        self.assertTrue(results)
        self.assertIn("retrieval_signals", results[0])
        self.assertTrue(results[0]["retrieval_signals"])
        self.assertIn("follow-up", results[0]["content"])


if __name__ == "__main__":
    unittest.main()
