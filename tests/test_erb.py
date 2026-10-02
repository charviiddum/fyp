"""EnterpriseRAG-Bench integration tests on a schema-identical fixture (no network needed)."""
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from contracts.models import Edge, Fact, Node
from p1_data.graph_store import BiTemporalGraph
from p1_data.loaders.enterprise_rag_bench import (ErbDocument, load_documents_jsonl, load_questions_jsonl,
                                                  parse_questions, save_jsonl, select_subset, world_time_proxy)
from p1_data.mutation_engine import MutationEngine
from p2_estimation.chunker import chunk_text
from p2_estimation.erb_lexicon import codename_resolver, erb_extractor, normalise_title
from p3_optimization.truth_discovery import copy_multipliers
from serving.bm25 import BM25
from eval.erb_setup import (build, conflict_question_recall, export_adjudication, run_e1, summarise,
                            typed_only_audit)

T = datetime(2026, 1, 1)
FILLER = ("The team reviewed the onboarding checklist and agreed on owners for each step. "
          "Customer Success will coordinate with SRE on the cutover plan. ") * 3

DOCS = [
    ErbDocument("dsid_conf01", "confluence", "Runbook: perf-canary Deploy and Rollback",
                "## Purpose\\nThis runbook covers perf-canary. The perf-canary service has a p99 latency target of "
                "250 ms. The rate limit is 500 rps for the enterprise tier. " + FILLER),
    ErbDocument("dsid_drive01", "google_drive", "Runbook: perf-canary Deploy and Rollback (v2)",
                "This runbook covers perf-canary. The perf-canary service has a p99 latency target of 200 ms. "
                "The rate limit is 500 rps for the enterprise tier. " + FILLER),
    ErbDocument("dsid_slack01", "slack", "#sre-oncall thread",
                "heads up: perf-canary has a p99 latency target of 250 ms, see Runbook: perf-canary Deploy and "
                "Rollback for details."),
    ErbDocument("dsid_jira01", "jira", "SUP-812 Dedicated tenant RTO question",
                "Customer asked about recovery. For dedicated tenants the RTO is 60 minutes. " + FILLER),
    ErbDocument("dsid_conf02", "confluence", "Dedicated Tenant DR Policy",
                "Last updated: 2026-02-10. Disaster recovery for dedicated tenants: the RTO is 30 minutes and the "
                "RPO is 5 minutes. " + FILLER),
] + [ErbDocument(f"dsid_fill{i:02d}", src, f"Weekly notes {i}", FILLER + f" Item {i}.")
     for i, src in enumerate(["slack", "gmail", "linear", "github", "hubspot", "fireflies"] * 3)]

QROWS = [
    {"question_id": "qst_0001", "question_type": "Conflicting Info", "source_types": ["confluence", "google_drive"],
     "question": "What is the p99 latency target for perf-canary?",
     "expected_doc_ids": ["dsid_conf01", "dsid_drive01"], "gold_answer": "250 ms vs 200 ms", "answer_facts": ["x"]},
    {"question_id": "qst_0002", "question_type": "Basic", "source_types": ["jira"],
     "question": "What RTO applies to dedicated tenants?", "expected_doc_ids": ["dsid_jira01"],
     "gold_answer": "60 minutes", "answer_facts": []},
    {"question_id": "qst_0003", "question_type": "Basic", "source_types": ["confluence"],
     "question": "rate limit enterprise tier perf-canary", "expected_doc_ids": ["dsid_conf01"],
     "gold_answer": "500 rps", "answer_facts": []},
]


class TestLoader(unittest.TestCase):
    def test_parse_questions_handles_json_strings(self):
        q = parse_questions([{**QROWS[0], "expected_doc_ids": '["dsid_a", "dsid_b"]'}])[0]
        self.assertEqual(q.expected_doc_ids, ("dsid_a", "dsid_b"))

    def test_subset_keeps_gold_and_title_siblings(self):
        qs = parse_questions(QROWS[1:2])          # only the jira question is gold
        docs = DOCS + [ErbDocument("dsid_jira02", "jira", "SUP-812 Dedicated tenant RTO question (updated)", "x")]
        plan = select_subset([(d.doc_id, d.source_type, d.title) for d in docs], qs, n_docs=8, seed=1)
        self.assertEqual(plan.reasons["dsid_jira01"], "gold")
        self.assertEqual(plan.reasons["dsid_jira02"], "title_sibling")
        self.assertLessEqual(len(plan.doc_ids), 8)
        plan2 = select_subset([(d.doc_id, d.source_type, d.title) for d in docs], qs, n_docs=8, seed=1)
        self.assertEqual(plan.doc_ids, plan2.doc_ids)

    def test_jsonl_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            save_jsonl(Path(d) / "d.jsonl", DOCS[:2])
            save_jsonl(Path(d) / "q.jsonl", parse_questions(QROWS))
            self.assertEqual(load_documents_jsonl(Path(d) / "d.jsonl"), DOCS[:2])
            self.assertEqual(load_questions_jsonl(Path(d) / "q.jsonl")[0].expected_doc_ids, ("dsid_conf01", "dsid_drive01"))

    def test_world_time_proxy(self):
        self.assertEqual(world_time_proxy("Last updated: 2026-02-10. x"), datetime(2026, 2, 10))
        self.assertEqual(world_time_proxy("Effective March 3, 2026 the"), datetime(2026, 3, 3))
        self.assertIsNone(world_time_proxy("no date here"))


class TestChunkerAndLexicon(unittest.TestCase):
    def test_chunker_limits_and_overlap(self):
        text = " ".join(f"Sentence number {i} has five words." for i in range(200))
        chunks = chunk_text(text, 50, 10)
        self.assertTrue(all(c.n_tokens <= 50 for c in chunks))
        self.assertGreater(len(chunks), 10)
        last_of_first = chunks[0].text.split("\n")[-1]
        self.assertTrue(chunks[1].text.startswith(last_of_first))    # sentence-aligned overlap

    def test_literal_newlines_normalised(self):
        self.assertTrue(chunk_text("Purpose\\nThis is it.")[0].text.startswith("Purpose"))

    def test_codenames_and_titles(self):
        self.assertEqual(codename_resolver("The perf-canary service has"), "perf-canary")
        self.assertIsNone(codename_resolver("the go-live and on-call rota"))
        self.assertEqual(normalise_title("Runbook: X Deploy (v2)"), normalise_title("Runbook: X Deploy"))

    def test_qualified_attribute(self):
        fs = erb_extractor({"perf-canary"}).extract("The perf-canary service has a p99 latency target of 250 ms.",
                                     artifact_id="c", source_id="confluence", domain="infra_sre")
        f = next(f for f in fs if f.value_type == "NUMERIC")
        self.assertEqual((f.subject, f.attribute, f.value), ("perf-canary", "latency_p99", "250 ms"))


class TestAtemporalCopyDiscount(unittest.TestCase):
    def test_no_member_declared_stale_without_time(self):
        g = BiTemporalGraph()
        for a in ("a", "b", "c"):
            g.add_node(Node(a, "CHUNK", "s", "d", a))
        g.add_edge(Edge("e1", "b", "a", "DUPLICATES"))
        g.add_edge(Edge("e2", "c", "a", "DUPLICATES"))
        mk = lambda i, art, v: Fact(i, "x", "y", f"{v} ms", "NUMERIC", float(v), "ms", "s", art, "d")  # noqa: E731
        m = copy_multipliers([mk("fa", "a", 250), mk("fb", "b", 250), mk("fc", "c", 200)], g, None)
        self.assertAlmostEqual(m["fa"] + m["fb"] + m["fc"], 1.0)      # group casts one vote in total
        self.assertAlmostEqual(m["fc"], 0.5)                           # split across 2 distinct values
        self.assertAlmostEqual(m["fa"], 0.25)


class TestBM25(unittest.TestCase):
    def test_ranking(self):
        idx = BM25({"a": "rate limit is 500 rps", "b": "annual leave policy", "c": "rate of pay"})
        self.assertEqual(idx.search("rate limit rps", 2)[0][0], "a")


class TestErbEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qs = parse_questions(QROWS)
        cls.s = build(DOCS, cls.qs, ingest_time=T)
        cls.audit = typed_only_audit(cls.s, T)

    def test_ingest_and_edges(self):
        st = self.s.ingest_stats
        self.assertEqual(st.documents, len(DOCS))
        self.assertEqual(st.dated_documents, 1)
        self.assertGreater(self.s.edge_stats.duplicates, 0)             # conf01 <-> drive01 near-duplicate
        self.assertGreater(self.s.edge_stats.cites, 0)                  # slack mentions the runbook title
        self.assertEqual(st.by_domain.get("infra_sre", 0) >= 1, True)

    def test_audit_finds_planted_conflicts(self):
        kinds = {(self.s.graph.get_fact(c.fact_a).attribute) for c in self.audit.conflicts}
        self.assertIn("latency_p99", kinds)                              # sibling runbooks: kept
        # KNOWN RECALL COST of the same-object rule (VALIDITY_REVIEW §H): the Jira ticket (RTO 60 min)
        # vs DR policy (RTO 30 min) pair is a real conflict, but the titles are not siblings and
        # 'dedicated tenants' is not a marked entity, so it is dropped and counted.
        self.assertNotIn("rto", kinds)
        self.assertGreaterEqual(self.s.dropped_not_same_object, 1)
        rl = [c for c in self.audit.conflicts if self.s.graph.get_fact(c.fact_a).attribute.startswith("rate_limit")]
        self.assertEqual(rl, [])                                          # agreeing values -> no conflict

    def test_conflict_question_recall(self):
        r = conflict_question_recall(self.audit.conflicts, self.qs)
        self.assertEqual((r["hit"], r["n_conflicting_questions"]), (1, 1))

    def test_summary_and_adjudication(self):
        sm = summarise(self.s, self.audit)
        self.assertGreaterEqual(sm["conflicts"], 1)
        self.assertGreaterEqual(sm["cross_doc_dropped_not_same_object"], 1)
        with tempfile.TemporaryDirectory() as d:
            n = export_adjudication(self.s, self.audit, Path(d) / "a.csv")
            from eval.erb_setup import conflict_clusters
            self.assertEqual(n, len(conflict_clusters(self.audit.conflicts)))
            self.assertLessEqual(sm["conflict_clusters"], sm["conflicts"])
            self.assertIn("LABEL_is_conflict", (Path(d) / "a.csv").read_text().splitlines()[0])


class TestMutationEngine(unittest.TestCase):
    def setUp(self):
        self.s = build(DOCS, parse_questions(QROWS), ingest_time=T)

    def test_fact_level_case(self):
        eng = MutationEngine(self.s.graph, seed=3, extractor=self.s.pipeline.extractor)
        cases = eng.generate(5, mode="FACT_LEVEL", at=T, effective=T)
        self.assertTrue(cases)
        for c in cases:
            self.assertTrue(c.gold_impacted)
            self.assertNotEqual(c.new_content, self.s.graph.get_node(c.artifact_id).content)
            self.assertNotIn(c.artifact_id, c.gold_impacted)

    def test_injected_case_gold_is_exact(self):
        eng = MutationEngine(self.s.graph, seed=3, extractor=self.s.pipeline.extractor)
        f = next(f for f in eng.candidates() if f.attribute == "latency_p99")
        c = eng.make_case(f, mode="INJECTED", at=T, effective=T, k_inject=2)
        self.assertEqual(len(c.injected), 2)
        self.assertTrue(set(c.injected) <= c.gold_impacted)
        self.assertTrue(all(self.s.graph.get_node(i).source_id in ("slack", "gmail") for i in c.injected))
        self.assertTrue(all(self.s.graph.neighbors(i, edge_types=["DUPLICATES"]) == [] for i in c.injected))

    def test_deterministic(self):
        a = MutationEngine(build(DOCS, parse_questions(QROWS), ingest_time=T).graph, seed=9).generate(
            3, mode="FACT_LEVEL", at=T, effective=T)
        b = MutationEngine(build(DOCS, parse_questions(QROWS), ingest_time=T).graph, seed=9).generate(
            3, mode="FACT_LEVEL", at=T, effective=T)
        self.assertEqual([(c.fact_id, c.new_value) for c in a], [(c.fact_id, c.new_value) for c in b])

    def test_e1_smoke(self):
        res = run_e1(self.s, 5, mode="FACT_LEVEL", at=T, effective=T)
        self.assertIn("B7_TRACE", res)
        self.assertGreater(res["B7_TRACE"]["n_cases"], 0)
        self.assertEqual(res["B0_NONE"]["recall"], 0.0)


if __name__ == "__main__":
    unittest.main()
