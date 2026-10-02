"""Roadmap step 4: native benchmark QA scoring, collateral-damage experiment, contradiction-in-top-k."""
import unittest
from datetime import datetime

from p1_data.loaders.enterprise_rag_bench import ErbQuestion, parse_questions
from serving.bm25 import BM25
from eval.native_qa import (collateral, exact_match, expects_refusal, fact_covered, score_questions,
                            summarise_qa, token_f1)

T = datetime(2026, 1, 1)


class TestScoring(unittest.TestCase):
    def test_squad_normalisation(self):
        self.assertEqual(exact_match("The 250 ms.", "250 ms"), 1.0)
        self.assertAlmostEqual(token_f1("p99 latency is 250 ms", "250 ms"), 2 * (2 / 5) * 1 / ((2 / 5) + 1))
        self.assertEqual(token_f1("", "x"), 0.0)

    def test_fact_coverage(self):
        self.assertTrue(fact_covered("perf-canary p99 latency target 250 ms",
                                     "The perf-canary service has a p99 latency target of 250 ms."))
        self.assertFalse(fact_covered("enterprise rate limit 500 rps", "billing review with finance"))

    def test_refusal_types_matched_by_meaning(self):
        for t in ("info_not_found", "Info Not Found", "unanswerable", "no-answer"):
            self.assertTrue(expects_refusal(t), t)
        for t in ("basic", "Conflicting Info", "multi_hop"):
            self.assertFalse(expects_refusal(t), t)


class _FakeReader:
    """Stand-in for OllamaReader: answers with the first hit, or refuses when told to."""
    max_chars = 900

    def __init__(self, refuse=False):
        self.refuse = refuse

    def _generate(self, prompt):
        return "I don't know." if self.refuse else prompt.split("[1] ")[1].split("\n")[0]


class TestQuestionScoring(unittest.TestCase):
    def setUp(self):
        self.hits = [("dsid_conf01#c0", "The perf-canary p99 latency target is 250 ms.", "confluence")]
        self.search = lambda q, k: self.hits
        self.q = ErbQuestion("q1", "basic", ("confluence",), "What is the p99 target?", ("dsid_conf01", "dsid_x"),
                             "The p99 latency target is 250 ms.", ("perf-canary p99 latency target 250 ms",))

    def test_retrieval_and_context_metrics_without_llm(self):
        (r,) = score_questions([self.q], self.search)
        self.assertEqual((r.doc_hit, r.doc_recall, r.ctx_fact_recall), (1.0, 0.5, 1.0))
        self.assertIsNone(r.em)

    def test_generative_reader_and_refusal_semantics(self):
        (r,) = score_questions([self.q], self.search, reader=_FakeReader())
        self.assertGreater(r.f1, 0.5)
        self.assertFalse(r.refused)
        nf = ErbQuestion("q2", "info_not_found", (), "What is the moon budget?", (), "Not in the corpus.", ())
        (r2,) = score_questions([nf], self.search, reader=_FakeReader(refuse=True))
        self.assertEqual((r2.em, r2.refused), (1.0, True))           # refusing is correct here
        self.assertIsNone(r2.doc_hit)                                # no expected docs: not applicable
        self.assertIsNone(r2.ctx_fact_recall)
        s = summarise_qa([r2] + score_questions([self.q], self.search))
        self.assertEqual(s["all"]["doc_hit"], 1.0)                   # the N/A question is not averaged in
        self.assertEqual(s["all"]["doc_hit_n"], 1)

    def test_summary_by_type(self):
        recs = score_questions([self.q], self.search)
        s = summarise_qa(recs)
        self.assertEqual(s["all"]["n"], 1)
        self.assertIn("basic", s)


class TestCollateral(unittest.TestCase):
    def test_before_after_on_same_question_subset(self):
        from tests.test_erb import DOCS, QROWS
        from eval.erb_setup import build
        s = build(DOCS, parse_questions(QROWS), ingest_time=T)
        s.eval_question_ids = {q.question_id for q in s.questions}      # fixture split leaves none for eval
        idx = BM25({n.artifact_id: n.content for n in s.graph.nodes("CHUNK", retrievable_only=True)})
        r = collateral(s, idx, n_changes=3, mode="FACT_LEVEL", at=T)
        for st in ("M0", "M6"):
            self.assertEqual(r[st]["untouched_before"]["all"]["n"], r[st]["untouched_after"]["all"]["n"])
            self.assertEqual(r[st]["touched_before"]["all"]["n"], r[st]["touched_after"]["all"]["n"])
        self.assertEqual(r["totals"]["M0"]["actions"], {})
        self.assertGreater(r["before"]["all"]["n"], 0)


if __name__ == "__main__":
    unittest.main()


class TestContextContradiction(unittest.TestCase):
    def test_mixed_context_detected(self):
        from eval.probes import Probe, context_values
        p = Probe("c", "q", "latency_p99", "perf-canary", gold="190 ms", stale="250 ms")
        both = context_values(p, ["190 ms", "250 ms"])
        self.assertTrue(both["mixed"])
        self.assertEqual(both["distinct_values"], 2)
        only_new = context_values(p, ["190 ms", "0.19 s"])          # same value, different unit
        self.assertFalse(only_new["mixed"])
        self.assertEqual(only_new["distinct_values"], 1)
        self.assertFalse(context_values(p, [])["has_gold"])

    def test_store_maintenance_removes_context_contradictions(self):
        from tests.test_erb import DOCS, QROWS
        from eval.erb_setup import build
        from eval.maintenance_eval import run, summarise
        s = build(DOCS, parse_questions(QROWS), ingest_time=T)
        idx = BM25({n.artifact_id: n.content for n in s.graph.nodes("CHUNK", retrievable_only=True)})
        summ = summarise(run(s, idx, n_cases=6, mode="FACT_LEVEL", at=T, ablation=False))["all"]
        self.assertLessEqual(summ["M6"]["ctx_mixed_rate"], summ["M0"]["ctx_mixed_rate"])
        self.assertEqual(summ["M7"]["ctx_mixed_rate"], summ["M0"]["ctx_mixed_rate"])   # M7 never changes the store
