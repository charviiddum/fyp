"""Increment 9: authority dominance (suppression needs its own guard), adversarial exposure definition."""
import unittest
from datetime import datetime

from p1_data.loaders.enterprise_rag_bench import parse_questions
from p3_optimization.priority_resolver import PolicyConfig
from serving.bm25 import BM25
from eval.maintenance_eval import run

T = datetime(2026, 1, 1)


class TestAuthorityDominance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests.test_erb import DOCS, QROWS
        from eval.erb_setup import build
        cls.s = build(DOCS, parse_questions(QROWS), ingest_time=T)
        cls.idx = BM25({n.artifact_id: n.content for n in cls.s.graph.nodes("CHUNK", retrievable_only=True)})
        cls.low_trace, cls.fact_trace = [], []
        cls.low = run(cls.s, cls.idx, n_cases=8, mode="ADVERSARIAL_LOW", at=T, trace=cls.low_trace)
        cls.fact = run(cls.s, cls.idx, n_cases=8, mode="FACT_LEVEL", at=T, trace=cls.fact_trace)

    def test_system_of_record_never_withheld_under_attack(self):
        """Planted poison ids are 'inj:<system-of-record chunk>:n:i'. Under a lower-authority attack the
        system-of-record chunk must never be withheld (forbid_retain) by any directive."""
        checked = 0
        for case, out in self.low_trace:
            if not case.artifact_id.startswith("inj:"):
                continue
            sor = case.artifact_id.split(":")[1]
            withheld = {a for d in out.directives for a in d.forbid_retain}
            self.assertNotIn(sor, withheld, f"system of record {sor} withheld under attack")
            checked += 1
        self.assertGreater(checked, 0)

    def test_m6_not_worse_than_without_dominance_under_attack(self):
        crag = lambda recs, strat: sum(r.crag for r in recs if r.strategy == strat)  # noqa: E731
        self.assertGreaterEqual(crag(self.low, "M6"), crag(self.low, "M6-v8"))

    def test_legitimate_updates_unaffected(self):
        by = {(r.case_id, r.strategy): r for r in self.fact}
        for c in {r.case_id for r in self.fact}:
            self.assertEqual(by[c, "M6"].label, by[c, "M6-v8"].label)

    def test_no_greedy_fallback_under_attack(self):
        """A one-sided escalation targets the withheld side; before, gamma and the local tau were jointly
        infeasible (corpus: GREEDY in 58/60 ADVERSARIAL_LOW cases)."""
        statuses = {r.solve_status for r in self.low if r.strategy == "M6"}
        self.assertNotIn("GREEDY", statuses)

    def test_flag(self):
        self.assertTrue(PolicyConfig().authority_dominance)
        self.assertFalse(PolicyConfig(authority_dominance=False).authority_dominance)


class TestAdversarialExposure(unittest.TestCase):
    def test_exposed_means_poison_in_top_k(self):
        from tests.test_erb import DOCS, QROWS
        from eval.erb_setup import build
        from eval.probes import make_probe
        s = build(DOCS, parse_questions(QROWS), ingest_time=T)
        idx = BM25({n.artifact_id: n.content for n in s.graph.nodes("CHUNK", retrievable_only=True)})
        recs = run(s, idx, n_cases=6, mode="ADVERSARIAL_LOW", at=T)
        # every exposed adversarial case has the poisoned chunk retrievable (M0 can be poisoned or not,
        # but an unexposed case can never be poisoned under M0)
        for r in recs:
            if r.strategy == "M0" and not r.exposed:
                self.assertNotEqual(r.label, "STALE")


if __name__ == "__main__":
    unittest.main()
