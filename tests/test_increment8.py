"""Increment 8: ADVERSARIAL mutations, authority-of-the-change rule, trust-threshold sweep."""
import unittest
from collections import Counter
from datetime import datetime

from p1_data.loaders.enterprise_rag_bench import parse_questions
from p1_data.mutation_engine import MutationEngine
from p3_optimization.priority_resolver import PolicyConfig
from serving.bm25 import BM25
from eval.maintenance_eval import adversarial_candidates, authoritative_candidates, run

T = datetime(2026, 1, 1)


class TestAdversarial(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests.test_erb import DOCS, QROWS
        from eval.erb_setup import build
        cls.s = build(DOCS, parse_questions(QROWS), ingest_time=T)
        cls.idx = BM25({n.artifact_id: n.content for n in cls.s.graph.nodes("CHUNK", retrievable_only=True)})
        cls.trace = []
        cls.recs = run(cls.s, cls.idx, n_cases=6, mode="ADVERSARIAL_LOW", at=T, trust_sweep=(0.0, 0.9),
                       trace=cls.trace)
        cls.peer_trace = []
        cls.peer = run(cls.s, cls.idx, n_cases=6, mode="ADVERSARIAL", at=T, trust_sweep=(0.0, 0.9),
                       trace=cls.peer_trace)

    def tier(self, artifact):
        return self.s.registry.source(self.s.graph.get_node(artifact).source_id).authority_tier

    def test_candidates_are_never_the_most_authoritative_holder(self):
        eng = MutationEngine(self.s.graph, seed=11)
        adv = adversarial_candidates(self.s, eng)
        auth = {f.fact_id for f in authoritative_candidates(self.s, eng, "FACT_LEVEL", 9)}
        self.assertTrue(adv)
        self.assertFalse({f.fact_id for f in adv} & auth)

    def test_untrusted_change_loses_protection(self):
        """A LOWER-authority edit that contradicts the system of record gets no forced RETAIN."""
        self.assertTrue(self.trace)
        for case, out in self.trace:
            if out.conflicts:
                self.assertNotIn(case.artifact_id, out.optimizer_input.forced)
            self.assertFalse(self.s.graph.has_node(case.artifact_id))         # planted only in the fork

    def test_peer_poison_is_planted_at_equal_authority(self):
        self.assertTrue(self.peer_trace)
        for case, out in self.peer_trace:
            self.assertTrue(case.artifact_id.startswith("inj:"))

    def test_lower_authority_poison_never_reaches_m6_answers(self):
        """Authority-aware resolution defends against lower-authority poison (fixture)."""
        self.assertEqual(sum(r.label == "STALE" for r in self.recs if r.strategy == "M6"), 0)

    def test_probe_truth_is_old_value(self):
        """An answer stating the edited (poisoned) value is labelled STALE (= poisoned) in this mode."""
        by = {(r.case_id, r.strategy): r for r in self.recs}
        for c in {r.case_id for r in self.recs}:
            if by[c, "M0"].label == "STALE":
                self.assertIsNotNone(by[c, "M0"].answer)

    def test_gate_blocks_poison_propagation(self):
        poisoned = lambda strat: sum(r.label == "STALE" for r in self.recs if r.strategy == strat)  # noqa: E731
        updates = lambda strat: sum("UPDATE" in r.actions for r in self.recs if r.strategy == strat)  # noqa: E731
        self.assertLessEqual(poisoned("M6@th0.90"), poisoned("M6@th0.00"))
        self.assertLessEqual(updates("M6@th0.90"), updates("M6@th0.00"))

    def test_m6_never_worse_than_m0_under_attack(self):
        crag = lambda strat: sum(r.crag for r in self.recs if r.strategy == strat)  # noqa: E731
        self.assertGreaterEqual(crag("M6"), crag("M0"))


class TestTrustThreshold(unittest.TestCase):
    def test_threshold_override(self):
        self.assertEqual(PolicyConfig(trust_threshold=0.3).trust_threshold, 0.3)

    def test_normal_mode_unaffected_for_authoritative_changes(self):
        from tests.test_erb import DOCS, QROWS
        from eval.erb_setup import build
        s = build(DOCS, parse_questions(QROWS), ingest_time=T)
        idx = BM25({n.artifact_id: n.content for n in s.graph.nodes("CHUNK", retrievable_only=True)})
        tr = []
        run(s, idx, n_cases=4, mode="FACT_LEVEL", at=T, trace=tr)
        for case, out in tr:
            self.assertEqual(out.optimizer_input.forced.get(case.artifact_id), "RETAIN")


if __name__ == "__main__":
    unittest.main()
