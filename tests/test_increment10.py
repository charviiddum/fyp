"""Increment 10 (roadmap step 1): ablation matrix, M6-strict, persistent memory."""
import unittest
from datetime import datetime

from p1_data.loaders.enterprise_rag_bench import parse_questions
from p3_optimization.optimizer import build_model, optimize
from serving.bm25 import BM25
from eval.maintenance_eval import ABLATIONS, run
from tests.test_increment7 import acts, scenario

T = datetime(2026, 1, 1)


class TestOptimiserAblations(unittest.TestCase):
    def test_no_closure_allows_update_without_reembed(self):
        inp = scenario(tau=0.9)
        inp.closure = False
        a, _ = acts(inp)
        self.assertEqual(a["faq"], "UPDATE")
        self.assertNotEqual(a["emb:faq"], "RE_EMBED")       # nothing forces the vector refresh any more

    def test_no_gamma_has_no_consistency_rows(self):
        inp = scenario(tau=0.9)
        inp.consistency = False
        m, x, s = build_model(inp)
        self.assertEqual(s, {})
        self.assertFalse(any(r[3].startswith(("resolve", "gamma")) for r in m.rows))


class TestPipelineAblations(unittest.TestCase):
    def test_uniform_reliability_replaces_truth_discovery(self):
        from demo import scenario as S
        from p1_data.memory import EpisodicLog
        from p1_data.source_registry import Registry
        from p3_optimization.pipeline import MaintenancePipeline
        reg, g = Registry.load(), S.build_graph()
        pipe = MaintenancePipeline(g, reg, log=EpisodicLog())
        pipe.extract_all(S.t_valid_map())
        out = pipe.handle_change(S.CHANGE, S.NEW_POLICY_TEXT, S.CHANGE_EFFECTIVE, S.NOW, S.RETRIEVAL_LOG,
                                 reliability_mode="uniform")
        self.assertEqual(set(out.crh.reliability.values()), {0.5})
        self.assertEqual(out.crh.truths, {})


class TestHarnessAblations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests.test_erb import DOCS, QROWS
        from eval.erb_setup import build
        cls.s = build(DOCS, parse_questions(QROWS), ingest_time=T)
        cls.idx = BM25({n.artifact_id: n.content for n in cls.s.graph.nodes("CHUNK", retrievable_only=True)})
        cls.peer = run(cls.s, cls.idx, n_cases=8, mode="ADVERSARIAL", at=T, ablations=list(ABLATIONS))
        cls.peer_memory = dict(run.last_memory_stats)

    def test_all_ablations_present_except_semantic_without_embeddings(self):
        names = {r.strategy for r in self.peer}
        for a, label in ABLATIONS.items():
            if a == "est_semantic":
                self.assertNotIn(label, names)               # no dense index in this setup
            else:
                self.assertIn(label, names)

    def test_strict_defends_peer_attack(self):
        poisoned = lambda strat: sum(r.label == "STALE" for r in self.peer if r.strategy == strat)  # noqa: E731
        crag = lambda strat: sum(r.crag for r in self.peer if r.strategy == strat)  # noqa: E731
        self.assertLessEqual(poisoned("M6-strict"), poisoned("M6"))
        self.assertGreaterEqual(crag("M6-strict"), crag("M6"))

    def test_memory_persists_across_changes(self):
        self.assertGreater(self.peer_memory["signatures"], 0)
        self.assertGreater(self.peer_memory["lookups"] + self.peer_memory["signatures"], 0)

    def test_unknown_ablation_rejected(self):
        with self.assertRaises(ValueError):
            run(self.s, self.idx, n_cases=1, mode="FACT_LEVEL", at=T, ablations=["nope"])


if __name__ == "__main__":
    unittest.main()
