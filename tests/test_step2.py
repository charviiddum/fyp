"""Roadmap step 2: M2 periodic batch, M3 append-only (LightRAG-style), baselines B1 (all) and B5 (co-retrieval)."""
import unittest
from datetime import datetime

from contracts.models import Node
from p1_data.graph_store import BiTemporalGraph
from p1_data.loaders.enterprise_rag_bench import parse_questions
from p3_optimization.conflict_graph import RetrievalRecord
from p3_optimization.impact import CoRetrievalEstimator
from serving.bm25 import BM25
from serving.view import EvalView
from eval.maintenance_eval import run

T = datetime(2026, 1, 1)


class TestVirtualDocuments(unittest.TestCase):
    def test_virtual_doc_retrievable_then_reverted(self):
        g = BiTemporalGraph()
        g.add_node(Node("a", "CHUNK", "confluence", "d", "p99 latency target 190 ms"))
        idx = BM25({"a": "p99 latency target 190 ms"})
        v = EvalView(g, idx)
        v.checkpoint()
        v.add_virtual("a@prev", "p99 latency target 250 ms", "confluence")
        hits = {cid: text for cid, text, _ in v.search("p99 latency target", 5)}
        self.assertIn("a@prev", hits)
        self.assertIn("250", hits["a@prev"])
        v.revert()
        self.assertNotIn("a@prev", [c for c, _, _ in v.search("p99 latency target", 5)])
        self.assertNotIn("a@prev", idx)


class TestCoRetrieval(unittest.TestCase):
    def test_counts_co_occurrence_with_the_changed_chunk(self):
        g = BiTemporalGraph()
        for c in ("x", "y", "z"):
            g.add_node(Node(c, "CHUNK", "s", "d", c))
        log = [RetrievalRecord("q1", 1.0, ("x", "y")), RetrievalRecord("q2", 1.0, ("x", "y", "z")),
               RetrievalRecord("q3", 1.0, ("z",))]
        est = {e.artifact_id: e.impact_score for e in CoRetrievalEstimator(log, g).estimate("e", "x")}
        self.assertEqual(est, {"y": 1.0, "z": 0.5})


class TestStrategies(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests.test_erb import DOCS, QROWS
        from eval.erb_setup import build
        cls.s = build(DOCS, parse_questions(QROWS), ingest_time=T)
        idx = BM25({n.artifact_id: n.content for n in cls.s.graph.nodes("CHUNK", retrievable_only=True)})
        cls.recs = run(cls.s, idx, n_cases=6, mode="FACT_LEVEL", at=T, batch_period=24)
        cls.by = {(r.case_id, r.strategy): r for r in cls.recs}
        cls.cases = sorted({r.case_id for r in cls.recs})

    def test_m2_repairs_nothing_and_amortises_cost(self):
        for c in self.cases:
            self.assertEqual(self.by[c, "M2"].label, self.by[c, "M0"].label)
            self.assertAlmostEqual(self.by[c, "M2"].cost, self.by[c, "M1"].cost / 24, places=2)

    def test_m3_never_better_than_m0_and_costs_one_embedding(self):
        """Append-only can only be as good as M0 or worse (the stale version stays indexed). NOTE: on this
        fixture M0 is already stale in every case, so the inequality cannot show harm here; the old version's
        retrievability itself is tested in TestVirtualDocuments. With the top-1 extractive reader M3 ~ M0,
        because the new version usually ties or outranks the old one; harm is expected with readers that see
        both versions (MIXED answers) — e.g. the LLM reader."""
        self.assertLessEqual(sum(self.by[c, "M3"].crag for c in self.cases),
                             sum(self.by[c, "M0"].crag for c in self.cases))
        for c in self.cases:
            self.assertAlmostEqual(self.by[c, "M3"].cost, 0.5)


class TestE1Baselines(unittest.TestCase):
    def test_b1_and_b5_reported(self):
        from tests.test_erb import DOCS, QROWS
        from eval.erb_setup import build, run_e1
        s = build(DOCS, parse_questions(QROWS), ingest_time=T)
        res = run_e1(s, 4, mode="FACT_LEVEL", at=T, effective=T)
        self.assertIn("B1_ALL", res)
        self.assertIn("B5_CORET", res)
        self.assertEqual(res["B1_ALL"]["recall"], 1.0)          # recall ceiling by construction
        self.assertLessEqual(res["B1_ALL"]["precision"], 0.5)


if __name__ == "__main__":
    unittest.main()
