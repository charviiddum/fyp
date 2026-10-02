"""L8 serving + maintenance-evaluation tests (increment 5)."""
import unittest
from datetime import datetime

from contracts.models import Fact, Node
from p1_data.executor import rewrite_by_fact
from p1_data.graph_store import BiTemporalGraph
from p1_data.loaders.enterprise_rag_bench import parse_questions
from p3_optimization.optimizer import (ArtifactInput, ConflictInput, OptimizerInput, optimize,
                                       unresolvable_by_maintenance)
from p3_optimization.truth_discovery import estimate_reliability
from contracts.models import ResolutionDirective
from serving.bm25 import BM25
from serving.dense import DenseIndex, HashEmbedder
from serving.readers import ExtractiveReader
from serving.view import EvalView
from eval.probes import Probe, make_probe, parse_values, score
from p2_estimation.erb_lexicon import erb_extractor

T = datetime(2026, 1, 1)


def fact(fid, art, val, unit="ms", src="s", tv=None, ti=None, key=("svc", "latency_p99")):
    return Fact(fid, key[0], key[1], f"{val} {unit}", "NUMERIC", float(val), unit, src, art, "d", tv, ti)


class TestRewrite(unittest.TestCase):
    def test_unit_preserving_and_missing(self):
        t = "The LB idle timeout is 2s. p99 latency target: 500ms."
        f1 = Fact("f1", "x", "timeout", "2000 ms", "NUMERIC", 2000.0, "ms", span=(t.index("2s"), t.index("2s") + 2))
        self.assertIn("10s", rewrite_by_fact(t, [f1], "2000 ms", "10000 ms"))
        self.assertIsNone(rewrite_by_fact(t, [f1], "999 ms", "1 ms"))


class TestIndexAndView(unittest.TestCase):
    def setUp(self):
        g = BiTemporalGraph()
        for cid, txt, src in (("a", "p99 latency target of 250 ms for svc", "confluence"),
                              ("b", "fyi svc p99 latency target is 250 ms", "slack")):
            g.add_node(Node(cid, "CHUNK", src, "d", txt))
        self.g = g
        self.idx = BM25({n.artifact_id: n.content for n in g.nodes("CHUNK")})

    def test_bm25_incremental(self):
        self.idx.update("a", "annual leave policy")
        self.assertEqual(self.idx.search("p99 latency", 1)[0][0], "b")
        self.idx.remove("b")
        self.assertNotIn("b", self.idx)

    def test_view_separates_content_from_index_and_reverts(self):
        v = EvalView(self.g, self.idx)
        v.checkpoint()
        v.set_content("b", "fyi svc p99 latency target is 190 ms")          # UPDATE without RE_EMBED
        self.assertEqual(v.indexed_text("b"), "fyi svc p99 latency target is 250 ms")
        self.assertIn("190", dict((c, t) for c, t, _ in v.search("latency", 2))["b"])
        v.set_retrievable("a", False)
        self.assertNotIn("a", [c for c, _, _ in v.search("latency", 5)])
        v.revert()
        self.assertEqual(v.content("b"), "fyi svc p99 latency target is 250 ms")
        self.assertIn("a", [c for c, _, _ in v.search("latency", 5)])

    def test_dense_index_hashing(self):
        d = DenseIndex.build({n.artifact_id: n.content for n in self.g.nodes("CHUNK")}, HashEmbedder())
        self.assertEqual(len(d.search("latency target", 2)), 2)
        d.remove("a")
        self.assertEqual([c for c, _ in d.search("latency target", 2)], ["b"])


class TestProbesAndReaders(unittest.TestCase):
    P = Probe("c", "What is the p99 latency target for svc?", "latency_p99", "svc", "190 ms", "250 ms")

    def test_labels(self):
        self.assertEqual(score(self.P, "190 ms"), "CORRECT")
        self.assertEqual(score(self.P, "The target is 250ms."), "STALE")
        self.assertEqual(score(self.P, "Either 190 ms or 250 ms"), "MIXED")
        self.assertEqual(score(self.P, "300 ms"), "WRONG")
        self.assertEqual(score(self.P, None), "REFUSED")
        self.assertEqual(parse_values("0.19 s")[0][:2], (190.0, "ms"))   # unit canonicalised

    def test_extractive_reader_and_authority_filter(self):
        r = ExtractiveReader(lambda: erb_extractor({"svc-a"}))
        hits = [("b", "fyi svc-a p99 latency target is 250 ms", "slack"),
                ("a", "The svc-a p99 latency target is 190 ms.", "confluence")]
        self.assertEqual(r.read(self.P, hits).answer, "250 ms")                           # top rank, naive
        tier = {"slack": 5, "confluence": 1}.get
        self.assertEqual(r.read(self.P, hits, authority=tier).answer, "190 ms")           # M7 filter


class TestIncrement5Fixes(unittest.TestCase):
    def test_superseded_value_signal_beats_unlinked_copies(self):
        """Three UNLINKED copies of the replaced value must not outvote the updated source."""
        facts = [fact("new", "src", 190, src="confluence", tv=T),
                 fact("old", "src", 250, src="confluence", ti=T),
                 fact("c1", "x1", 250, src="slack"), fact("c2", "x2", 250, src="gmail"),
                 fact("c3", "x3", 250, src="slack")]
        prior = {"confluence": 0.9, "slack": 0.45, "gmail": 0.55}
        plain = estimate_reliability(facts, prior=prior)
        aware = estimate_reliability(facts, prior=prior, superseded={("svc", "latency_p99"): {"250 ms": "src"}})
        self.assertEqual(plain.truths[("svc", "latency_p99")], "250 ms")
        self.assertEqual(aware.truths[("svc", "latency_p99")], "190 ms")

    def test_forced_loser_conflict_is_human_review_not_infeasible(self):
        cost = {"UPDATE": 3.0, "RE_EMBED": 0.5, "INVALIDATE": 1.0, "RETAIN": 0.0, "REBUILD": 15.0}
        arts = [ArtifactInput("chg", "CHUNK", "d", 0.0, 1.0, None), ArtifactInput("sor", "CHUNK", "d", 0.2, 1.0, None)]
        d = ResolutionDirective("c1", "AUTO_SUPPRESS", "sor", "chg", forbid_update=("chg",), forbid_retain=("chg",))
        inp = OptimizerInput(artifacts=arts, conflicts=[ConflictInput("c1", "chg", "sor", "chg", 1.0, "d")],
                             directives=[d], tau={"d": 0.5}, gamma={"d": 0.95}, cost=lambda t, k: cost[k],
                             forced={"chg": "RETAIN"})
        plans, rep = optimize(inp)
        self.assertIn(rep.status, ("OPTIMAL", "RELAXED"))
        self.assertEqual(unresolvable_by_maintenance(inp), ["c1"])
        self.assertEqual({p.artifact_id: p.action for p in plans}["chg"], "RETAIN")


class TestMaintenanceHarness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests.test_erb import DOCS, QROWS
        from eval.erb_setup import build
        from eval.maintenance_eval import run
        cls.s = build(DOCS, parse_questions(QROWS), ingest_time=T)
        idx = BM25({n.artifact_id: n.content for n in cls.s.graph.nodes("CHUNK", retrievable_only=True)})
        cls.recs = run(cls.s, idx, n_cases=4, mode="FACT_LEVEL", at=T)

    def test_runs_all_strategies_with_unique_cases(self):
        from eval.maintenance_eval import STRATEGIES
        expected = set(STRATEGIES) | {"M6-v1", "M6-v8", "M6-ng"}
        self.assertEqual({r.strategy for r in self.recs}, expected)
        ids = {r.case_id for r in self.recs}
        self.assertEqual(len(self.recs), len(expected) * len(ids))

    def test_reindex_does_not_repair_content(self):
        by = {(r.case_id, r.strategy): r for r in self.recs}
        for cid in {r.case_id for r in self.recs}:
            self.assertEqual(by[cid, "M0"].label, by[cid, "M1"].label)
            self.assertGreater(by[cid, "M1"].cost, by[cid, "M6"].cost)

    def test_m6_not_worse_than_m0(self):
        m0 = sum(r.crag for r in self.recs if r.strategy == "M0")
        m6 = sum(r.crag for r in self.recs if r.strategy == "M6")
        self.assertGreaterEqual(m6, m0)

    def test_base_graph_untouched(self):
        self.assertFalse(any(n.artifact_id.startswith("inj:") for n in self.s.graph.nodes("CHUNK")))


if __name__ == "__main__":
    unittest.main()
