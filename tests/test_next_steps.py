"""Increment 6: robustness statistics, trust-gate ablation, semantic links, M4, efficacy, tau sweep."""
import unittest
from datetime import datetime

import numpy as np

from contracts.models import Node
from p1_data.graph_store import BiTemporalGraph
from p1_data.loaders.enterprise_rag_bench import parse_questions
from p1_data.source_registry import Registry
from p2_estimation.edge_builder import build_semantic_duplicate_edges
from p3_optimization.conflict_graph import calibrate_efficacy
from serving.bm25 import BM25
from serving.dense import DenseIndex, HashEmbedder, SemanticEstimator
from eval.maintenance_eval import CaseRecord, LSHBuckets, paired_vs, run

T = datetime(2026, 1, 1)


def rec(case, strat, crag, exposed=True):
    return CaseRecord(case, "FACT_LEVEL", strat, "CORRECT" if crag > 0 else "STALE", crag, 0.0, exposed, True, 0)


class TestPairedBootstrap(unittest.TestCase):
    def test_paired_difference(self):
        rs = []
        for i in range(20):
            rs += [rec(f"c{i}", "M6", 1), rec(f"c{i}", "M0", -1 if i % 4 else 1)]
        out = paired_vs(rs, ref="M6")
        self.assertEqual(out["M0"]["n"], 20)
        self.assertAlmostEqual(out["M0"]["mean_diff"], 1.5)          # 15 cases +2, 5 cases 0
        self.assertGreater(out["M0"]["ci95"][0], 0)
        self.assertEqual(out["M0"]["p_ref_not_better"], 0.0)

    def test_unexposed_cases_excluded(self):
        rs = [rec("a", "M6", 1, exposed=False), rec("a", "M0", -1, exposed=False)]
        self.assertEqual(paired_vs(rs, ref="M6", subset="exposed"), {})


class TestSemanticLinksAndM4(unittest.TestCase):
    def setUp(self):
        from eval.erb_setup import CONFIG
        self.reg = Registry.load(CONFIG)
        g = BiTemporalGraph()
        texts = {"d1#c0": ("confluence", "the perf canary service has a p99 latency target of 250 ms per region"),
                 "d2#c0": ("slack", "the perf canary service has a p99 latency target of 250 ms per region today"),
                 "d3#c0": ("gmail", "quarterly billing review with finance and procurement teams")}
        for cid, (src, txt) in texts.items():
            g.add_node(Node(cid, "CHUNK", src, "infra_sre", txt))
        self.g = g
        self.dense = DenseIndex.build({c: t for c, (_, t) in texts.items()}, HashEmbedder())

    def test_semantic_duplicates_link_paraphrase_not_unrelated(self):
        st = build_semantic_duplicate_edges(self.g, self.reg, self.dense.ids, self.dense.M, threshold=0.8, k=2)
        self.assertEqual(st.semantic_duplicates, 1)
        e = self.g.edges("DUPLICATES")[0]
        self.assertEqual((e.src, e.dst), ("d2#c0", "d1#c0"))           # copy (slack) -> original (confluence)

    def test_semantic_estimator(self):
        est = {e.artifact_id: e.impact_score for e in SemanticEstimator(self.dense, self.g).estimate("e", "d1#c0")}
        self.assertEqual(max(est, key=est.get), "d2#c0")

    def test_lsh_buckets_partition(self):
        b = LSHBuckets(self.dense.ids, self.dense.M, n_planes=4)
        self.assertEqual(sum(len(v) for v in b.members.values()), 3)
        self.assertEqual(b.code(self.dense.M[0]), b.bucket[self.dense.ids[0]])


class TestHarnessIncrement6(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests.test_erb import DOCS, QROWS
        from eval.erb_setup import build
        cls.s = build(DOCS, parse_questions(QROWS), ingest_time=T, embedder=HashEmbedder(), semantic_links=True,
                      semantic_threshold=0.8)
        idx = BM25({n.artifact_id: n.content for n in cls.s.graph.nodes("CHUNK", retrievable_only=True)})
        cls.obs = []
        cls.recs = run(cls.s, idx, n_cases=4, mode="FACT_LEVEL", at=T, tau_sweep=(0.5, 0.95), efficacy_obs=cls.obs)

    def test_semantic_links_built(self):
        self.assertGreater(self.s.edge_stats.semantic_duplicates, 0)

    def test_m4_repairs_no_content(self):
        by = {(r.case_id, r.strategy): r for r in self.recs}
        for c in {r.case_id for r in self.recs}:
            self.assertEqual(by[c, "M4"].label, by[c, "M0"].label)
            self.assertIn("RE_EMBED", by[c, "M4"].actions)

    def test_tau_sweep_present_and_cost_monotone(self):
        by = {(r.case_id, r.strategy): r for r in self.recs}
        for c in {r.case_id for r in self.recs}:
            self.assertLessEqual(by[c, "M6@0.50"].cost, by[c, "M6@0.95"].cost + 1e-9)

    def test_action_breakdown_recorded(self):
        self.assertTrue(any(r.actions for r in self.recs if r.strategy == "M6"))

    def test_efficacy_observations_calibrate(self):
        if not self.obs:
            self.skipTest("no exposed stale case in this fixture draw")
        table = calibrate_efficacy(self.obs, n_boot=200)
        for (atype, action), v in table.items():
            self.assertTrue(0.0 <= v["eff"] <= 1.0)


class TestTrustGateAblation(unittest.TestCase):
    def test_ignore_gate_rewrites_instead_of_suppressing(self):
        from p3_optimization.priority_resolver import PolicyConfig
        self.assertTrue(PolicyConfig(ignore_trust_gate=True).ignore_trust_gate)
        from tests.test_erb import DOCS, QROWS
        from eval.erb_setup import build
        s = build(DOCS, parse_questions(QROWS), ingest_time=T)
        idx = BM25({n.artifact_id: n.content for n in s.graph.nodes("CHUNK", retrievable_only=True)})
        recs = run(s, idx, n_cases=4, mode="FACT_LEVEL", at=T)
        gated = sum("UPDATE" in r.actions for r in recs if r.strategy == "M6")
        ungated = sum("UPDATE" in r.actions for r in recs if r.strategy == "M6-ng")
        self.assertGreaterEqual(ungated, gated)


if __name__ == "__main__":
    unittest.main()


class TestGraphFork(unittest.TestCase):
    def test_fork_is_independent(self):
        from contracts.models import Fact
        g = BiTemporalGraph()
        g.add_node(Node("c", "CHUNK", "s", "d", "old"))
        g.add_fact(Fact("f", "x", "y", "1 ms", "NUMERIC", 1.0, "ms", "s", "c", "d"))
        h = g.fork()
        h.update_node_content("c", "new", T)
        h.invalidate_fact("f", T)
        h.add_node(Node("c2", "CHUNK", "s", "d", "x"))
        self.assertEqual(g.get_node("c").content, "old")
        self.assertIsNone(g.get_fact("f").t_invalid)
        self.assertFalse(g.has_node("c2"))
        self.assertEqual(h.get_node("c").content, "new")


class TestRunnerEndToEnd(unittest.TestCase):
    """Runs the real script. Increment-6 shipped a runner whose wiring was broken although every
    unit test passed (a bad edit left `index` undefined) — only executing main() catches that."""

    def test_runner_executes(self):
        import subprocess
        import sys
        import tempfile
        from pathlib import Path
        from p1_data.loaders.enterprise_rag_bench import save_jsonl
        from tests.test_erb import DOCS, QROWS
        root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as d:
            cache, out = Path(d) / "cache", Path(d) / "out"
            save_jsonl(cache / "subset_docs.jsonl", DOCS)
            save_jsonl(cache / "questions.jsonl", parse_questions(QROWS))
            for extra in ([], ["--embed", "hashing", "--semantic-links"]):
                r = subprocess.run([sys.executable, "-m", "scripts.run_maintenance_eval", "--cache-from", str(cache),
                                    "--out", str(out), "--cases", "2", "--seeds", "1", "--tau-sweep", "0.9", *extra],
                                   cwd=root, capture_output=True, text=True, timeout=600)
                self.assertEqual(r.returncode, 0, r.stderr[-2000:])
                self.assertTrue((out / "summary.json").exists())
                self.assertTrue((out / "pareto.csv").exists())
