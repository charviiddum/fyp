"""Truth discovery, trust, priority, impact, optimiser (P3); executor + pipeline integration."""
import unittest
from datetime import datetime

import numpy as np

from contracts.models import Edge, Fact, Node, ResolutionDirective
from p1_data.executor import Executor, replace_value
from p1_data.graph_store import BiTemporalGraph
from p1_data.memory import EpisodicLog, OscillationGuard, PrecedentStore
from p1_data.source_registry import Registry
from p3_optimization.conflict_graph import (EfficacyObservation, calibrate_efficacy, expected_quality,
                                            split_queries)
from p3_optimization.impact import PPREstimator, TraceEstimator, aggregate, compute_impact_metrics
from p3_optimization.optimizer import (ArtifactInput, ConflictInput, OptimizerInput, greedy_plan, optimize,
                                       threshold_plan)
from p3_optimization.priority_resolver import fit_priority_weights
from p3_optimization.truth_discovery import estimate_reliability
from p3_optimization.trust_scorer import TrustModel, brier, ece, gate_blocks_update
from demo import scenario as S
from p3_optimization.pipeline import MaintenancePipeline

D = datetime
COST = {"UPDATE": 3.0, "RE_EMBED": 0.5, "INVALIDATE": 1.0, "RETAIN": 0.0, "REBUILD": 15.0}
cost = lambda t, k: COST[k]  # noqa: E731


def num_fact(fid, src, art, val, tv):
    return Fact(fid, "item", "limit", f"{val} USD", "NUMERIC", float(val), "USD", src, art, "finance", tv)


def copy_graph():
    g = BiTemporalGraph()
    for a, s in (("m", "master"), ("f", "faq"), ("k", "slack")):
        g.add_node(Node(a, "CHUNK", s, "finance", a))
    g.add_edge(Edge("d1", "f", "m", "DUPLICATES"))
    g.add_edge(Edge("d2", "k", "f", "CITES", 0.8))
    facts = [num_fact("fm", "master", "m", 750, D(2026, 3, 1)),
             num_fact("ff", "faq", "f", 500, D(2024, 6, 1)),
             num_fact("fk", "slack", "k", 500, D(2025, 2, 1))]
    return g, facts


class TestTruthDiscovery(unittest.TestCase):
    PRIOR = {"master": 0.95, "faq": 0.6, "slack": 0.4}

    def test_plain_crh_is_fooled_by_copies(self):
        g, fs = copy_graph()
        r = estimate_reliability(fs, graph=g, prior=self.PRIOR, copy_aware=False)
        self.assertEqual(r.truths[("item", "limit")], "500 USD")
        self.assertLess(r.reliability["master"], r.reliability["faq"])

    def test_copy_aware_crh_recovers_fresh_value(self):
        g, fs = copy_graph()
        r = estimate_reliability(fs, graph=g, prior=self.PRIOR)
        self.assertEqual(r.truths[("item", "limit")], "750 USD")
        self.assertGreater(r.reliability["master"], r.reliability["faq"])
        self.assertTrue(r.converged)

    def test_stale_copy_is_not_rewarded(self):
        """Copy multipliers must affect voting only, not the loss."""
        g, fs = copy_graph()
        r = estimate_reliability(fs, graph=g, prior=self.PRIOR)
        self.assertLess(r.reliability["slack"], 0.5)

    def test_independent_majority_still_wins(self):
        """Without dependence edges, 3 independent agreeing sources beat 1."""
        fs = [num_fact("a", "s1", "a1", 500, D(2024, 1, 1)), num_fact("b", "s2", "a2", 500, D(2024, 1, 1)),
              num_fact("c", "s3", "a3", 500, D(2024, 1, 1)), num_fact("d", "s4", "a4", 900, D(2025, 1, 1))]
        r = estimate_reliability(fs, graph=None)
        self.assertEqual(r.truths[("item", "limit")], "500 USD")

    def test_time_aware_excludes_invalidated(self):
        g, fs = copy_graph()
        fs[1] = Fact(**{**fs[1].__dict__, "t_invalid": D(2026, 3, 1)})
        r = estimate_reliability(fs, graph=g, prior=self.PRIOR)
        self.assertNotIn("ff", r.claim_weights)


class TestTrust(unittest.TestCase):
    def test_centred_range(self):
        tm = TrustModel()
        lo = tm.score("a", reliability=0, agreement=0, history=0, evidence_density=0).value
        mid = tm.score("a", reliability=.5, agreement=.5, history=.5, evidence_density=.5).value
        hi = tm.score("a", reliability=1, agreement=1, history=1, evidence_density=1).value
        self.assertLess(lo, 0.2)
        self.assertAlmostEqual(mid, 0.5, places=6)
        self.assertGreater(hi, 0.8)

    def test_gate(self):
        self.assertTrue(gate_blocks_update(0.3, 0.9, 0.45, 0.5))
        self.assertFalse(gate_blocks_update(0.3, 0.2, 0.45, 0.5))

    def test_calibration_metrics(self):
        self.assertAlmostEqual(brier([1, 0], [1, 0]), 0.0)
        self.assertAlmostEqual(ece([0.9] * 10, [1] * 9 + [0]), 0.0, places=6)

    def test_fit_recovers_signal(self):
        rng = np.random.default_rng(0)
        X = rng.random((400, 4))
        y = (X[:, 0] + 0.2 * rng.standard_normal(400) > 0.5).astype(float)
        tm = TrustModel().fit(X, y)
        self.assertGreater(tm.betas[0], abs(tm.betas[1]) + 1)


class TestPriority(unittest.TestCase):
    def test_ranknet_prefers_informative_feature(self):
        rng = np.random.default_rng(1)
        pairs = []
        for _ in range(300):
            a, b = rng.random(4), rng.random(4)
            pairs.append((a, b) if a[1] > b[1] else (b, a))   # feature 1 (reliability) decides
        w = fit_priority_weights(pairs)
        self.assertEqual(int(np.argmax(w.as_array())), 1)


class TestImpact(unittest.TestCase):
    def setUp(self):
        self.g = S.build_graph()

    def test_trace_typed_edges(self):
        est = {e.artifact_id: e.impact_score for e in TraceEstimator(self.g).estimate("e", "chunk_exp_02")}
        self.assertGreater(est["chunk_faq_17"], est["chunk_exp_01"])     # DUPLICATES >> sibling via PARENT_OF
        self.assertAlmostEqual(est["chunk_faq_17"], 0.7)
        self.assertNotIn("chunk_it_pw_1", est)

    def test_trace_respects_as_of(self):
        self.g.invalidate_edge("e0:DUPLICATES", D(2025, 6, 1))
        est = {e.artifact_id for e in TraceEstimator(self.g).estimate("e", "chunk_exp_02")}
        self.assertNotIn("chunk_faq_17", est)

    def test_ppr_and_aggregate(self):
        ests = TraceEstimator(self.g).estimate("e", "chunk_exp_02") + PPREstimator(self.g).estimate("e", "chunk_exp_02")
        agg = aggregate(ests, ["TRACE", "PPR"])
        self.assertIn("chunk_faq_17", agg)
        self.assertTrue(all(0 <= v.agreement <= 1 for v in agg.values()))

    def test_metrics(self):
        m = compute_impact_metrics({"a": .9, "b": .6, "c": .1}, ["a", "c"], threshold=.5)
        self.assertAlmostEqual(m["precision"], 0.5)
        self.assertAlmostEqual(m["recall"], 0.5)
        self.assertAlmostEqual(m["pr_auc"], (1 + 2 / 3) / 2)


def small_input(**kw):
    arts = [ArtifactInput("c_ok", "CHUNK", "fin", 0.0, 1.0, None),
            ArtifactInput("c_stale", "CHUNK", "fin", 0.9, 1.0, 0.8),
            ArtifactInput("e_stale", "EMBEDDING", "fin", 0.9, 1.0, None)]
    base = dict(artifacts=arts, embeds=[("c_stale", "e_stale")], tau={"fin": 0.9}, gamma={"fin": 0.9}, cost=cost)
    base.update(kw)
    return OptimizerInput(**base)


class TestOptimizer(unittest.TestCase):
    def acts(self, plans):
        return {p.artifact_id: p.action for p in plans}

    def test_quality_fix_unimpacted_retained_for_free(self):
        self.assertEqual(expected_quality("CHUNK", "RETAIN", 0.0), 1.0)
        a = self.acts(optimize(small_input())[0])
        self.assertEqual(a["c_ok"], "RETAIN")

    def test_update_forces_reembed(self):
        a = self.acts(optimize(small_input())[0])
        self.assertEqual(a["c_stale"], "UPDATE")
        self.assertEqual(a["e_stale"], "RE_EMBED")

    def test_trust_gate_removes_update_and_invalidate_closure(self):
        inp = small_input(tau={"fin": 0.7})
        inp.artifacts = [inp.artifacts[0], ArtifactInput("c_stale", "CHUNK", "fin", 0.9, 1.0, 0.2), inp.artifacts[2]]
        a = self.acts(optimize(inp)[0])
        self.assertNotEqual(a["c_stale"], "UPDATE")
        if a["c_stale"] == "INVALIDATE":
            self.assertEqual(a["e_stale"], "INVALIDATE")        # no orphan vector

    def test_forbid_retain_and_conflict(self):
        d = ResolutionDirective("c1", "AUTO_SUPPRESS", "c_ok", "c_stale", forbid_update=("c_stale",),
                                forbid_retain=("c_stale",))
        inp = small_input(directives=[d], tau={"fin": 0.5},
                          conflicts=[ConflictInput("c1", "c_ok", "c_stale", "c_stale", 1.0, "fin")])
        a = self.acts(optimize(inp)[0])
        self.assertEqual(a["c_stale"], "INVALIDATE")

    def _no_update_input(self, tau):
        inp = small_input(tau={"fin": tau})
        inp.artifacts = [inp.artifacts[0], ArtifactInput("c_stale", "CHUNK", "fin", 0.9, 1.0, None), inp.artifacts[2]]
        return inp          # best achievable quality = (1 + 0.1*0 + 0.9*0.6)/2 = 0.77

    def test_relaxation_ladder_reports_binding_family(self):
        plans, rep = optimize(self._no_update_input(0.85))
        self.assertEqual(rep.status, "RELAXED")
        self.assertEqual(rep.relaxations, ("tau-0.05", "tau-0.10"))

    def test_greedy_fallback_when_ladder_exhausted(self):
        plans, rep = optimize(self._no_update_input(0.999))
        self.assertEqual(rep.status, "GREEDY")
        self.assertEqual(len(plans), 3)

    def test_forced_actions(self):
        a = self.acts(optimize(small_input(forced={"e_stale": "RE_EMBED", "c_stale": "RETAIN"}))[0])
        self.assertEqual((a["c_stale"], a["e_stale"]), ("RETAIN", "RE_EMBED"))

    def test_greedy_respects_hard_constraints(self):
        d = ResolutionDirective("c1", "AUTO_SUPPRESS", None, "c_stale", forbid_update=("c_stale",),
                                forbid_retain=("c_stale",))
        a = self.acts(greedy_plan(small_input(directives=[d])))
        self.assertEqual(a["c_stale"], "INVALIDATE")
        self.assertEqual(a["e_stale"], "INVALIDATE")

    def test_deterministic(self):
        r1 = [(p.artifact_id, p.action) for p in optimize(small_input())[0]]
        r2 = [(p.artifact_id, p.action) for p in optimize(small_input())[0]]
        self.assertEqual(r1, r2)

    def test_threshold_baseline_respects_physical_feasibility(self):
        inp = small_input()
        inp.artifacts = [ArtifactInput("c_stale", "CHUNK", "fin", 0.9, 1.0, None)]
        self.assertEqual(threshold_plan(inp)[0].action, "INVALIDATE")


class TestEfficacyAndSplits(unittest.TestCase):
    def test_calibrate(self):
        obs = [EfficacyObservation("CHUNK", "UPDATE", .9, 1.0), EfficacyObservation("CHUNK", "UPDATE", .8, 1.0)]
        t = calibrate_efficacy(obs, n_boot=200)
        self.assertAlmostEqual(t[("CHUNK", "UPDATE")]["eff"], 0.85)
        self.assertLessEqual(t[("CHUNK", "UPDATE")]["lo"], 0.85)

    def test_query_split_disjoint_deterministic(self):
        q = [f"q{i}" for i in range(200)]
        a, b = split_queries(q)
        self.assertFalse(a & b)
        self.assertEqual(split_queries(q), (a, b))


class TestMemory(unittest.TestCase):
    def test_precedent_and_oscillation(self):
        p = PrecedentStore(min_support=2, min_agreement=0.6)
        self.assertIsNone(p.lookup(("s",)))
        p.record(("s",), "AUTO_REWRITE"); p.record(("s",), "AUTO_REWRITE")
        self.assertEqual(p.lookup(("s",)), "AUTO_REWRITE")
        o = OscillationGuard(max_flips=1)
        for v in "abab":
            o.observe(("k", "a"), v)
        self.assertTrue(o.unstable(("k", "a")))


class TestRollbackRegression(unittest.TestCase):
    """Regression for the increment-1 bug: rollback restored text but not facts/vectors,
    and UPDATE dropped the rewritten chunk out of the fact graph."""

    def _run(self):
        from p2_estimation.fact_extractor import FactExtractor
        reg, g, log = Registry.load(), S.build_graph(), EpisodicLog()
        pipe = MaintenancePipeline(g, reg, log=log)
        pipe.extract_all(S.t_valid_map())
        out = pipe.handle_change(S.CHANGE, S.NEW_POLICY_TEXT, S.CHANGE_EFFECTIVE, S.NOW, S.RETRIEVAL_LOG)
        vec_before = g.get_embedding("emb_chunk_faq_17").copy()
        ex = Executor(g, log, extractor=FactExtractor())
        ex.apply(S.CHANGE.event_id, out.plans, S.NOW, out.new_values)
        return pipe, g, ex, vec_before

    def test_update_asserts_new_fact(self):
        _, g, _, _ = self._run()
        vals = {f.value for f in g.facts_for("chunk_faq_17") if f.value_type == "NUMERIC"}
        self.assertEqual(vals, {"750 USD"})

    def test_rollback_restores_facts_vectors_and_conflicts(self):
        pipe, g, ex, vec_before = self._run()
        ex.rollback(S.CHANGE.event_id, S.NOW)
        vals = {f.value for f in g.facts_for("chunk_faq_17") if f.value_type == "NUMERIC"}
        self.assertEqual(vals, {"500 USD"})                       # re-asserted, new record
        np.testing.assert_allclose(g.get_embedding("emb_chunk_faq_17"), vec_before)
        self.assertTrue(g.get_node("chunk_slack_88").retrievable)
        audit = pipe.audit(S.NOW, S.RETRIEVAL_LOG)
        self.assertGreaterEqual(len(audit.conflicts), 3)         # reinstated conflicts are visible again
        # history kept: the original invalidated record still exists
        self.assertTrue(any("~rb" in f.fact_id for f in g.all_facts()))

    def test_rollback_is_idempotent(self):
        _, g, ex, _ = self._run()
        n1 = ex.rollback(S.CHANGE.event_id, S.NOW)
        n2 = ex.rollback(S.CHANGE.event_id, S.NOW)
        self.assertGreater(n1, 0)
        self.assertEqual(n2, 0)


class TestExecutorAndPipeline(unittest.TestCase):
    def test_replace_value(self):
        self.assertEqual(replace_value("over $500.", "500 USD", "750 USD"), "over $750.")
        self.assertEqual(replace_value("costs 1500 USD", "500 USD", "750 USD"), "costs 1500 USD")

    def test_end_to_end(self):
        reg, g, log = Registry.load(), S.build_graph(), EpisodicLog()
        pipe = MaintenancePipeline(g, reg, log=log)
        pipe.extract_all(S.t_valid_map())
        audit0 = pipe.audit(S.T0, S.RETRIEVAL_LOG)
        self.assertEqual(len(audit0.conflicts), 1)               # the pre-existing IT debt
        self.assertGreater(audit0.kii, 0)
        out = pipe.handle_change(S.CHANGE, S.NEW_POLICY_TEXT, S.CHANGE_EFFECTIVE, S.NOW, S.RETRIEVAL_LOG)
        self.assertEqual(out.crh.truths[("expense_line_item", "approval_threshold")], "750 USD")
        acts = {p.artifact_id: p.action for p in out.plans}
        self.assertNotEqual(acts["chunk_slack_88"], "UPDATE")    # immutable + trust gate (N4)
        self.assertEqual(acts["emb_chunk_exp_02"], "RE_EMBED")   # closure for the triggering change
        ex = Executor(g, log)
        ex.apply(S.CHANGE.event_id, out.plans, S.NOW, out.new_values)
        self.assertIn("$750", g.get_node("chunk_faq_17").content)
        self.assertEqual(pipe.audit(S.NOW, S.RETRIEVAL_LOG).kii, 0.0)
        n_before = len(log.records("APPLIED"))
        ex.apply(S.CHANGE.event_id, out.plans, S.NOW, out.new_values)   # idempotent
        self.assertEqual(len(log.records("APPLIED")), n_before)
        ex.rollback(S.CHANGE.event_id, S.NOW)
        self.assertIn("$500", g.get_node("chunk_faq_17").content)


if __name__ == "__main__":
    unittest.main()
