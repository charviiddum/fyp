"""Step 5d: trust-gated resolution — escalate low-trust automatic resolutions, withhold the unconfirmed edit."""
import unittest
from datetime import datetime

from p1_data.loaders.enterprise_rag_bench import parse_questions
from p3_optimization.priority_resolver import PolicyConfig
from serving.bm25 import BM25
from eval.maintenance_eval import run

T = datetime(2026, 1, 1)


class TestTrustGatedResolution(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests.test_erb import DOCS, QROWS
        from eval.erb_setup import build
        cls.s = build(DOCS, parse_questions(QROWS), ingest_time=T)
        cls.idx = BM25({n.artifact_id: n.content for n in cls.s.graph.nodes("CHUNK", retrievable_only=True)})
        kw = dict(at=T, ablation=False, include_v1=False, strategies=("M0", "M6"),
                  trust_resolution_sweep=(0.0, 0.5, 0.9))
        cls.fact = run(cls.s, cls.idx, n_cases=8, mode="FACT_LEVEL", **kw)
        cls.peer = run(cls.s, cls.idx, n_cases=8, mode="ADVERSARIAL", **kw)

    def _by(self, recs):
        return {(r.case_id, r.strategy): r for r in recs}

    def test_threshold_zero_is_m6(self):
        for recs in (self.fact, self.peer):
            by = self._by(recs)
            for c in {r.case_id for r in recs}:
                self.assertEqual(by[c, "M6-tr@0.00"].label, by[c, "M6"].label)
                self.assertEqual(by[c, "M6-tr@0.00"].actions, by[c, "M6"].actions)

    def test_moderate_threshold_defends_peer_attack(self):
        poisoned = lambda strat: sum(r.label == "STALE" for r in self.peer if r.strategy == strat)  # noqa: E731
        self.assertLess(poisoned("M6-tr@0.50"), poisoned("M6"))

    def test_moderate_threshold_keeps_legitimate_updates(self):
        crag = lambda strat: sum(r.crag for r in self.fact if r.strategy == strat)  # noqa: E731
        self.assertEqual(crag("M6-tr@0.50"), crag("M6"))

    def test_too_high_threshold_reproduces_strict_failure(self):
        crag = lambda strat: sum(r.crag for r in self.fact if r.strategy == strat)  # noqa: E731
        self.assertLess(crag("M6-tr@0.90"), crag("M6"))

    def test_withheld_edit_loses_its_forced_retain(self):
        from p1_data.memory import EpisodicLog
        from p1_data.mutation_engine import MutationEngine, make_poison_case
        from p2_estimation.erb_lexicon import erb_extractor
        from p3_optimization.pipeline import MaintenancePipeline
        from eval.maintenance_eval import authoritative_candidates, make_conflict_filter
        s = self.s
        f0 = authoritative_candidates(s, MutationEngine(s.graph, seed=11), "INJECTED", 9)[0]
        g = s.graph.fork()
        eng = MutationEngine(g, seed=1, extractor=erb_extractor(s.whitelist))
        tier = s.registry.source(f0.source_id).authority_tier
        peer = sorted(sid for sid, info in s.registry.sources.items() if info.authority_tier == tier)[0]
        case = make_poison_case(eng, g.get_fact(f0.fact_id), peer, at=T, effective=T)
        pipe = MaintenancePipeline(g, s.registry, extractor=erb_extractor(s.whitelist), log=EpisodicLog(),
                                   policy_cfg=PolicyConfig(trust_gate_resolution=0.99))
        pipe.apply_change(case.event, case.new_content, T, T, subject_hint=f0.subject)
        out = pipe.plan_change(case.event, T, s.exposure_log, typed_only=True, conflict_filter=make_conflict_filter(s),
                               invalidate_superseded=False, conflict_scope="change", fold_quality=True,
                               quality_scope="conflicts")
        # Only edits withheld BY THE TRUST GATE lose protection. (A tied escalation also lists the edit in
        # forbid_retain, but there the forced RETAIN still wins — the documented peer-attack mechanism.)
        self.assertIn(case.artifact_id, pipe.last_withheld)          # theta 0.99: any automatic win is gated
        self.assertNotIn(case.artifact_id, out.optimizer_input.forced)
        act = {p.artifact_id: p.action for p in out.plans}
        self.assertEqual(act.get(case.artifact_id), "INVALIDATE")

if __name__ == "__main__":
    unittest.main()
