"""Intra-document edit propagation: a partial edit inside one document is propagated, not escalated/suppressed."""
import unittest
from datetime import datetime

from contracts.models import ChangeEvent, Edge, Node
from p1_data.graph_store import BiTemporalGraph, content_hash
from p1_data.memory import EpisodicLog
from p1_data.source_registry import Registry
from p2_estimation.erb_lexicon import erb_extractor
from p3_optimization.pipeline import MaintenancePipeline
from p3_optimization.priority_resolver import PolicyConfig

T0, AT = datetime(2026, 1, 1), datetime(2026, 3, 1)
TEXTS = ["Overview of the audit API. The audit bundle API keeps a short retention policy (default 90 days) for compliance.",
         "Storage design notes. Retention default 90 days; configurable per-tenant up to 365 days.",
         "Approval gates. Retention default 90 days; configurable per-tenant up to 365 days. Two modes are supported."]


def plan(cfg):
    from eval.erb_setup import CONFIG
    g = BiTemporalGraph()
    g.add_node(Node("dsid_prd", "DOCUMENT", "google_drive", "general", "Access pledge PRD", t_created=T0))
    for i, t in enumerate(TEXTS):
        cid = f"dsid_prd#c{i}"
        g.add_node(Node(cid, "CHUNK", "google_drive", "general", t, content_hash(t), t_created=T0))
        g.add_edge(Edge(f"po{i}", "dsid_prd", cid, "PARENT_OF", 1.0, t_created=T0))
        g.add_node(Node(f"emb:{cid}", "EMBEDDING", "google_drive", "general", "", t_created=T0))
        g.add_edge(Edge(f"em{i}", cid, f"emb:{cid}", "EMBEDS", 1.0, t_created=T0))
    ex = erb_extractor()
    for n in g.nodes("CHUNK"):
        for f in ex.extract(n.content, artifact_id=n.artifact_id, source_id=n.source_id, domain=n.domain,
                            t_created=T0, subject_hint="access_pledge_prd"):
            g.add_fact(f)
    pipe = MaintenancePipeline(g, Registry.load(CONFIG), extractor=ex, log=EpisodicLog(), policy_cfg=cfg)
    new = TEXTS[2].replace("90 days", "68 days")
    ev = ChangeEvent("e1", "dsid_prd#c2", "UPDATE", content_hash(new), AT)
    pipe.apply_change(ev, new, AT, AT, subject_hint="access_pledge_prd")
    return pipe.plan_change(ev, AT, [], typed_only=True, conflict_scope="change", fold_quality=True,
                            quality_scope="conflicts")


class TestIntraDocument(unittest.TestCase):
    def test_calibrated_gate_lets_the_edit_propagate_where_the_update_gate_blocks(self):
        """trust_threshold=0.99 simulates the real case: the update gate blocks the rewrite (-> suppression).
        With intra-document propagation the calibrated resolution gate (0.345) decides, and the edit propagates."""
        blocked = plan(PolicyConfig(trust_threshold=0.99, trust_gate_resolution=0.345))
        self.assertTrue(all(d.policy != "AUTO_REWRITE" for d in blocked.directives))
        prop = plan(PolicyConfig(trust_threshold=0.99, trust_gate_resolution=0.345, intra_document_propagation=True))
        self.assertTrue(prop.directives)
        self.assertTrue(all(d.policy == "AUTO_REWRITE" and d.winner_artifact == "dsid_prd#c2" for d in prop.directives))
        self.assertTrue(all(d.winning_value == "68 days" for d in prop.directives))
        # The optimiser must not VETO an approved intra-document rewrite with its own (uncalibrated) gate: UPDATE stays
        # allowed (upper bound 1) for both mentions. Whether it then rewrites or suppresses each one is its cost-quality
        # choice, not a gate decision.
        from p3_optimization.optimizer import build_model
        m, x, _ = build_model(prop.optimizer_input)
        for cid in ("dsid_prd#c0", "dsid_prd#c1"):
            self.assertEqual(m.ub[x[cid, "UPDATE"]], 1.0, cid)
        self.assertIn("UPDATE", {p.action for p in prop.plans})
        # without the override the same rewrites would be vetoed (theta_low = 0.99 here)
        no_override = prop.optimizer_input
        no_override.gate_overrides = {}
        m2, x2, _ = build_model(no_override)
        self.assertEqual(m2.ub[x2["dsid_prd#c0", "UPDATE"]], 0.0)

    def test_off_by_default(self):
        self.assertFalse(PolicyConfig().intra_document_propagation)


if __name__ == "__main__":
    unittest.main()
