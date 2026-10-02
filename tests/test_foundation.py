"""Contracts, bi-temporal graph (P1), fact extraction and conflict detection (P2)."""
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import numpy as np

from contracts.models import Edge, Fact, ImpactEstimate, MaintenancePlan, Node
from p1_data.graph_store import BiTemporalGraph
from p1_data.source_registry import Registry
from p2_estimation.conflict_detector import (ConflictDetector, MinHashLSH, block, blocking_recall,
                                             calibrate_threshold, intervals_overlap, typed_conflict)
from p2_estimation.fact_extractor import FactExtractor, extract_values

D = datetime


def fact(fid, val, unit="USD", src="s", art=None, tv=None, ti=None, key=("x", "limit"), vt="NUMERIC"):
    return Fact(fid, key[0], key[1], f"{val} {unit}", vt, float(val) if vt == "NUMERIC" else None, unit,
                src, art or f"a_{fid}", "finance", tv, ti)


class TestContracts(unittest.TestCase):
    def test_validation(self):
        with self.assertRaises(ValueError):
            ImpactEstimate("e", "a", "CHUNK", 1.5, 1.0, "T")
        with self.assertRaises(ValueError):
            MaintenancePlan("a", "DELETE", "", 0, 0, 0)
        with self.assertRaises(ValueError):
            Edge("e", "a", "b", "LINKS")

    def test_edge_validity_semantics(self):
        e = Edge("e", "a", "b", "CITES", t_valid=D(2024, 1, 1), t_invalid=D(2025, 1, 1), t_created=D(2024, 1, 1))
        self.assertTrue(e.valid_at(D(2024, 6, 1)))
        self.assertFalse(e.valid_at(D(2025, 6, 1)))
        self.assertFalse(e.valid_at(None))                      # 'now' hides invalidated edges


class TestGraphStore(unittest.TestCase):
    def setUp(self):
        g = BiTemporalGraph()
        for a in ("c1", "c2", "c3"):
            g.add_node(Node(a, "CHUNK", "s", "finance", f"text {a}", t_created=D(2024, 1, 1)))
        g.add_edge(Edge("e1", "c1", "c2", "DUPLICATES", 1.0, t_valid=D(2024, 1, 1), t_created=D(2024, 1, 1)))
        g.add_edge(Edge("e2", "c2", "c3", "CITES", 0.5, t_valid=D(2024, 1, 1), t_created=D(2024, 1, 1)))
        g.add_fact(fact("f1", 500, art="c1", tv=D(2024, 1, 1)))
        g.set_embedding("c1", np.ones(8))
        self.g = g

    def test_typed_neighbors_and_direction(self):
        self.assertEqual([e.edge_id for e in self.g.neighbors("c2", edge_types=["CITES"])], ["e2"])
        self.assertEqual([e.edge_id for e in self.g.neighbors("c2", direction="in")], ["e1"])

    def test_invalidate_never_deletes_and_as_of(self):
        self.g.invalidate_edge("e1", D(2025, 1, 1))
        self.assertEqual(self.g.neighbors("c1"), [])
        self.assertEqual(len(self.g.neighbors("c1", as_of=D(2024, 6, 1))), 1)
        self.assertIn("e1", {e.edge_id for e in self.g.edges(as_of=D(2024, 6, 1))})

    def test_content_history_point_in_time(self):
        self.g.update_node_content("c1", "new text", D(2025, 3, 1))
        self.assertEqual(self.g.snapshot(D(2025, 1, 1)).node("c1").content, "text c1")
        self.assertEqual(self.g.get_node("c1").content, "new text")

    def test_sqlite_roundtrip(self):
        self.g.update_node_content("c1", "v2", D(2025, 3, 1))
        self.g.invalidate_fact("f1", D(2025, 3, 1))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "g.sqlite"
            self.g.save(p)
            h = BiTemporalGraph.load(p)
        self.assertEqual(h.get_node("c1").content, "v2")
        self.assertEqual(h.snapshot(D(2025, 1, 1)).node("c1").content, "text c1")
        self.assertEqual(h.get_fact("f1").t_invalid, D(2025, 3, 1))
        self.assertEqual(len(h.edges()), 2)
        np.testing.assert_allclose(h.get_embedding("c1"), self.g.get_embedding("c1"))

    def test_legacy_adapter(self):
        self.assertEqual(self.g.get_candidates("c2"), ["c1", "c3"])


class TestRegistry(unittest.TestCase):
    def test_stricter_profile(self):
        reg = Registry.load()
        p = reg.profile_for(["finance", "it_howto"])
        self.assertEqual(p.tau, reg.profile("finance").tau)
        self.assertEqual(p.min_trust_to_update, reg.profile("finance").min_trust_to_update)
        self.assertIn("it-helpdesk", p.owner)


class TestExtractor(unittest.TestCase):
    def setUp(self):
        self.x = FactExtractor()

    def test_currency_forms(self):
        vals = extract_values("Limit is $1,250.50, or $2k, or 300 dollars.")
        nums = sorted(v.numeric for v in vals)
        self.assertEqual(nums, [300.0, 1250.5, 2000.0])

    def test_business_days_not_calendar_days(self):
        a = extract_values("within 10 business days")[0]
        b = extract_values("within 10 days")[0]
        self.assertNotEqual(a.unit, b.unit)
        self.assertEqual(extract_values("within 2 weeks")[0].numeric, 14.0)

    def test_typed_fact_with_plural_subject_and_effective_date(self):
        fs = self.x.extract("Expense line items above $750 need approval. Effective 2026-03-01.",
                            artifact_id="c", source_id="s", domain="finance")
        typed = [f for f in fs if f.value_type == "NUMERIC"]
        self.assertEqual(len(typed), 1)
        self.assertEqual(typed[0].key, ("expense_line_item", "approval_threshold"))
        self.assertEqual(typed[0].numeric_value, 750.0)

    def test_effective_date_sets_world_time(self):
        fs = self.x.extract("Effective 2026-03-01, any line item exceeding $750 needs approval.",
                            artifact_id="c", source_id="s", domain="finance")
        f = next(f for f in fs if f.value_type == "NUMERIC")
        self.assertEqual(f.t_valid, D(2026, 3, 1))

    def test_unmatched_becomes_text(self):
        fs = self.x.extract("Restart the laptop after updates.", artifact_id="c", source_id="s", domain="it_howto")
        self.assertEqual(fs[0].value_type, "TEXT")


class TestConflictDetector(unittest.TestCase):
    NOW = D(2026, 3, 2)

    def test_symmetric_tolerance(self):
        a, b = fact("a", 500), fact("b", 750)
        self.assertEqual(typed_conflict(a, b, self.NOW).conflict.score, typed_conflict(b, a, self.NOW).conflict.score)

    def test_overlap_is_conflict_disjoint_is_succession(self):
        old = fact("a", 500, tv=D(2023, 1, 1), ti=D(2026, 3, 1))
        new = fact("b", 750, tv=D(2026, 3, 1))
        v = typed_conflict(old, new, self.NOW)
        self.assertIsNone(v.conflict)
        self.assertEqual((v.supersession.newer_fact, v.supersession.older_fact), ("b", "a"))
        stale_copy = fact("c", 500, tv=D(2024, 6, 1))           # never invalidated -> overlaps
        self.assertIsNotNone(typed_conflict(stale_copy, new, self.NOW).conflict)

    def test_unit_mismatch(self):
        v = typed_conflict(fact("a", 10, unit="days"), fact("b", 10, unit="business_days"), self.NOW)
        self.assertEqual(v.conflict.kind, "UNIT_MISMATCH")

    def test_within_tolerance_no_conflict(self):
        self.assertIsNone(typed_conflict(fact("a", 1000), fact("b", 1005), self.NOW).conflict)

    def test_blocking_and_recall(self):
        fs = [fact("a", 1), fact("b", 2), fact("c", 3, key=("y", "z"))]
        pairs = block(fs)
        self.assertEqual(pairs, {("a", "b")})
        self.assertEqual(blocking_recall(pairs, [("b", "a"), ("a", "c")]), 0.5)

    def test_minhash_finds_near_duplicates(self):
        lsh = MinHashLSH()
        pairs = lsh.candidate_pairs({"x": "the vpn client must be installed before you connect to the network",
                                     "y": "the vpn client must be installed before you connect to the office network",
                                     "z": "annual leave carries over up to five days"})
        self.assertIn(("x", "y"), pairs)
        self.assertNotIn(("x", "z"), pairs)

    def test_threshold_calibration_meets_precision(self):
        data = [(0.9, 1), (0.8, 1), (0.7, 0), (0.6, 1), (0.3, 0), (0.2, 0)]
        t = calibrate_threshold(data, 0.85)
        self.assertEqual(t, 0.8)

    def test_detector_end_to_end(self):
        fs = [fact("a", 500, tv=D(2024, 1, 1)), fact("b", 750, tv=D(2026, 3, 1))]
        cs, sups = ConflictDetector().detect(fs, self.NOW)
        self.assertEqual(len(cs), 1)
        self.assertEqual(cs[0].kind, "NUMERIC_MISMATCH")


if __name__ == "__main__":
    unittest.main()
