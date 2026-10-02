"""Roadmap step 5: labelled decisions, priority/trust fitting, calibration metrics, procedural store, loop."""
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from p1_data.loaders.enterprise_rag_bench import parse_questions
from p1_data.procedural import ProceduralStore
from p3_optimization import calibration as cal
from p3_optimization.priority_resolver import PriorityWeights
from p3_optimization.trust_scorer import TrustModel
from serving.bm25 import BM25
from eval.maintenance_eval import run, same_value

T = datetime(2026, 1, 1)


def dec(key, a_val, b_val, a_feat, b_feat, winner="a", comps=(0.8, 0.9, 0.5, 0.67)):
    return {"conflict_id": "c", "key": list(key),
            "a": {"artifact": "a", "value": a_val, "features": list(a_feat)},
            "b": {"artifact": "b", "value": b_val, "features": list(b_feat)},
            "winner": winner, "margin": 0.2, "trust": 0.7, "trust_components": list(comps)}


class TestLabelling(unittest.TestCase):
    def test_only_the_mutated_key_with_one_true_side(self):
        K = ("svc", "latency_p99")
        ds = [dec(K, "190 ms", "250 ms", (1, .5, 1, 0), (1, .5, .5, 0)),
              dec(K, "0.19 s", "250 ms", (1, .5, 1, 0), (1, .5, .5, 0), winner="b"),   # unit-equal truth, wrong winner
              dec(K, "300 ms", "250 ms", (1, .5, 1, 0), (1, .5, .5, 0)),               # neither side true
              dec(("other", "x"), "190 ms", "250 ms", (1, .5, 1, 0), (1, .5, .5, 0))]  # other key
        lab = cal.label_decisions(ds, key=K, truth="190 ms", same=same_value, meta={"mode": "FACT_LEVEL"})
        self.assertEqual(len(lab), 2)
        self.assertEqual([d["winner_correct"] for d in lab], [True, False])
        self.assertEqual(lab[0]["mode"], "FACT_LEVEL")


class TestFitting(unittest.TestCase):
    def _data(self):
        """FACT_LEVEL: truth newer, authority equal (recency decides). LOW attacks: truth more authoritative but
        older. One rule satisfies both iff authority weight > recency weight; attacks are a 5% minority."""
        K = ("s", "a")
        rows = []
        for i in range(190):
            rows.append({**dec(K, "new", "old", (0.8, .5, 1.0, 0), (0.8, .5, 0.5, 0)), "a_true": True,
                         "b_true": False, "winner_correct": True, "mode": "FACT_LEVEL"})
        for i in range(10):
            rows.append({**dec(K, "truth", "poison", (1.0, .5, 0.5, 0), (0.8, .5, 1.0, 0), winner="b"),
                         "a_true": True, "b_true": False, "winner_correct": False, "mode": "ADVERSARIAL_LOW"})
        return rows

    def test_mode_balancing_recovers_the_minority_regime(self):
        rows = self._data()
        unb = cal.fit(rows, balance_modes=False)
        bal = cal.fit(rows, balance_modes=True)
        lo = [d for d in rows if d["mode"] == "ADVERSARIAL_LOW"]
        fl = [d for d in rows if d["mode"] == "FACT_LEVEL"]
        self.assertGreater(cal.resolution_accuracy(lo, bal["priority_weights"]),
                           cal.resolution_accuracy(lo, unb["priority_weights"]))
        self.assertEqual(cal.resolution_accuracy(fl, bal["priority_weights"]), 1.0)

    def test_trust_fit_improves_calibration(self):
        rows = []
        for i in range(200):
            good = i % 4 != 0
            comps = (0.9 if good else 0.3, 0.9, 0.5, 0.67 if good else 0.33)
            rows.append({**dec(("s", "a"), "x", "y", (1, .5, 1, 0), (1, .5, .5, 0), comps=comps), "a_true": True,
                         "b_true": False, "winner_correct": good, "mode": "FACT_LEVEL"})
        fitted = cal.fit(rows)
        before = cal.evaluate(rows, weights=PriorityWeights(), trust=TrustModel())
        after = cal.evaluate(rows, weights=fitted["priority_weights"], trust=fitted["trust"])
        self.assertLess(after["trust_ece"], before["trust_ece"])
        self.assertLessEqual(after["trust_brier"], before["trust_brier"])

    def test_too_few_decisions_rejected(self):
        with self.assertRaises(ValueError):
            cal.fit(self._data()[:5])


class TestProceduralStore(unittest.TestCase):
    def test_versions_append_and_apply(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "proc.json"
            st = ProceduralStore(path)
            st.add(priority_weights={"authority": 0.6, "reliability": 0.3, "recency": 0.1, "criticality": 0.0},
                   trust={"betas": [0.1, 0.7, 0.0, 0.2], "beta0": 0.5}, provenance={"calibration_seeds": [11]})
            st.add(priority_weights={"authority": 0.5, "reliability": 0.5, "recency": 0.0, "criticality": 0.0},
                   trust={"betas": [1, 1, 1, 0.5], "beta0": None})
            st2 = ProceduralStore(path)                      # reload from disk
            self.assertEqual([v["version"] for v in st2.versions], [1, 2])

            class P:                                          # minimal pipeline stand-in
                weights = tm = efficacy = None
            p = P()
            st2.apply(p, version=1)
            self.assertAlmostEqual(p.weights.alpha, 0.6)
            self.assertAlmostEqual(p.tm.beta0, 0.5)
            st2.apply(p)                                      # latest
            self.assertAlmostEqual(p.weights.alpha, 0.5)
            self.assertIsNone(p.tm.beta0)


class TestHarnessLoop(unittest.TestCase):
    def test_decisions_collected_and_store_applied(self):
        from tests.test_erb import DOCS, QROWS
        from eval.erb_setup import build
        s = build(DOCS, parse_questions(QROWS), ingest_time=T)
        idx = BM25({n.artifact_id: n.content for n in s.graph.nodes("CHUNK", retrievable_only=True)})
        log = []
        run(s, idx, n_cases=6, mode="ADVERSARIAL_LOW", at=T, strategies=("M0", "M6"), ablation=False,
            include_v1=False, decision_log=log)
        self.assertTrue(log)
        self.assertTrue(all(d["mode"] == "ADVERSARIAL_LOW" for d in log))
        self.assertTrue(all(isinstance(d["winner_correct"], bool) for d in log))
        with tempfile.TemporaryDirectory() as d:
            st = ProceduralStore(Path(d) / "p.json")
            st.add(priority_weights={"authority": 0.7, "reliability": 0.3, "recency": 0.0, "criticality": 0.0},
                   trust={"betas": [1, 1, 1, 0.5], "beta0": None})
            recs = run(s, idx, n_cases=3, mode="FACT_LEVEL", at=T, strategies=("M0", "M6"), ablation=False,
                       include_v1=False, procedural=st)
            self.assertTrue(recs)


if __name__ == "__main__":
    unittest.main()


class TestDiscrimination(unittest.TestCase):
    def test_auc(self):
        self.assertEqual(cal.auc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]), 1.0)
        self.assertEqual(cal.auc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]), 0.0)
        self.assertEqual(cal.auc([0.5, 0.5, 0.5, 0.5], [1, 0, 1, 0]), 0.5)      # constant trust: no information
        self.assertNotEqual(cal.auc([0.3, 0.4], [1, 1]), cal.auc([0.3, 0.4], [1, 1]))  # undefined -> nan


class TestTrustByMode(unittest.TestCase):
    def test_per_mode_trust_breakdown(self):
        rows = [{**dec(("s", "a"), "x", "y", (1, .5, 1, 0), (1, .5, .5, 0), comps=c), "a_true": True,
                 "b_true": False, "winner_correct": ok, "mode": m}
                for m, c, ok in [("FACT_LEVEL", (0.9, 0.9, 0.5, 0.67), True)] * 5
                + [("ADVERSARIAL", (0.2, 0.1, 0.5, 0.33), False)] * 5]
        out = cal.evaluate(rows, weights=PriorityWeights(), trust=TrustModel())
        self.assertGreater(out["by_mode"]["FACT_LEVEL"]["trust_mean"], out["by_mode"]["ADVERSARIAL"]["trust_mean"])
        self.assertEqual(out["by_mode"]["ADVERSARIAL"]["winner_correct_rate"], 0.0)
        self.assertIn("share_below_0.4", out["by_mode"]["FACT_LEVEL"])
