"""Roadmap step 7: NLI scorer, ContraDoc calibration, free-text NLI audit."""
import unittest
from datetime import datetime
from pathlib import Path

import numpy as np

from p1_data.loaders.enterprise_rag_bench import parse_questions
from p2_estimation.nli import CrossEncoderNLI, LexicalNLI
from eval.contradoc import build_pairs, calibrate, evaluate, load_contradoc, run_contradoc, split_by_document
from eval.nli_audit import run_nli_audit, sibling_doc_pairs

FIX = Path(__file__).parent / "fixtures" / "contradoc_mini.json"
T = datetime(2026, 1, 1)


class FakeCrossEncoder:
    """Logits (contradiction, entailment, neutral): contradiction only when the FIRST sentence has 'never'."""
    calls = 0

    def predict(self, pairs, **kw):
        FakeCrossEncoder.calls += len(pairs)
        return np.array([[4.0, 0.0, 0.0] if "never" in a else [0.0, 0.0, 4.0] for a, b in pairs])


class TestCrossEncoderNLI(unittest.TestCase):
    def test_softmax_label_order_symmetric_and_cache(self):
        FakeCrossEncoder.calls = 0
        nli = CrossEncoderNLI(model=FakeCrossEncoder())
        p = nli.score_pairs([("It carried trains.", "It was never opened.")])[0]
        expected = np.exp(4) / (np.exp(4) + 2)
        self.assertAlmostEqual(p, expected, places=6)              # max over both orders found the 'never' side
        self.assertEqual(FakeCrossEncoder.calls, 2)
        nli.score_pairs([("It carried trains.", "It was never opened.")])
        self.assertEqual(FakeCrossEncoder.calls, 2)                # cached
        one_way = CrossEncoderNLI(model=FakeCrossEncoder(), symmetric=False)
        self.assertLess(one_way("It carried trains.", "It was never opened."), 0.1)

    def test_shape_check(self):
        class Bad:
            def predict(self, pairs, **kw):
                return np.zeros((len(pairs), 2))
        with self.assertRaises(ValueError):
            CrossEncoderNLI(model=Bad()).score_pairs([("a", "b")])


class TestContraDoc(unittest.TestCase):
    def test_pairs_from_documented_format(self):
        pairs, stats = build_pairs(load_contradoc(FIX), neg_per_doc=2)
        pos = [p for p in pairs if p.label == 1]
        self.assertEqual(len(pos), 3)                               # p1, p2, p4 (p3 has no ref sentences)
        self.assertEqual(stats["pos_docs_without_refs"], 1)
        self.assertEqual(stats["neg_docs_too_short"], 1)
        self.assertTrue(all(p.doc_id.startswith("neg:") for p in pairs if p.label == 0))
        self.assertIn(("Negation", "Factual"), {p.contra_type for p in pos})

    def test_list_valued_fields_as_in_the_released_file(self):
        """Regression: the released ContraDoc.json stores `scope` as a LIST (the README says string)."""
        data = {"pos": {"x": {"text": "A. B.", "evidence": "The tower is 300 m tall.", "contra_type": "Numeric",
                              "scope": ["global", "local"], "ref sentences": "The tower is 120 m tall."}},
                "neg": {}}
        pairs, _ = build_pairs(data)
        self.assertEqual(pairs[0].scope, ("global", "local"))
        self.assertEqual(pairs[0].contra_type, ("Numeric",))
        ev = evaluate(pairs, np.array([0.9]), 0.5)                   # must not crash on list-valued scope
        self.assertEqual(set(ev["recall_by_scope"]), {"global", "local"})

    def test_split_is_by_document(self):
        pairs, _ = build_pairs(load_contradoc(FIX), neg_per_doc=3)
        a, b = split_by_document(pairs)
        self.assertFalse({p.doc_id for p in a} & {p.doc_id for p in b})
        self.assertEqual(len(a) + len(b), len(pairs))

    def test_calibration_and_evaluation(self):
        scores, labels = np.array([0.9, 0.8, 0.3, 0.2, 0.1]), np.array([1, 1, 0, 0, 0])
        c = calibrate(scores, labels)
        self.assertEqual(c["calibration"]["f1"], 1.0)
        self.assertTrue(0.3 < c["threshold"] <= 0.8)
        pairs, _ = build_pairs(load_contradoc(FIX), neg_per_doc=2)
        ev = evaluate(pairs, np.array([0.9 if p.label else 0.1 for p in pairs]), 0.5)
        self.assertEqual((ev["precision"], ev["recall"]), (1.0, 1.0))
        self.assertIn("Numeric", ev["recall_by_type"])

    def test_run_end_to_end_with_stand_in(self):
        r = run_contradoc(FIX, LexicalNLI())
        self.assertEqual(r["scorer"], "lexical-stand-in")
        self.assertIn("threshold", r)
        self.assertEqual(r["calibration_pairs"] + r["test_pairs"], sum(r["pair_stats"][k] for k in ("positives", "negatives")))


class TestNLIAudit(unittest.TestCase):
    def test_sibling_pairs(self):
        titles = {"d1": "Runbook: perf-canary latency targets", "d2": "Runbook: perf-canary latency targets (draft)",
                  "d3": "Quarterly billing review"}
        pairs = sibling_doc_pairs(titles)
        self.assertEqual([(a, b) for a, b, _ in pairs], [("d1", "d2")])

    def test_audit_runs_and_is_gold_blind(self):
        from tests.test_erb import DOCS, QROWS
        from eval.erb_setup import build
        s = build(DOCS, parse_questions(QROWS), ingest_time=T)
        r1 = run_nli_audit(s, LexicalNLI(), threshold=0.0, at=T, max_pairs=200)
        s.questions = []                                               # remove every question
        r2 = run_nli_audit(s, LexicalNLI(), threshold=0.0, at=T, max_pairs=200)
        self.assertEqual(r1["candidate_sentence_pairs"], r2["candidate_sentence_pairs"])   # candidates never use gold
        self.assertEqual(r1["flagged"], r2["flagged"])
        self.assertTrue(all(c.kind == "NLI_CONTRADICTION" for c in r1["conflicts"]))


if __name__ == "__main__":
    unittest.main()


class TestCalibrationEdgeAndLift(unittest.TestCase):
    def test_grid_extends_beyond_095_and_flags_edges(self):
        scores = np.array([0.999, 0.998, 0.97, 0.96, 0.955, 0.2])
        labels = np.array([1, 1, 0, 0, 0, 0])
        c = calibrate(scores, labels)
        self.assertGreater(c["threshold"], 0.97)                 # the old grid capped this at 0.95
        self.assertEqual(c["calibration"]["f1"], 1.0)
        self.assertIn("threshold_at_grid_edge", c)

    def test_audit_reports_lift(self):
        from tests.test_erb import DOCS, QROWS
        from eval.erb_setup import build
        s = build(DOCS, parse_questions(QROWS), ingest_time=T)
        r = run_nli_audit(s, LexicalNLI(), threshold=0.0, at=T, max_pairs=200)
        for k in ("flag_rate_all_doc_pairs", "flag_rate_conflicting_question_doc_pairs", "lift"):
            self.assertIn(k, r["lift"])
