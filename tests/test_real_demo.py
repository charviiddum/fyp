"""Real-data demo: selection by rule, generated edit, detector -> queue -> worker -> executor, report."""
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from p1_data.loaders.enterprise_rag_bench import parse_questions


class TestRealDemo(unittest.TestCase):
    def test_runs_end_to_end_without_hand_written_values(self):
        from tests.test_erb import DOCS, QROWS
        from eval.erb_setup import build
        from scripts.run_real_demo import run
        s = build(DOCS, parse_questions(QROWS), ingest_time=datetime(2026, 1, 1))
        with tempfile.TemporaryDirectory() as d:
            t = run(s, seed=7, out=Path(d))
            self.assertTrue((Path(d) / "real_demo.md").exists())
            self.assertTrue((Path(d) / "real_demo.json").exists())
        e = t["edit"]
        self.assertNotEqual(e["old"], e["new"])
        corpus = " ".join(doc.content for doc in DOCS)
        new_number = e["new"].split()[0]
        self.assertNotIn(f" {new_number} ", f" {corpus} ")              # generated, not taken from the corpus
        self.assertEqual([x["type"] for x in t["detected"]], ["UPDATE"])  # found by the change detector
        self.assertIn(tuple(t["fact"][k] for k in ("subject", "attribute")),
                      {tuple(k) for x in t["detected"] for k in x["changed_keys"]})
        if not t["selection"]["relaxed"]:
            self.assertTrue(any(c["other_document"] for c in t["copies"]))   # the strict selection rule held
        for name, r in t["results"].items():
            self.assertEqual(r["worker"]["errors"], [], name)


if __name__ == "__main__":
    unittest.main()


class TestSelectionDiagnostics(unittest.TestCase):
    def test_failure_reports_counts_per_condition(self):
        from tests.test_erb import DOCS, QROWS
        from eval.erb_setup import build
        from scripts.run_real_demo import select_case
        s = build(DOCS, parse_questions(QROWS), ingest_time=datetime(2026, 1, 1))
        try:
            out = select_case(s, 7, 0)                       # k = 0: nothing can reach the top-k
        except LookupError as e:
            stats = e.args[0]
            self.assertIn("with_copy_in_other_document", stats)
            self.assertEqual(stats["stale_copy_in_top_k"], 0)
        else:
            self.fail(f"expected LookupError, got {out[:1]}")
