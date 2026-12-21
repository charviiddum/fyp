import csv
import tempfile
import unittest
from pathlib import Path

from scripts.score_er_adjudication import score_sheet, wilson


class TestScoreERAdjudication(unittest.TestCase):
    def test_precision_bands_and_suggestion_agreement(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "s.csv"
            with open(p, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["mention_a", "mention_b", "score", "suggested", "same_entity (y/n)"])
                w.writerows([["a", "A", 0.95, "y", "y"], ["b", "B", 0.92, "y", "y"], ["c", "x", 0.4, "y", "n"],
                             ["d", "D", 0.35, "n", "y"], ["e", "f", 0.6, "n", "?"]])
            r = score_sheet(p)
            self.assertEqual((r["labelled"], r["unsure_or_blank"]), (4, 1))
            self.assertEqual(r["precision"], 0.75)
            self.assertEqual(r["by_score_band"]["[0.9, 1.0)"]["precision"], 1.0)
            self.assertEqual(r["by_score_band"]["[0.3, 0.5)"]["precision"], 0.5)
            self.assertEqual(r["labels_changed_from_suggestions"], {"changed": 2, "compared": 4})

    def test_wilson(self):
        lo, hi = wilson(8, 10)
        self.assertAlmostEqual(lo, 0.4902, places=3)
        self.assertAlmostEqual(hi, 0.9433, places=3)


if __name__ == "__main__":
    unittest.main()
