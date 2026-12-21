"""End-to-end reviewer-budget experiment (eval/e2e_maintenance_eval.py) on the synthetic corpus."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class TestE2EMaintenance(unittest.TestCase):
    def test_runs_and_is_consistent(self):
        with tempfile.TemporaryDirectory() as d:
            xs, out = Path(d) / "xs", Path(d) / "e2e"
            r = subprocess.run([sys.executable, "-m", "scripts.run_cross_source", "--synthetic", "--cases", "8",
                                "--out", str(xs)], cwd=ROOT, capture_output=True, text=True, timeout=600)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            r = subprocess.run([sys.executable, "-m", "scripts.run_e2e_maintenance", "--synthetic", "--data", str(xs),
                                "--seeds", "41", "--cases", "6", "--epochs", "3", "--rsage-seeds", "0",
                                "--out", str(out)], cwd=ROOT, capture_output=True, text=True, timeout=600)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            res = json.loads((out / "e2e_summary.json").read_text())["all"]["table"]
            self.assertGreaterEqual(res["oracle"]["crag"], res["M0"]["crag"])
            for rk in ("R-SAGE", "pair-GBM", "edit_focus", "trace", "SGC"):
                self.assertIn(f"review@1:{rk}", res)
                self.assertIn(f"reviews_to_full_repair:{rk}", res)
                # more reviews never repair fewer stale copies: CRAG is monotone in the budget for one ranker
                self.assertLessEqual(res[f"review@1:{rk}"]["stale"], res["M0"]["stale"])
            # the export's seed is refused as a held-out seed
            r = subprocess.run([sys.executable, "-m", "scripts.run_e2e_maintenance", "--synthetic", "--data", str(xs),
                                "--seeds", "11", "--cases", "2", "--out", str(out)], cwd=ROOT, capture_output=True,
                               text=True, timeout=600)
            self.assertNotEqual(r.returncode, 0)


if __name__ == "__main__":
    unittest.main()
