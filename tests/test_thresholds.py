"""Thresholds config + dev-only calibration (scripts/calibrate_thresholds.py)."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

from p1_data.thresholds import DEFAULT_PATH, Thresholds, from_args, save
from scripts.calibrate_thresholds import knee, sweep_k, sweep_threshold

ROOT = Path(__file__).resolve().parent.parent


class TestThresholdsConfig(unittest.TestCase):
    def test_default_file_reproduces_hand_set_values(self):
        th = Thresholds.load()
        self.assertEqual(th, Thresholds())
        self.assertEqual(th.trust_gate_resolution, 0.345)
        self.assertEqual(th.edit_focus_k, 10)
        self.assertIsInstance(th.edit_focus_k, int)
        prov = yaml.safe_load(DEFAULT_PATH.read_text())["provenance"]
        self.assertTrue(all(p["how"] == "prior" for p in prov.values()))

    def test_overrides_and_types(self):
        th = Thresholds().with_overrides(["anchor=0.45", "edit_focus_k=5"])
        self.assertEqual(th.anchor, 0.45)
        self.assertEqual(th.edit_focus_k, 5)
        self.assertEqual(Thresholds().anchor, 0.6)  # frozen original untouched
        with self.assertRaises(ValueError):
            Thresholds().with_overrides(["nope=1"])
        with self.assertRaises(ValueError):
            Thresholds().with_overrides(["anchor"])

    def test_unknown_key_in_file_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.yaml"
            p.write_text(yaml.safe_dump({"values": {"anchor": 0.5, "typo_threshold": 0.1}}))
            with self.assertRaises(ValueError):
                Thresholds.load(p)

    def test_save_load_roundtrip_with_provenance(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.yaml"
            th = Thresholds().with_overrides(["containment_edge=0.3"])
            save(th, p, {"containment_edge": {"how": "calibrated"}}, note="x")
            self.assertEqual(from_args(str(p)), th)
            prov = yaml.safe_load(p.read_text())["provenance"]
            self.assertEqual(prov["containment_edge"]["how"], "calibrated")
            self.assertEqual(prov["anchor"]["how"], "prior")
            self.assertEqual(from_args(str(p), ["anchor=0.1"]).anchor, 0.1)


class TestCalibrationRules(unittest.TestCase):
    def test_knee_picks_cheapest_point_within_tolerance(self):
        grid = [0.2, 0.4, 0.6, 0.8]
        recall = [1.0, 0.99, 0.90, 0.5]
        added = [9.0, 4.0, 2.0, 1.0]
        self.assertEqual(knee(grid, recall, added, tol=0.02), (0.4, 1))
        self.assertEqual(knee(grid, recall, added, tol=0.0), (0.2, 0))

    def test_sweeps_are_monotone(self):
        scores = [{"gold": {"a", "b"}, "before": {"x"},
                   "containment": {"a": 0.9, "b": 0.3, "z": 0.25}, "focus": ["a", "z", "b"]}]
        rec, add = sweep_threshold(scores, "containment", [0.2, 0.5, 0.95])
        self.assertEqual(rec, [1.0, 0.5, 0.0])
        self.assertEqual(add, [3.0, 1.0, 0.0])
        rec, add = sweep_k(scores, [1, 2, 3])
        self.assertEqual(rec, [0.5, 0.5, 1.0])
        self.assertEqual(add, [1.0, 2.0, 3.0])

    def test_calibration_script_smoke(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "cal.yaml"
            r = subprocess.run([sys.executable, "-m", "scripts.calibrate_thresholds", "--synthetic",
                                "--skip-trust", "--cases", "20", "--out", str(out)],
                               cwd=ROOT, capture_output=True, text=True, timeout=600)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            th = Thresholds.load(out)
            doc = yaml.safe_load(out.read_text())
            for k in ("containment_estimator", "anchor", "edit_focus_k", "entity_resolution"):
                self.assertEqual(doc["provenance"][k]["how"], "calibrated", k)
            self.assertEqual(th.containment_edge, th.containment_estimator)
            self.assertEqual(doc["provenance"]["trust_gate_resolution"]["how"], "prior")
            self.assertEqual(th.num_tol, Thresholds().num_tol)


if __name__ == "__main__":
    unittest.main()
