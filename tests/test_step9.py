"""Roadmap step 9: regenerator for GENERATED artifacts, CP-SAT verification, report tables."""
import json
import random
import tempfile
import unittest
from pathlib import Path

from contracts.models import MaintenancePlan
from demo import scenario as S
from p1_data.executor import Executor
from p1_data.memory import EpisodicLog
from p1_data.source_registry import Registry
from p3_optimization.optimizer import allowed_actions, optimize
from p3_optimization.pipeline import MaintenancePipeline
from p3_optimization.regenerator import FactGuidedRegenerator
from scripts.verify_cpsat import compare, random_input


class TestRegenerator(unittest.TestCase):
    def setUp(self):
        self.g = S.build_graph()
        self.pipe = MaintenancePipeline(self.g, Registry.load(), log=EpisodicLog())
        self.pipe.extract_all(S.t_valid_map())
        self.pipe.apply_change(S.CHANGE, S.NEW_POLICY_TEXT, S.CHANGE_EFFECTIVE, S.NOW)
        self.regen = FactGuidedRegenerator(self.pipe.extractor)

    def test_rebuild_regenerates_from_current_sources(self):
        Executor(self.g, self.pipe.log, extractor=self.pipe.extractor, regenerator=self.regen).apply(
            "e", [MaintenancePlan("gen_sum_01", "REBUILD", "t", 15.0, 1.0, 1.0)], S.NOW)
        node = self.g.get_node("gen_sum_01")
        self.assertIn("750", node.content)
        self.assertNotIn("500", node.content)
        self.assertEqual([f.value for f in self.g.facts_for("gen_sum_01")], ["750 USD"])

    def test_rebuild_refused_without_regenerator(self):
        with self.assertRaises(ValueError):
            Executor(self.g, self.pipe.log, extractor=self.pipe.extractor).apply(
                "e", [MaintenancePlan("gen_sum_01", "REBUILD", "t", 15.0, 1.0, 1.0)], S.NOW)

    def test_rebuild_offered_only_with_regenerator(self):
        out = self.pipe.plan_change(S.CHANGE, S.NOW, S.RETRIEVAL_LOG)
        self.assertNotIn("REBUILD", allowed_actions(out.optimizer_input, "GENERATED"))
        self.pipe.regenerator = self.regen
        out = self.pipe.plan_change(S.CHANGE, S.NOW, S.RETRIEVAL_LOG)
        self.assertIn("REBUILD", allowed_actions(out.optimizer_input, "GENERATED"))


class TestCPSATVerification(unittest.TestCase):
    def test_generator_produces_solvable_instances(self):
        rng = random.Random(7)
        statuses = [optimize(random_input(rng, n=rng.randint(4, 14)), backend="highs")[1].status for _ in range(30)]
        self.assertGreaterEqual(sum(s == "OPTIMAL" for s in statuses), 25)

    def test_backends_agree(self):
        try:
            import ortools  # noqa: F401
        except ImportError:
            self.skipTest("ortools not installed (python -m pip install ortools)")
        rng = random.Random(11)
        for _ in range(20):
            same_status, obj_ok, _, rh, rc = compare(random_input(rng, n=rng.randint(4, 10)))
            self.assertTrue(same_status, (rh.status, rc.status))
            self.assertTrue(obj_ok, (rh.objective, rc.objective))


class TestReportTables(unittest.TestCase):
    def test_missing_results_are_listed_not_fatal(self):
        import subprocess
        import sys
        root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as d:
            summ = {"by_mode": {"FACT_LEVEL": {"cases": 2, "exposed_cases": 1, "exposed": {
                "M0": {"correct": 0, "stale": 1, "wrong": 0, "mixed": 0, "refused": 0, "crag_mean": -1.0,
                       "crag_ci95": [-1.0, -1.0], "cost_mean": 0.0, "ctx_mixed_rate": 1.0},
                "M6": {"correct": 1, "stale": 0, "wrong": 0, "mixed": 0, "refused": 0, "crag_mean": 1.0,
                       "crag_ci95": [1.0, 1.0], "cost_mean": 2.0, "ctx_mixed_rate": 0.0}},
                "all": {}, "paired_vs_M6_exposed": {"M0": {"n": 1, "mean_diff": 2.0, "ci95": [2.0, 2.0],
                                                             "p_ref_not_better": 0.0}}}}}
            (Path(d) / "erb_eval_confirm").mkdir()
            (Path(d) / "erb_eval_confirm" / "summary.json").write_text(json.dumps(summ))
            out = Path(d) / "R.md"
            r = subprocess.run([sys.executable, "-m", "scripts.make_report_tables", "--data", d, "--out", str(out)],
                               cwd=root, capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 0, r.stderr)
            text = out.read_text()
            self.assertIn("| M6 | 1 | 0 | 0 | 0 | +1.00", text)
            self.assertIn("Not run yet", text)


if __name__ == "__main__":
    unittest.main()


class TestBackendDefault(unittest.TestCase):
    def test_highs_is_default_even_if_ortools_installed(self):
        import os
        from p3_optimization.optimizer import available_backend
        old = os.environ.pop("KGEVO_BACKEND", None)
        try:
            self.assertEqual(available_backend(), "highs")
        finally:
            if old is not None:
                os.environ["KGEVO_BACKEND"] = old
