"""Graph visualiser: slices, facts, conflicts, faded history, GraphML."""
import json
import re
import tempfile
import unittest
from pathlib import Path

from demo import scenario as S
from p1_data.memory import EpisodicLog
from p1_data.source_registry import Registry
from p3_optimization.pipeline import MaintenancePipeline
from scripts.visualize_graph import _demo, build_view, write_graphml


class TestVisualizer(unittest.TestCase):
    def test_view_has_facts_and_conflicts(self):
        g = S.build_graph()
        pipe = MaintenancePipeline(g, Registry.load(), log=EpisodicLog())
        pipe.extract_all(S.t_valid_map())
        conflicts = pipe.audit(S.NOW, S.RETRIEVAL_LOG).conflicts
        v = build_view(g, ["chunk_exp_02"], hops=2, conflicts=conflicts)
        types = {n["type"] for n in v["nodes"]}
        self.assertIn("FACT", types)
        self.assertTrue(all(l["source"] in {n["id"] for n in v["nodes"]} for l in v["links"]))   # no dangling links
        self.assertIn("ASSERTS", {l["type"] for l in v["links"]})

    def test_demo_before_after_and_graphml(self):
        with tempfile.TemporaryDirectory() as d:
            before, after = _demo(Path(d))
            parse = lambda p: json.loads(re.search(r"const data = (\{.*?\});\n", p.read_text(), re.S).group(1))  # noqa: E731
            b, a = parse(before), parse(after)
            self.assertGreater(sum(l["type"] == "CONTRADICTS" for l in b["links"]), 0)
            self.assertEqual(sum(l["type"] == "CONTRADICTS" for l in a["links"]), 0)      # resolved by maintenance
            self.assertGreater(sum(not n["retrievable"] for n in a["nodes"]), 0)           # history kept, faded
            gm = write_graphml(S.build_graph(), Path(d) / "g.graphml")
            self.assertIn("<graphml", gm.read_text()[:400])


if __name__ == "__main__":
    unittest.main()
