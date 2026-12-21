"""Phase 2: provenance (P2-1), cross-source benchmark (P2-2), edit-focused retrieval, GNN dataset (offline)."""
import random
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import numpy as np

from contracts.models import Edge, Node
from p1_data.cross_source import (DEV_STYLES, CrossSourceGenerator, paraphrase, reformat)
from p1_data.graph_store import BiTemporalGraph
from p1_data.provenance import EditGenerator, EditRecord, ProvenanceConfig, ProvenanceLog
from p2_estimation.containment import EditFocusEstimator, build_containment_edges
from p2_estimation.graph_dataset import (RELATIONS, GraphData, ImpactExample, build_graph_data, case_view,
                                         load_examples, normalized, save_examples)
from p2_estimation.lgbm_estimator import _doc
from serving.bm25 import BM25

T = datetime(2026, 1, 1)


class TestProvenance(unittest.TestCase):
    def test_copy_needs_parent_and_create_must_not_have_one(self):
        with self.assertRaises(ValueError):
            EditRecord("e", "a", "u", "owner", "slack", "chat", "COPY", T)
        with self.assertRaises(ValueError):
            EditRecord("e", "a", "u", "owner", "slack", "chat", "CREATE", T, parent="b")
        with self.assertRaises(ValueError):
            EditRecord("e", "a", "u", "owner", "slack", "chat", "DELETE", T)

    def test_lineage_queries(self):
        gen, log = EditGenerator(seed=1), ProvenanceLog()
        gen.record(log, "o", "confluence", "CREATE", T)
        gen.record(log, "c1", "slack", "COPY", T, parent="o")
        gen.record(log, "c2", "gmail", "PARAPHRASE", T, parent="c1")
        gen.record(log, "x", "jira", "CREATE", T)
        self.assertEqual(log.origin_of("c2"), "o")
        self.assertEqual(log.copies_of("o"), {"c1", "c2"})
        self.assertEqual(len(log.independent_groups(["o", "c1", "c2", "x"])), 2)   # four artifacts, two origins
        with tempfile.TemporaryDirectory() as d:
            log.save(Path(d) / "p.jsonl")
            back = ProvenanceLog.load(Path(d) / "p.jsonl")
        self.assertEqual(back.records(), log.records())

    def test_generator_is_deterministic_and_config_valid(self):
        cfg = ProvenanceConfig.load()
        a = [EditGenerator(cfg, seed=5).author("slack") for _ in range(3)]
        b = [EditGenerator(cfg, seed=5).author("slack") for _ in range(3)]
        self.assertEqual(a, b)
        self.assertTrue(all(x.role in cfg.roles for x in a))


class TestCopyStyles(unittest.TestCase):
    def test_reformat_keeps_the_value(self):
        self.assertEqual(reformat("p99 latency target of 250 ms."), "p99 latency target of 0.25 seconds.")
        self.assertEqual(reformat("limit is 1,500 rps for pro"), "limit is 1.5k rps for pro")
        self.assertEqual(reformat("go-live on March 3, 2026."), "go-live on 2026-03-03.")
        self.assertEqual(reformat("go-live on 2026-03-03."), "go-live on March 3, 2026.")
        self.assertIsNone(reformat("no value here"))

    def test_paraphrase_keeps_numbers_and_codenames(self):
        out = paraphrase("FYI: The orion-gateway service has a p99 latency target of 250 ms.", random.Random(0), p=1.0)
        for keep in ("orion-gateway", "p99", "250", "ms"):
            self.assertIn(keep, out)
        self.assertNotIn("FYI", out)
        self.assertNotIn("target", out)


class TestCrossSourceGenerator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from eval.erb_setup import build
        from eval.synthetic_corpus import make_corpus
        cls.s = build(make_corpus(n_docs_per_service=3, n_filler_docs=10), [], ingest_time=T)
        from eval.maintenance_eval import authoritative_candidates
        from p1_data.mutation_engine import MutationEngine
        cls.facts = authoritative_candidates(cls.s, MutationEngine(cls.s.graph, seed=1), "INJECTED", 2)

    def _gen(self, seed=3):
        from p2_estimation.erb_lexicon import erb_extractor
        g = self.s.graph.fork()
        return g, CrossSourceGenerator(g, self.s.registry, seed=seed, extractor=erb_extractor(self.s.whitelist))

    def test_update_case(self):
        g, gen = self._gen()
        f = self.facts[0]
        cs = gen.make_case(g.get_fact(f.fact_id), attack="UPDATE", split="dev", at=T, effective=T, k_copies=4)
        self.assertEqual(len(cs.styles), 4)
        self.assertTrue(set(cs.styles.values()) <= set(DEV_STYLES))
        self.assertTrue(set(cs.styles) <= cs.case.gold_impacted)                  # every planted copy is gold
        self.assertEqual(cs.truth_value, cs.case.new_value)
        self.assertEqual({gen.log.parent_of(c) for c in cs.styles}, {cs.origin})
        self.assertEqual({r.kind for r in gen.log.records()} - {"COPY", "PARAPHRASE", "EDIT"}, set())
        self.assertEqual(_doc(next(iter(cs.styles))), _doc(cs.origin))             # split follows the origin

    def test_adversarial_poison_outnumbers_truth_but_not_by_lineage(self):
        g, gen = self._gen(seed=4)
        f = self.facts[1]
        cs = gen.make_case(g.get_fact(f.fact_id), attack="ADVERSARIAL", split="heldout", at=T, effective=T)
        truth = {a for a in cs.case.gold_impacted if g.get_node(a).artifact_type == "CHUNK"} | {cs.origin}
        self.assertGreater(len(cs.wrong), len(truth))
        self.assertEqual(cs.wrong_evidence, 1)                                     # all re-posts descend from one
        self.assertEqual(cs.truth_value, f.value)
        self.assertTrue(cs.gold_conflicts)
        self.assertEqual(cs.case.artifact_id, cs.wrong[0])
        self.assertEqual(gen.log.last(cs.wrong[0]).role, "external")

    def test_contradict_and_unknown_attack(self):
        g, gen = self._gen(seed=5)
        cs = gen.make_case(g.get_fact(self.facts[2].fact_id), attack="CONTRADICT", split="dev", at=T, effective=T)
        self.assertEqual(len(cs.wrong), 1)
        self.assertTrue(all(cs.wrong[0] in p for p in cs.gold_conflicts))
        with self.assertRaises(ValueError):
            gen.make_case(g.get_fact(self.facts[2].fact_id), attack="DELETE", split="dev", at=T, effective=T)

    def test_benchmark_eval_and_examples(self):
        from eval.cross_source_eval import run_cross_source_eval
        ex = []
        with tempfile.TemporaryDirectory() as d:
            r = run_cross_source_eval(self.s, 3, at=T, out=Path(d), collect=ex)
            lines = (Path(d) / "cross_source_cases.jsonl").read_text().splitlines()
            self.assertTrue((Path(d) / "cross_source_provenance.jsonl").exists())
        self.assertEqual(len(lines), len({l.split('"case_id": "')[1].split('"')[0] for l in lines}))   # unique ids
        up = r["dev"]["by_attack"]["UPDATE"]
        self.assertGreaterEqual(up["recall_after"], up["recall_before"])
        self.assertTrue(ex and all(len(e.candidates) == len(e.labels) == len(e.pair_features) for e in ex))
        self.assertEqual(ex[0].pair_feature_names[-3:], ["containment", "anchor", "edit_focus"])
        self.assertEqual(len(self.s.bm25.len), len(self.s.graph.nodes("CHUNK", retrievable_only=True)))  # cleaned


class TestEditFocus(unittest.TestCase):
    def test_edited_sentence_query_finds_buried_copy(self):
        g = BiTemporalGraph()
        filler = " ".join(f"Item {i} was reviewed by the platform group during the weekly sync." for i in range(25))
        texts = {"d1#c0": filler + " The orion-gateway p99 latency target is 250 ms. " + filler,
                 "d2#c0": "Heads up, orion-gateway p99 latency goal 250 ms",
                 "d3#c0": filler}
        for c, t in texts.items():
            g.add_node(Node(c, "CHUNK", "slack", "eng", t))
        hits = [e.artifact_id for e in EditFocusEstimator(BM25(texts), g, k=1)
                .estimate("ev", "d1#c0", focus="The orion-gateway p99 latency target is 250 ms.")]
        self.assertEqual(hits, ["d2#c0"])


class TestGraphDataset(unittest.TestCase):
    def graph(self):
        g = BiTemporalGraph()
        texts = {"d1#c0": "The orion-gateway service has a p99 latency target of 250 ms and more words here.",
                 "d1#c1": "Second chunk of the first document about paging.",
                 "d2#c0": "FYI: The orion-gateway service has a p99 latency target of 250 ms."}
        for doc in ("d1", "d2"):
            g.add_node(Node(doc, "DOCUMENT", "confluence", "eng", doc))
        for c, t in texts.items():
            g.add_node(Node(c, "CHUNK", "confluence", "eng", t))
            g.add_edge(Edge(f"po:{c}", c.split("#")[0], c, "PARENT_OF", 1.0))
        build_containment_edges(g, threshold=0.6)
        return g

    def test_build_view_and_roundtrip(self):
        g = self.graph()
        data = build_graph_data(g)
        self.assertEqual(data.ids, ["d1#c0", "d1#c1", "d2#c0"])
        self.assertEqual(set(data.adj), set(RELATIONS))
        self.assertEqual(data.adj["CONTAINS"][0, 2], data.adj["CONTAINS"][2, 0])     # symmetric
        self.assertGreater(data.adj["CONTAINS"][0, 2], 0)
        self.assertGreater(data.adj["SIBLING"][0, 1], 0)
        self.assertEqual(data.X.shape[1], len(data.feature_names))
        P = normalized(data.adj["CONTAINS"])
        self.assertTrue(np.allclose(P.toarray(), P.toarray().T))
        ex = ImpactExample("c1", "dev", "UPDATE", "d1#c0", ["d2#c0", "new"], [1, 1], [[0.0], [0.0]], ["x"],
                           {"new": {"text": "orion-gateway 250 ms", "source_id": "slack"}},
                           [("d1#c0", "new", "CONTAINS", 0.8)])
        X, adj, ch, cands = case_view(data, ex)
        self.assertEqual(X.shape[0], 4)
        self.assertEqual((ch, list(cands)), (0, [2, 3]))
        self.assertAlmostEqual(adj["CONTAINS"][0, 3], 0.8, places=5)
        self.assertEqual(data.X.shape[0], 3)                                          # base untouched
        with tempfile.TemporaryDirectory() as d:
            data.save(Path(d) / "g")
            back = GraphData.load(Path(d) / "g")
            save_examples([ex], Path(d) / "e.jsonl")
            self.assertEqual(load_examples(Path(d) / "e.jsonl")[0].new_edges, ex.new_edges)
        self.assertTrue(np.array_equal(back.X, data.X))
        self.assertEqual((back.adj["SIBLING"] != data.adj["SIBLING"]).nnz, 0)


if __name__ == "__main__":
    unittest.main()
