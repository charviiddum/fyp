"""Cross-source linking and the learned ranker inside the maintenance loop (p2_estimation/link_impact.py)."""
import json
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import numpy as np

from contracts.models import ChangeEvent, Node
from eval.cross_source_eval import run_cross_source_eval
from eval.erb_setup import build
from eval.linked_loop_eval import choose_thresholds, cluster_ci, summarise
from eval.maintenance_eval import make_conflict_filter
from eval.synthetic_corpus import make_corpus
from p1_data.change_detector import ChunkRecord, DetectedChange
from p1_data.event_queue import EventQueue
from p1_data.graph_store import content_hash
from p1_data.memory import EpisodicLog
from p2_estimation.erb_lexicon import erb_extractor
from p2_estimation.graph_dataset import build_graph_data
from p2_estimation.link_impact import CalibratedRanker, CrossSourceLinker, platt
from p3_optimization.pipeline import MaintenancePipeline
from p3_optimization.worker import MaintenanceWorker
from serving.bm25 import BM25, BM25Estimator

ROOT = Path(__file__).resolve().parent.parent
AT = datetime(2026, 1, 1)
PAGE = "Operations page for the checkout tier. The p99 latency target is 270 ms. Alerts go to the on-call engineer."


def plan_kw(s, g, bm25):
    return dict(typed_only=True, conflict_filter=make_conflict_filter(s), extra_estimators=[BM25Estimator(bm25, g)],
                invalidate_superseded=False, conflict_scope="change", fold_quality=True, exposure_prior=0.1,
                quality_scope="conflicts")


class TestLinkedLoop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = build(make_corpus(n_docs_per_service=2, n_filler_docs=30), [], ingest_time=AT)

    def store(self, linked=True, ranker=None):
        """A page whose fact is named by its title, a rewritable copy, a chat copy, and an unrelated chunk."""
        s = self.s
        g = s.graph.fork()
        texts = {"page#c0": (PAGE, "confluence"),
                 "copy#c0": ("Note for the ticket: the p99 latency target is 270 ms.", "jira"),
                 "drive#c0": ("Heads up, the p99 latency target is 0.27 seconds.", "google_drive"),
                 "other#c0": ("Our p99 latency target is 900 ms.", "google_drive")}
        for cid, (t, src) in texts.items():
            g.add_node(Node(cid, "CHUNK", src, "sre", t, content_hash(t), t_created=AT))
        bm25 = BM25({n.artifact_id: n.content for n in g.nodes("CHUNK", retrievable_only=True)})
        ex = erb_extractor(s.whitelist)
        for f in ex.extract(PAGE, artifact_id="page#c0", source_id="confluence", domain="sre", t_created=AT,
                            subject_hint="checkout_page"):
            g.add_fact(f)
        linker = CrossSourceLinker(g, s.registry, s.titles, bm25, ranker=ranker) if linked else None
        pipe = MaintenancePipeline(g, s.registry, extractor=ex, log=EpisodicLog(), linker=linker)
        return g, bm25, pipe

    def change(self, new="The p99 latency target is 400 ms."):
        text = PAGE.replace("The p99 latency target is 270 ms.", new)
        ev = ChangeEvent("ev1", "page#c0", "UPDATE", content_hash(text), AT)
        return DetectedChange(ev, ChunkRecord(text, "confluence", "sre", None, "checkout_page"), None)

    def run_worker(self, g, bm25, pipe, change):
        q, outs = EventQueue(), []
        q.publish(change.event.event_id, change)
        w = MaintenanceWorker(pipe, q, plan_kw=plan_kw(self.s, g, bm25), index=bm25,
                              on_planned=lambda c, o: outs.append(o))
        st = w.run(AT)
        self.assertEqual(st.errors, [])
        return w, outs[0]

    def test_without_a_linker_the_copies_are_missed(self):
        g, bm25, pipe = self.store(linked=False)
        _, out = self.run_worker(g, bm25, pipe, self.change())
        self.assertEqual((out.linked_facts, out.review_queue), ([], []))
        for c in ("copy#c0", "drive#c0"):
            self.assertTrue(g.get_node(c).retrievable)
            self.assertNotIn("400", g.get_node(c).content)

    def test_linked_copies_are_repaired_and_other_values_left_alone(self):
        g, bm25, pipe = self.store()
        w, out = self.run_worker(g, bm25, pipe, self.change())
        self.assertEqual({f.artifact_id for f in out.linked_facts}, {"copy#c0", "drive#c0"})
        self.assertEqual({f.key for f in out.linked_facts}, {("checkout_page", "latency_p99")})
        for c in ("copy#c0", "drive#c0"):                     # rewritten or hidden, never still serving 270 ms
            n = g.get_node(c)
            self.assertTrue(not n.retrievable or "270" not in n.content and "0.27" not in n.content, n)
        self.assertTrue(g.get_node("other#c0").retrievable)
        self.assertIn("900 ms", g.get_node("other#c0").content)
        self.assertFalse({c.artifact_id for c in out.review_queue} &
                         {p.artifact_id for p in out.plans if p.action != "RETAIN"})
        # the whole repair can be undone
        w.executor.rollback("ev1", AT)
        self.assertIn("270 ms", g.get_node("copy#c0").content)
        self.assertTrue(g.get_node("copy#c0").retrievable)

    def test_a_change_an_equal_authority_contradicts_is_not_spread_through_links(self):
        """One wrong edit to a page that a second wiki page contradicts must not overwrite the correct copies."""
        for source, contested in (("confluence", True), ("google_drive", False)):       # tier 1, tier 2
            with self.subTest(source=source):
                g, bm25, pipe = self.store()
                g.add_node(Node("peer#c0", "CHUNK", source, "sre", PAGE, content_hash(PAGE), t_created=AT))
                bm25.update("peer#c0", PAGE)
                for f in pipe.extractor.extract(PAGE, artifact_id="peer#c0", source_id=source, domain="sre",
                                                t_created=AT, subject_hint="checkout_page"):
                    g.add_fact(f)
                _, out = self.run_worker(g, bm25, pipe, self.change())
                self.assertEqual(out.contested_by, ["peer#c0"] if contested else [])
                self.assertEqual(bool(out.linked_facts), not contested)
                if contested:
                    self.assertIn("270 ms", g.get_node("copy#c0").content)
                    self.assertTrue(g.get_node("copy#c0").retrievable)
                    self.assertIn("copy#c0", {c.artifact_id for c in out.review_queue})

    def test_a_contested_change_is_planned_as_without_a_linker(self):
        plans = []
        for linked in (False, True):
            g, bm25, pipe = self.store(linked=linked)
            for f in pipe.extractor.extract(PAGE, artifact_id="peer#c0", source_id="confluence", domain="sre",
                                            t_created=AT, subject_hint="checkout_page"):
                if not g.has_node("peer#c0"):
                    g.add_node(Node("peer#c0", "CHUNK", "confluence", "sre", PAGE, content_hash(PAGE), t_created=AT))
                    bm25.update("peer#c0", PAGE)
                g.add_fact(f)
            _, out = self.run_worker(g, bm25, pipe, self.change())
            plans.append((out.impacts, [(p.artifact_id, p.action) for p in out.plans],
                          [d.policy for d in out.directives]))
        self.assertEqual(plans[0], plans[1])

    def test_links_alone_cannot_tell_an_unnamed_coincidence_from_a_copy(self):
        """Known limit, and the reason a ranker gates repairs: same attribute and value, but another service."""
        g, bm25, pipe = self.store()
        text = "For the billing exporter the p99 latency target is 270 ms."
        g.add_node(Node("coincidence#c0", "CHUNK", "jira", "sre", text, content_hash(text), t_created=AT))
        bm25.update("coincidence#c0", text)
        _, out = self.run_worker(g, bm25, pipe, self.change())
        self.assertIn("coincidence#c0", {f.artifact_id for f in out.linked_facts})

    def test_planning_alone_writes_nothing(self):
        g, bm25, pipe = self.store()
        pipe.apply_detected(self.change(), AT, AT)
        before = len(g.all_facts(include_invalid=True))
        out = pipe.plan_change(self.change().event, AT, [], **plan_kw(self.s, g, bm25))
        self.assertTrue(out.linked_facts)
        self.assertEqual(len(g.all_facts(include_invalid=True)), before)

    def test_an_edit_that_changes_no_value_links_but_repairs_nothing(self):
        g, bm25, pipe = self.store()
        _, out = self.run_worker(g, bm25, pipe, self.change("The p99 latency target remains 270 ms."))
        self.assertEqual(out.linked_facts, [])
        self.assertIn("270 ms", g.get_node("copy#c0").content)

    def test_new_and_deleted_chunks_update_the_link_index(self):
        g, bm25, pipe = self.store()
        text = "FYI: " + PAGE
        ev = ChangeEvent("ev2", "late#c0", "CREATE", content_hash(text), AT)
        pipe.apply_detected(DetectedChange(ev, ChunkRecord(text, "slack", "sre"), None), AT, AT)
        self.assertEqual({(e.src, e.dst) for e in g.neighbors("late#c0", edge_types=["CONTAINS"])},
                         {("late#c0", "page#c0")})
        self.assertIsNotNone(pipe.linker.evidence("ev2"))
        ev = ChangeEvent("ev3", "late#c0", "DELETE", "deleted", AT)
        pipe.apply_detected(DetectedChange(ev, None, None), AT, AT)
        self.assertNotIn("late#c0", pipe.linker.cidx)

    def test_ranker_gates_repairs_and_survives_saving(self):
        s = self.s
        examples = []
        run_cross_source_eval(s, 6, at=AT, collect=examples, splits=("dev",))
        data = build_graph_data(s.graph, registry=s.registry)
        from eval.gnn_eval import pick_embedder
        emb = pick_embedder(data)
        r = CalibratedRanker.train("R-SAGE", data, examples, registry=s.registry, embedder=emb, seeds=(0,), epochs=3)
        r.act_threshold = 0.0
        g, bm25, pipe = self.store(ranker=r)
        _, out = self.run_worker(g, bm25, pipe, self.change())
        self.assertEqual({f.artifact_id for f in out.linked_facts}, {"copy#c0", "drive#c0"})
        p = pipe.linker.evidence("ev1").probabilities()
        self.assertTrue(p and all(0 <= v <= 1 for v in p.values()))
        with tempfile.TemporaryDirectory() as d:
            r.act_threshold = 1.01                            # nothing is certain enough
            r.save(Path(d))
            r2 = CalibratedRanker.load(Path(d), data, registry=s.registry, embedder=emb)
        self.assertEqual(r2.act_threshold, 1.01)
        g, bm25, pipe = self.store(ranker=r2)
        _, out = self.run_worker(g, bm25, pipe, self.change())
        self.assertEqual(out.linked_facts, [])
        self.assertIn("copy#c0", {c.artifact_id for c in out.review_queue})    # left for a person instead
        p2 = pipe.linker.evidence("ev1").probabilities()
        self.assertEqual(set(p), set(p2))
        np.testing.assert_allclose([p[k] for k in sorted(p)], [p2[k] for k in sorted(p)])


class TestCalibrationAndSummary(unittest.TestCase):
    def test_platt_recovers_a_logistic_and_never_reverses(self):
        rng = np.random.default_rng(0)
        s = rng.normal(size=20000) * 3 + 5
        y = rng.random(len(s)) < 1 / (1 + np.exp(-(1.5 * s - 8)))
        a, b = platt(s, y)
        self.assertAlmostEqual(a, 1.5, delta=0.1)
        self.assertAlmostEqual(b, -8, delta=0.5)
        a, b = platt(-s, y)
        self.assertEqual(a, 0.0)
        self.assertAlmostEqual(1 / (1 + np.exp(-b)), y.mean(), delta=0.01)

    def test_threshold_choice(self):
        hits = [{"gold": g, "r": s} for s, g in [(0.9, True), (0.8, True), (0.42, False), (0.1, False)]]
        choice, curves = choose_thresholds(hits, gates=("r",))
        self.assertEqual(choice["r"], 0.8)                  # best F1, and the strictest of the tied values
        self.assertEqual(curves["r"][0]["kept_other"], 2)

    def test_cluster_ci_is_wider_when_cases_repeat_a_page(self):
        v = [1.0, -1.0] * 20
        lo, hi = cluster_ci(v, [str(i) for i in range(40)])
        lo2, hi2 = cluster_ci(v, [str(i % 4) for i in range(40)])
        self.assertGreater(hi2 - lo2, hi - lo)

    def test_paired_differences_do_not_merge_cases(self):
        row = dict(mode="UPDATE", exposed=True, label="CORRECT", holders=1, holders_acted=0, holders_rewritten=0,
                   edit_withheld=0, contested=0, cost=0.0, plan_seconds=0.0)
        rows = [dict(row, case_id=f"41:{i}", origin=str(i), arm=a, crag=c, other_acted=0)
                for i, (x, y) in enumerate([(-1, 1), (-1, 1), (1, 1)]) for a, c in (("M6-TR-ID", x), ("links", y))]
        d = summarise(rows)["UPDATE"]["paired"]["links - M6-TR-ID"]["crag_exposed"]
        self.assertEqual((d[0], d[3]), (1.3333, 3))


class TestLinkedLoopScript(unittest.TestCase):
    def test_smoke(self):
        with tempfile.TemporaryDirectory() as d:
            xs, out = Path(d) / "xs", Path(d) / "loop"
            for cmd in (["scripts.run_cross_source", "--synthetic", "--cases", "6", "--out", str(xs)],
                        ["scripts.run_linked_loop", "--synthetic", "--data", str(xs), "--out", str(out), "--seeds", "41",
                         "--cases", "4", "--dev-cases", "6", "--epochs", "3", "--rsage-seeds", "0"]):
                r = subprocess.run([sys.executable, "-m", *cmd], cwd=ROOT, capture_output=True, text=True,
                                   timeout=600)
                self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            res = json.loads((out / "linked_loop_summary.json").read_text())["results"]
            up = res["UPDATE"]["table"]
            self.assertGreaterEqual(up["oracle"]["crag_all"], up["M0"]["crag_all"])
            self.assertGreaterEqual(up["links"]["holders_acted_share"], up["links+R-SAGE"]["holders_acted_share"])
            self.assertIn("links+R-SAGE", res["POISON"]["table"])
            self.assertTrue((out / "ranker" / "ranker.npz").exists())


if __name__ == "__main__":
    unittest.main()
