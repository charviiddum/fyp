"""Roadmap step 6: change detector, event queue, CREATE/DELETE handling, worker, access control, router."""
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from contracts.models import Node
from p1_data.change_detector import ChangeDetector, ChunkRecord, content_hash
from p1_data.event_queue import EventQueue
from p1_data.graph_store import BiTemporalGraph
from p1_data.loaders.enterprise_rag_bench import parse_questions
from p2_estimation.erb_lexicon import erb_extractor
from serving.bm25 import BM25
from serving.router import AccessPolicy, QueryRouter, RoutedRetriever

T = datetime(2026, 1, 1)
R = lambda text, src="confluence": ChunkRecord(text, src, "infra_sre", "dsid_x", "perf-canary")  # noqa: E731


class TestChangeDetector(unittest.TestCase):
    def setUp(self):
        self.old = {"a#c0": R("The perf-canary service has a p99 latency target of 250 ms."),
                    "a#c1": R("Unchanged text."), "a#c2": R("To be deleted.")}
        self.new = {"a#c0": R("The perf-canary service has a p99 latency target of 190 ms."),
                    "a#c1": R("Unchanged text."), "a#c3": R("A brand new chunk.")}
        self.det = ChangeDetector(lambda: erb_extractor())

    def test_types_and_unchanged_ignored(self):
        got = {c.event.source_artifact_id: c.event.change_type for c in self.det.diff(self.old, self.new, T)}
        self.assertEqual(got, {"a#c0": "UPDATE", "a#c2": "DELETE", "a#c3": "CREATE"})

    def test_event_ids_are_deterministic(self):
        ids = lambda: [c.event.event_id for c in self.det.diff(self.old, self.new, T)]  # noqa: E731
        self.assertEqual(ids(), ids())
        self.assertIn(content_hash(self.new["a#c0"].content)[:8], ids()[0])

    def test_fact_diff_names_the_changed_key(self):
        upd = next(c for c in self.det.diff(self.old, self.new, T) if c.event.change_type == "UPDATE")
        self.assertIn(("perf-canary", "latency_p99"), upd.fact_diff.changed_keys)


class TestEventQueue(unittest.TestCase):
    def test_idempotent_poll_commit_redelivery_replay_persist(self):
        q = EventQueue()
        self.assertEqual(q.publish("e1", {"x": 1}), 0)
        self.assertIsNone(q.publish("e1", {"x": 1}))             # duplicate key dropped
        q.publish("e2", {"x": 2})
        self.assertEqual([r.key for r in q.poll("g")], ["e1", "e2"])
        q.commit("g", 0)
        self.assertEqual([r.key for r in q.poll("g")], ["e2"])   # uncommitted -> redelivered
        self.assertEqual(q.lag("g"), 1)
        with self.assertRaises(ValueError):
            q.commit("g", -1)
        q.seek("g", 0)                                           # replay from the start
        self.assertEqual(len(q.poll("g")), 2)
        self.assertEqual(q.poll("other")[0].key, "e1")           # groups are independent
        with tempfile.TemporaryDirectory() as d:
            q.dump(Path(d) / "q.jsonl")
            self.assertEqual(len(EventQueue.load(Path(d) / "q.jsonl")), 2)


class TestCreateDeleteAndWorker(unittest.TestCase):
    def _setup(self):
        from tests.test_erb import DOCS, QROWS
        from eval.erb_setup import build
        return build(DOCS, parse_questions(QROWS), ingest_time=T)

    def test_create_and_delete_follow_invalidate_never_delete(self):
        from p1_data.memory import EpisodicLog
        from p3_optimization.pipeline import MaintenancePipeline
        s = self._setup()
        g = s.graph.fork()
        pipe = MaintenancePipeline(g, s.registry, extractor=erb_extractor(s.whitelist), log=EpisodicLog())
        victim = next(n.artifact_id for n in g.nodes("CHUNK", retrievable_only=True) if g.facts_for(n.artifact_id))
        old = {victim: R(g.get_node(victim).content)}
        new = {"dsid_conf01#c950": R("The perf-canary service has a p99 latency target of 190 ms.", "slack")}
        for ch in ChangeDetector().diff(old, new, T):
            pipe.apply_detected(ch, T, T)
        self.assertTrue(g.has_node(victim))                               # never deleted
        self.assertFalse(g.get_node(victim).retrievable)
        kept = [f for f in g.all_facts(include_invalid=True) if f.artifact_id == victim]
        self.assertTrue(kept)                                                 # facts still exist (history)
        self.assertTrue(all(f.t_invalid == T for f in kept))                  # ... with their validity ended
        self.assertEqual(g.facts_for(victim), [])                             # no longer current
        self.assertTrue(g.get_node("dsid_conf01#c950").retrievable)
        self.assertTrue(g.has_node("emb:dsid_conf01#c950"))
        self.assertTrue(g.facts_for("dsid_conf01#c950"))

    def test_worker_commits_only_after_success_and_redelivers_on_error(self):
        from p1_data.memory import EpisodicLog
        from p3_optimization.pipeline import MaintenancePipeline
        from p3_optimization.worker import MaintenanceWorker
        s = self._setup()
        g = s.graph.fork()
        pipe = MaintenancePipeline(g, s.registry, extractor=erb_extractor(s.whitelist), log=EpisodicLog())
        cid = next(n.artifact_id for n in g.nodes("CHUNK", retrievable_only=True))
        q = EventQueue()
        for ch in ChangeDetector().diff({cid: R(g.get_node(cid).content)}, {cid: R("Edited text.")}, T):
            q.publish(ch.event.event_id, ch)
        q.publish("bad", object())                                        # malformed payload
        w = MaintenanceWorker(pipe, q, group="w", maintain=False)
        st = w.run(T)
        self.assertEqual(st.processed, 1)
        self.assertEqual(len(st.errors), 1)
        self.assertEqual(q.lag("w"), 1)                                  # the bad record stays uncommitted

    def test_stream_end_to_end(self):
        from eval.stream_eval import run_stream
        s = self._setup()
        r = run_stream(s, n_updates=2, n_creates=2, n_deletes=2, at=T)
        for t, d in r["detection"].items():
            self.assertEqual(d["detected"], d["gold"], t)
            self.assertEqual(d["true_positive"], d["gold"], t)
        self.assertEqual(r["queue"]["added_on_redetect"], 0)
        for name in ("M0", "M6"):
            self.assertEqual(r["workers"][name]["lag"], 0)
            self.assertTrue(r["probes"][name]["deleted_not_retrievable"])
            self.assertTrue(r["probes"][name]["created_retrievable"])


class TestAccessAndRouter(unittest.TestCase):
    def setUp(self):
        g = BiTemporalGraph()
        for cid, src, dom in (("c1", "hubspot", "sales"), ("c2", "hubspot", "sales"), ("c3", "jira", "infra_sre"),
                              ("c4", "confluence", "infra_sre"), ("c5", "gmail", "sales")):
            g.add_node(Node(cid, "CHUNK", src, dom, f"renewal quote latency {cid}"))
        g.add_node(Node("c6", "CHUNK", "confluence", "infra_sre", "renewal quote latency c6", allowed_roles=("sales",)))
        self.g = g
        self.idx = BM25({n.artifact_id: n.content for n in g.nodes("CHUNK")})
        self.pol = AccessPolicy({"engineering": ["confluence", "jira"], "sales": ["hubspot", "gmail", "confluence"]})

    def test_bm25_prefilter(self):
        self.assertEqual({d for d, _ in self.idx.search("renewal", 10, allowed=lambda d: d in ("c1", "c3"))},
                         {"c1", "c3"})

    def test_pre_filter_full_k_post_filter_loses_hits_none_leaks(self):
        rr = RoutedRetriever(self.idx, self.g, policy=self.pol)
        pre = rr.search("renewal quote latency", 3, role="engineering", access="pre")
        post = rr.search("renewal quote latency", 3, role="engineering", access="post")
        none = rr.search("renewal quote latency", 3, role="engineering", access="none")
        ok = lambda hits: all(self.pol.allowed("engineering", self.g.get_node(c)) for c, _, _ in hits)  # noqa: E731
        self.assertTrue(ok(pre) and ok(post))
        self.assertEqual(len(pre), 2)                         # only c3, c4 allowed (c6 is sales-only)
        self.assertLessEqual(len(post), len(pre))
        self.assertFalse(ok(none))

    def test_node_allowed_roles_override_source_policy(self):
        self.assertFalse(self.pol.allowed("engineering", self.g.get_node("c6")))   # confluence, but sales-only
        self.assertTrue(self.pol.allowed("sales", self.g.get_node("c6")))
        with self.assertRaises(KeyError):
            self.pol.allowed("nobody", self.g.get_node("c1"))

    def test_router_boosts_in_domain_without_excluding(self):
        from p2_estimation.erb_lexicon import DomainClassifier
        clf = DomainClassifier({"sales": ["renewal", "quote"], "infra_sre": ["latency"]}, min_hits=1)
        router = QueryRouter(clf, boost=10.0)
        scored = [("c3", 1.0), ("c1", 0.9)]
        out = router.rerank("renewal quote", scored, lambda c: self.g.get_node(c).domain)
        self.assertEqual([c for c, _ in out], ["c1", "c3"])                       # sales chunk boosted
        self.assertEqual(len(out), 2)                                               # nothing excluded


if __name__ == "__main__":
    unittest.main()
