"""Phase 2 Review 1: F0 contracts, M3 cross-source linking, M4 entity resolution (offline, no downloads)."""
import unittest
from datetime import datetime

import numpy as np

from contracts.models import DEPENDENCE_EDGES, EDGE_TYPES, LINK_EDGES, Edge, Fact, Node
from p1_data.graph_store import BiTemporalGraph
from p2_estimation.conflict_detector import ConflictDetector, linked_fact_pairs
from p2_estimation.containment import (ContainmentEstimator, ContainmentIndex, SentenceAnchorEstimator,
                                       build_containment_edges, changed_sentence, containment, link_new_chunk)
from p2_estimation.edge_builder import build_link_edges, link_report
from p2_estimation.embed_links import SimilarityLinkEstimator, build_similarity_edges
from p2_estimation.entity_resolver import (EntityResolver, Mention, build_same_entity_edges, mentions_from_facts,
                                           normalise, pairwise_prf, resolved_fact_pairs)
from p3_optimization.impact import DEFAULT_TYPE_WEIGHTS, TraceEstimator

T = datetime(2026, 1, 1)
ORIGIN = ("The owning team reviewed the dashboards during the weekly sync. The orion-gateway service has a p99 "
          "latency target of 250 ms. Alerts route to the primary on-call engineer through the paging policy. "
          "Capacity planning for next quarter is tracked in the planning board. Runbooks are reviewed after "
          "every incident retrospective and published to the wiki.")
COPY = "FYI: The orion-gateway service has a p99 latency target of 250 ms."
REWORDED = "Heads up, orion-gateway system carries p99 latency goal 250 ms (as mentioned earlier)"
OTHER = ("Finance operations audited the release notes ahead of the customer cutover. The vega-router rate limit "
         "is 500 rps for the enterprise tier. Feature flags are cleaned up at the end of each release train.")


def graph():
    g = BiTemporalGraph()
    for doc, chunks in (("d1", [ORIGIN]), ("d2", [OTHER]), ("d3", [COPY]), ("d4", [REWORDED])):
        g.add_node(Node(doc, "DOCUMENT", "confluence", "eng", doc, t_created=T))
        for i, text in enumerate(chunks):
            cid = f"{doc}#c{i}"
            g.add_node(Node(cid, "CHUNK", "confluence", "eng", text, t_created=T))
            g.add_edge(Edge(f"po:{cid}", doc, cid, "PARENT_OF", 1.0, t_created=T))
    return g


class TestContractsF0(unittest.TestCase):
    def test_new_edge_types_are_additive(self):
        for t in ("CONTAINS", "SIMILAR_TO", "SAME_ENTITY"):
            self.assertIn(t, EDGE_TYPES)
            Edge("e", "a", "b", t, 0.5)                          # validates
        self.assertEqual(set(LINK_EDGES), {"CONTAINS", "SIMILAR_TO", "SAME_ENTITY"})
        self.assertEqual(DEPENDENCE_EDGES, ("DUPLICATES", "DERIVED_FROM", "CITES"))   # CRH behaviour unchanged

    def test_same_entity_is_not_a_propagation_path(self):
        self.assertEqual(DEFAULT_TYPE_WEIGHTS["SAME_ENTITY"], 0.0)
        g = graph()
        g.add_edge(Edge("x", "d1#c0", "d2#c0", "SAME_ENTITY", 1.0))
        self.assertNotIn("d2#c0", {e.artifact_id for e in TraceEstimator(g).estimate("ev", "d1#c0")})

    def test_phase1_graph_has_no_link_edges_until_a_linker_runs(self):
        from eval.erb_setup import build
        from eval.synthetic_corpus import make_corpus
        s = build(make_corpus(n_docs_per_service=1, n_filler_docs=4), [], ingest_time=T)
        self.assertFalse(any(e.edge_type in LINK_EDGES for e in s.graph.edges()))


class TestContainment(unittest.TestCase):
    def test_containment_is_asymmetric(self):
        self.assertGreater(containment(COPY, ORIGIN), 0.8)
        self.assertLess(containment(ORIGIN, COPY), 0.3)

    def test_index_add_query_remove(self):
        idx = ContainmentIndex()
        idx.add("o", ORIGIN)
        idx.add("x", OTHER)
        hits = idx.query(COPY)
        self.assertIn("o", hits)
        self.assertGreater(hits["o"][1], 0.8)                     # copy inside origin
        self.assertNotIn("x", hits)
        idx.remove("o")
        self.assertNotIn("o", idx.query(COPY))

    def test_batch_edges_are_cross_document_and_directed(self):
        g = graph()
        st = build_containment_edges(g, threshold=0.6, at=T)
        es = g.edges("CONTAINS")
        self.assertEqual(st.edges, len(es))
        self.assertIn(("d1#c0", "d3#c0"), {(e.src, e.dst) for e in es})   # container -> contained
        for e in es:
            self.assertNotEqual(e.src.split("#")[0], e.dst.split("#")[0])
        self.assertNotIn("d4#c0", {e.dst for e in es})              # reworded copy is NOT found by shingles

    def test_online_linking_and_estimator(self):
        g = graph()
        idx = ContainmentIndex()
        for c in ("d1#c0", "d2#c0"):
            idx.add(c, g.get_node(c).content)
        self.assertEqual(link_new_chunk(g, idx, "d3#c0", at=T), 1)
        est = ContainmentEstimator(idx, g).estimate("ev", "d1#c0")
        self.assertEqual([e.artifact_id for e in est], ["d3#c0"])
        self.assertIn("d3#c0", {e.artifact_id for e in TraceEstimator(g).estimate("ev", "d1#c0")})

    def test_sentence_anchor_finds_reworded_copy(self):
        g = graph()
        idx = ContainmentIndex.from_graph(g, k=1, weighting="idf", max_df=500, min_shingles=3)
        for i in range(30):          # idf needs a corpus: function words and generic nouns must be common
            idx.add(f"bg{i}", f"The {i} service has a target of {i} and the team is on the policy for a week {i}.")
        new = ORIGIN.replace("250 ms", "300 ms")
        focus = changed_sentence(ORIGIN, new)
        self.assertEqual(focus, "The orion-gateway service has a p99 latency target of 250 ms.")
        hits = {e.artifact_id for e in SentenceAnchorEstimator(idx, g, threshold=0.6).estimate("ev", "d1#c0",
                                                                                                focus=focus)}
        self.assertTrue({"d3#c0", "d4#c0"} <= hits)
        self.assertNotIn("d2#c0", hits)
        with self.assertRaises(ValueError):
            SentenceAnchorEstimator(ContainmentIndex(), g)


class TestEmbedLinks(unittest.TestCase):
    def test_mutual_topk_cross_document(self):
        g = graph()
        ids = ["d1#c0", "d2#c0", "d3#c0", "d4#c0"]
        M = np.array([[1, 0, 0], [0, 1, 0], [0.95, 0.31, 0], [0.9, 0, 0.44]], dtype=np.float32)
        M /= np.linalg.norm(M, axis=1, keepdims=True)
        st = build_similarity_edges(g, ids, M, threshold=0.85, k=1, mutual=True, at=T)
        pairs = {(e.src, e.dst) for e in g.edges("SIMILAR_TO")}
        self.assertEqual(st.edges, len(pairs))
        self.assertIn(("d1#c0", "d3#c0"), pairs)
        self.assertNotIn(("d1#c0", "d4#c0"), pairs)              # d4's top-1 is d1, but d1's top-1 is d3
        est = SimilarityLinkEstimator(g).estimate("ev", "d1#c0")
        self.assertEqual([e.artifact_id for e in est], ["d3#c0"])

    def test_link_report_counts_cross_document_edges(self):
        g = graph()
        rep = build_link_edges(g, containment=True, containment_threshold=0.6, at=T)
        self.assertGreaterEqual(rep.cross_document.get("CONTAINS", 0), 1)
        self.assertEqual(rep.chunks, 4)
        self.assertEqual(link_report(g).edges_by_type["CONTAINS"], rep.edges_by_type["CONTAINS"])


def f(fid, subj, attr, val, art, vt="NUMERIC", unit="ms"):
    return Fact(fid, subj, attr, f"{val} {unit}", vt, float(val), unit, "s", art, "eng", T)


class TestEntityResolution(unittest.TestCase):
    def test_normalise(self):
        self.assertEqual(normalise("Project Orion-Gateway Inc."), "orion gateway")
        self.assertEqual(normalise("the orion_gateway service"), "orion gateway")
        self.assertEqual(normalise("Project"), "project")           # never normalise to the empty string

    def test_resolves_variants_and_refuses_version_siblings(self):
        names = ["orion-gateway", "Orion Gateway", "Project Orion Gateway", "orion gatewya", "orion-gateway-v2",
                 "orion-gateway-v3", "vega-router"]
        res = EntityResolver().resolve([Mention(n, normalise(n)) for n in names])
        self.assertTrue(res.same("orion-gateway", "Project Orion Gateway"))
        self.assertTrue(res.same("orion-gateway", "orion gatewya"))
        self.assertFalse(res.same("orion-gateway-v2", "orion-gateway-v3"))
        self.assertFalse(res.same("orion-gateway", "vega-router"))

    def test_shared_title_boilerplate_does_not_merge(self):
        names = [f"{s}_operations_guide_part_1" for s in ("atlas_batch", "lyra_cache", "vega_router", "nova_billing")]
        ms = [Mention(n, normalise(n.replace("_", " ")), frozenset({"latency", "rto"})) for n in names]
        self.assertEqual(len(EntityResolver().resolve(ms).members), 4)

    def test_resolved_pairs_feed_conflict_detection(self):
        facts = [f("a", "orion-gateway", "latency", 250, "d1#c0"), f("b", "Project Orion Gateway", "latency", 300,
                                                                       "d2#c0")]
        res = EntityResolver().resolve(mentions_from_facts(facts))
        pairs = resolved_fact_pairs(facts, res)
        self.assertEqual(pairs, {("a", "b")})
        conflicts, _ = ConflictDetector().detect(facts, T, pairs=set(), context_pairs=pairs)
        self.assertEqual(len(conflicts), 1)
        g = graph()
        self.assertEqual(build_same_entity_edges(g, res, facts=facts, at=T), 1)

    def test_fit_and_pairwise_prf(self):
        a, b, c = (Mention(n, normalise(n)) for n in ("orion-gateway", "Orion Gateway svc", "vega-router"))
        r = EntityResolver().fit([(a, b), (a, c), (b, c)], [1, 0, 0])
        self.assertTrue(r.fitted)
        res = r.resolve([a, b, c])
        prf = pairwise_prf(res, {"orion-gateway": "o", "Orion Gateway svc": "o", "vega-router": "v"})
        self.assertEqual(prf["f1"], 1.0)


class TestLinkedConflictCandidates(unittest.TestCase):
    def test_linked_fact_pairs_need_link_and_attribute(self):
        g = graph()
        build_containment_edges(g, threshold=0.6, at=T)
        facts = [f("a", "orion-gateway", "latency", 250, "d1#c0"), f("b", "_untitled", "latency", 250, "d3#c0"),
                 f("c", "_untitled", "rto", 30, "d3#c0", unit="min"), f("d", "x", "latency", 1, "d2#c0")]
        self.assertEqual(linked_fact_pairs(facts, g), {("a", "b")})


class TestEvaluationScripts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from eval.erb_setup import build
        from eval.synthetic_corpus import make_corpus
        cls.s = build(make_corpus(n_docs_per_service=3, n_filler_docs=30), [], ingest_time=T)

    def test_link_eval_lifts_candidate_recall(self):
        from eval.link_eval import run_link_eval
        for style in ("verbatim", "paraphrased"):
            r = run_link_eval(self.s, 12, at=T, copy_style=style)
            m = r["metrics"]
            self.assertGreater(r["cases"], 0)
            self.assertGreaterEqual(m["recall_after"], m["recall_before"])
            self.assertGreaterEqual(m["pool_after"], m["pool_before"])
        r2 = run_link_eval(self.s, 12, at=T, copy_style="paraphrased")
        self.assertEqual(r["metrics"], r2["metrics"])                 # deterministic
        self.assertEqual(len(self.s.bm25.len), len(self.s.graph.nodes("CHUNK", retrievable_only=True)))  # cleaned up

    def test_entity_resolution_eval(self):
        from eval.entity_resolution_eval import build_alias_benchmark, run_entity_resolution_eval
        from eval.synthetic_corpus import SERVICES
        gold = build_alias_benchmark(["orion-gateway"], seed=0, sibling_share=1.0)
        self.assertNotEqual(gold["orion-gateway-v2"], gold["orion-gateway"])
        r = run_entity_resolution_eval(SERVICES, seed=0)
        self.assertEqual(r["systems"]["exact"]["recall"], 0.0)
        self.assertGreaterEqual(r["systems"]["fitted"]["f1"], r["systems"]["normalised"]["f1"])


if __name__ == "__main__":
    unittest.main()
