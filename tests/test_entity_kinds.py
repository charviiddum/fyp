"""Regression for the real-corpus error found by adjudication: product terms merged with document titles."""
import unittest

from eval.entity_resolution_eval import build_alias_benchmark
from p2_estimation.entity_resolver import EntityResolver, Mention, mention_kind, normalise


def M(t):
    return Mention(t, normalise(t.replace("_", " ")))


class TestEntityKinds(unittest.TestCase):
    def test_kinds(self):
        self.assertEqual(mention_kind("inference-api"), "term")
        self.assertEqual(mention_kind("pay-as-you-go"), "term")
        self.assertEqual(mention_kind("copperfield_nimbus_solutions"), "term")
        self.assertEqual(mention_kind("interactive_latency_triage_runbook_for_gpu_inference"), "title")

    def test_term_never_merges_with_a_title_about_it(self):
        ms = [M("inference-api"), M("interactive_latency_triage_runbook_for_gpu_inference"),
              M("hosted-api"), M("postmortem_hosted_api_latency_spike_and_model_fallback_activation"),
              M("circuit-breaker"), M("upgrade_rehearsal_and_failover_circuit_breaker_playbook")]
        res = EntityResolver(0.1).resolve(ms)
        self.assertEqual(res.multi_mention_entities(), {})

    def test_extension_is_not_an_alias_but_variants_are(self):
        res = EntityResolver(0.5).resolve([M("inference-api"), M("inference-runtime"), M("Orion Gateway"),
                                           M("orion_gateway service"), M("Project Orion Gateway")])
        self.assertFalse(res.same("inference-api", "inference-runtime"))
        self.assertTrue(res.same("Orion Gateway", "Project Orion Gateway"))
        self.assertTrue(res.same("Orion Gateway", "orion_gateway service"))

    def test_truncated_title_variant_still_merges(self):
        a = "unified_capacity_transition_migration_prd_slo_aligned_consumption_dedicated_migr"
        b = "unified_capacity_transition_prd_slo_aligned_consumption_and_dedicated_migration"
        res = EntityResolver(0.4).resolve([M(a), M(b), M("hosted-api")])
        self.assertTrue(res.same(a, b))

    def test_benchmark_contains_the_new_hard_negatives(self):
        gold = build_alias_benchmark([f"orion{i} gateway" for i in range(40)], seed=0)
        ents = set(gold.values())
        self.assertTrue(any(e.endswith(("-runtime", "-router", "-gateway", "-scheduler", "-exporter", "-broker",
                                        "-console", "-agent")) for e in ents))
        self.assertTrue(any(mention_kind(e) == "title" for e in ents))


if __name__ == "__main__":
    unittest.main()


def test_hard_aliases_are_positives_of_their_entity():
    import random
    from eval.entity_resolution_eval import hard_aliases
    rng = random.Random(0)
    assert any(a.startswith("small-seq") and a != "small-sequence" for a in
               (hard_aliases("small-sequence", random.Random(s))[0] for s in range(5)))
    t = "unified_capacity_transition_prd_slo_aligned_consumption_migration"
    al = hard_aliases(t, rng)
    assert al and all(a != t for a in al)
    gold = build_alias_benchmark(["small-sequence", t], seed=0, hard_alias_share=1.0)
    assert sum(1 for v in gold.values() if v == t) >= 3


def test_stratified_export_never_empty_and_weighted(tmp_path):
    import csv
    from eval.entity_resolution_eval import export_adjudication_sample
    from p2_estimation.entity_resolver import EntityResolution
    cands = {(f"a{i}", f"b{i}"): round(0.2 + 0.79 * i / 199, 4) for i in range(200)}
    res = EntityResolution({}, {}, {}, candidates=cands)          # nothing merged at the run's threshold
    n = export_adjudication_sample(res, tmp_path / "s.csv", n=70, threshold=0.8)
    rows = list(csv.DictReader(open(tmp_path / "s.csv")))
    assert n == len(rows) == 70
    assert abs(sum(float(r["weight"]) for r in rows) - 200) < 1e-6
    assert {r["merged"] for r in rows} == {"0", "1"}
