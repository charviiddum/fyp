"""Precision regression tests. Sentences marked REAL are verbatim from EnterpriseRAG-Bench
(arXiv:2605.05253) rows of tests/fixtures/erb_adjudication_v1.csv."""
import unittest
from datetime import datetime
from pathlib import Path

from p2_estimation.erb_lexicon import CodenameResolver, build_codename_whitelist, erb_extractor, is_generic
from eval.adjudication_benchmark import run

FIXTURE = Path(__file__).parent / "fixtures" / "erb_adjudication_v1.csv"


def typed(sentence, whitelist=frozenset({"perf-canary"}), hint="some_page"):
    ex = erb_extractor(set(whitelist))
    fs = ex.extract(sentence, artifact_id="c", source_id="confluence", domain="infra_sre", subject_hint=hint)
    return [(f.attribute, f.value) for f in fs if f.value_type != "TEXT"], ex.policy


class TestPolicyOnRealSentences(unittest.TestCase):
    def test_http_status_codes_are_not_durations(self):     # REAL row 17
        facts, _ = typed("Clear docs on rate limiting: per-token vs requests, how concurrency limits enforced, "
                         "what triggers 429s.")
        self.assertEqual(facts, [])

    def test_tens_of_gpus_is_not_seconds(self):              # REAL row 28
        facts, _ = typed("So commit numbers should be in the 10s of GPUs.")
        self.assertEqual(facts, [])

    def test_relative_change_rejected(self):                 # REAL row 1
        facts, pol = typed("Allowed if phrased as approximate ranges (e.g., ~20-30% reduction in p95 latency).")
        self.assertEqual(facts, [])

    def test_relative_change_isolated(self):
        """No conditional cue, has a normative cue ('target') — only the relative filter can reject it."""
        facts, pol = typed("The new kernel lowers the p95 latency target by 20 ms.")
        self.assertEqual(facts, [])
        self.assertEqual(pol.stats["relative"], 1)          # rejected by the relative filter specifically
        facts2, pol2 = typed("The new kernel keeps the p95 latency target at 20 ms.")
        self.assertEqual(facts2, [("latency_p95", "20 ms")])

    def test_conditional_threshold_rejected(self):           # REAL row 12
        facts, pol = typed("If customer-facing errors >30% or latency >3s for >15m: page infra on-call.")
        self.assertEqual(facts, [])
        self.assertGreaterEqual(pol.stats["conditional_clause"], 1)

    def test_observation_is_not_a_normative_fact(self):      # REAL row 2
        facts, pol = typed("Impact: ~18% error rate (502/503) for BrightChat's production routes over a 30m window.")
        self.assertEqual(facts, [])

    def test_normative_target_accepted_with_percentile(self):   # REAL row 4 (A)
        facts, pol = typed("99th-pct latency target: 450ms token-serving (was 500ms)")
        self.assertEqual(facts, [("latency_p99", "450 ms")])
        self.assertEqual([(u.old_value, u.new_value) for u in pol.updates], [("500 ms", "450 ms")])

    def test_inherently_normative_needs_no_cue(self):
        facts, _ = typed("For dedicated tenants the RTO is 60 minutes.")
        self.assertEqual(facts, [("rto", "60 minutes")])

    def test_unit_whitelist(self):
        facts, pol = typed("The latency target is 40%.")
        self.assertEqual(facts, [])
        self.assertGreaterEqual(pol.stats["unit_not_allowed"], 1)

    def test_bullets_are_separate_clauses(self):
        facts, _ = typed("SLO targets:\n- p50 latency target: 100ms\n- error budget 5 days")
        self.assertEqual(facts, [("latency_p50", "100 ms")])


class TestSubjects(unittest.TestCase):
    def test_generic_modifiers_rejected(self):
        for t in ("per-token", "customer-facing", "steady-state", "us-east-1", "one-time", "control-plane",
                  "deep-dive", "warm-pool", "h200-80", "redwood-inference"):
            self.assertTrue(is_generic(t), t)
        self.assertFalse(is_generic("perf-canary"))

    def test_whitelist_marked_and_frequent(self):
        texts = ["the **perf-canary** service", "orion-gateway handles auth", "orion-gateway is down",
                 "orion-gateway restarted", "per-token cost", "per-token pricing", "per-token again"]
        wl = build_codename_whitelist(texts, min_docs=3)
        self.assertEqual(wl, {"perf-canary", "orion-gateway"})
        self.assertEqual(CodenameResolver(wl)("the per-token cost of orion-gateway"), "orion-gateway")


class TestAdjudicationBenchmark(unittest.TestCase):
    """Replay of 100 labelled real pairs (provisional labels, 2 true / 98 false)."""

    @classmethod
    def setUpClass(cls):
        cls.new = run(FIXTURE, precision_mode=True)

    def test_false_positives_removed(self):
        self.assertLessEqual(self.new.fp_flagged, 2)

    def test_stale_runbook_true_positive_kept(self):
        self.assertGreaterEqual(self.new.tp_kept, 1)


if __name__ == "__main__":
    unittest.main()


class TestIncrement4OnRealSheets(unittest.TestCase):
    """Increment-3 corpus run: 17-row sheet + 316 stale candidates (sentences verbatim, REAL)."""

    ACCEPT = [
        "- 99th-pct latency target: 450ms token-serving (was 500ms)",
        "- Snapshots retained for 90 days (updated from 30 days per Storage lifecycle policy as of 2026-03-10).",
        "- Metadata retention: reduce from 90 days default to 30 days (customer prefers shorter)",
    ]
    REJECT = [
        "Gradual rollout: 10% of traffic -> 50% -> 100% with rollback gates at error budget rate.",
        "- Temporary mitigation: set `batching_window_ms` to the lower safe bound (e.g., 10ms -> 20ms) to allow "
        "better batching without violating prompt-level latency SLOs.",
        "- Symptoms: increased tail latency (p95 -> 2.8s from 180ms), token-level error 503 for ~2m at peak.",
        "- response P95 latency: 120ms -> 152ms (+32ms)",
        "error rate from 0.1%->2.8%",
        "- metrics: p50 latency drifted from 120ms->450ms, 5xx rate to 7.1% over 30m",
        "KV metadata count jumped ~7x in 4m. continuous-batch latency jumped from 50ms -> 750ms on some backends.",
        "Scale a single tenant's traffic from 50 RPS to 1200 RPS within 1 minute against pinned model route",
    ]

    def _updates(self, s):
        ex = erb_extractor({"perf-canary"})
        facts = ex.extract(s, artifact_id="c", source_id="confluence", domain="infra_sre", subject_hint="p")
        return ex.policy.updates, [f for f in facts if f.value_type != "TEXT"]

    def test_explicit_policy_changes_are_updates(self):
        for s in self.ACCEPT:
            ups, _ = self._updates(s)
            self.assertEqual(len(ups), 1, s)

    def test_symptoms_ladders_examples_scenarios_are_not(self):
        for s in self.REJECT:
            ups, facts = self._updates(s)
            self.assertEqual(ups, [], s)

    def test_arrow_is_not_a_comparator(self):
        from p2_estimation.erb_lexicon import erb_policy
        pol = erb_policy()
        self.assertIsNone(pol.normative_cues.search("p95 -> 2.8s"))
        self.assertIsNotNone(pol.normative_cues.search("p95 > 800ms"))

    def test_sibling_rule_on_the_17_row_sheet(self):
        """Same-object rule: keeps every true/likely pair, drops every false one."""
        import csv
        from p2_estimation.erb_lexicon import title_similarity
        with open(Path(__file__).parent / "fixtures" / "erb_adjudication_v2.csv") as fh:
            rows = list(csv.DictReader(fh))
        for r in rows:
            sibling = title_similarity(r["title_a"], r["title_b"]) >= 0.5
            if r["label"] in ("y", "unsure"):
                self.assertTrue(sibling, r["row"])
            else:
                self.assertFalse(sibling, r["row"])

    def test_clause_export(self):
        from eval.erb_setup import clause_around
        text = "Summary\nThis document describes things.\n- 99th-pct latency target: 450ms token-serving (was 500ms)\n- Queue"
        lo = text.index("450ms")
        self.assertEqual(clause_around(text, (lo, lo + 5)),
                         "- 99th-pct latency target: 450ms token-serving (was 500ms)")
