"""Increment 7: efficacy-weighted consistency, conflict-local achievable-normalised tau, honest status."""
import copy
import unittest

from contracts.models import ResolutionDirective
from p3_optimization.conflict_graph import DEFAULT_EFFICACY
from p3_optimization.optimizer import (ArtifactInput, ConflictInput, OptimizerInput, _solve_highs, build_model,
                                       optimize, resolution_credit)

COST = {"UPDATE": 3.0, "RE_EMBED": 0.5, "INVALIDATE": 1.0, "RETAIN": 0.0, "REBUILD": 15.0}
MEASURED = {t: dict(r) for t, r in DEFAULT_EFFICACY.items()}
MEASURED["CHUNK"].update({"UPDATE": 0.77, "INVALIDATE": 0.34})      # increment-6 corpus measurement


def scenario(tau=0.9, scope="conflicts", weighted=True, fixed_mass=0.0):
    arts = [ArtifactInput("chg", "CHUNK", "d", 0.0, 1.0, None),
            ArtifactInput("faq", "CHUNK", "d", 0.9, 1.0, 0.8),          # rewritable loser (trust 0.8)
            ArtifactInput("chat", "CHUNK", "d", 0.9, 1.0, None),        # immutable loser
            ArtifactInput("emb:chg", "EMBEDDING", "d", 0.0, 1.0, None),
            ArtifactInput("emb:faq", "EMBEDDING", "d", 0.9, 1.0, None),
            ArtifactInput("emb:chat", "EMBEDDING", "d", 0.9, 1.0, None)]
    dirs = [ResolutionDirective("c1", "AUTO_REWRITE", "chg", "faq", forbid_retain=("faq",), winning_value="190 ms"),
            ResolutionDirective("c2", "AUTO_SUPPRESS", "chg", "chat", forbid_update=("chat",), forbid_retain=("chat",))]
    confs = [ConflictInput("c1", "chg", "faq", "faq", 0.01, "d"), ConflictInput("c2", "chg", "chat", "chat", 0.01, "d")]
    return OptimizerInput(artifacts=arts, conflicts=confs, directives=dirs, tau={"d": tau}, gamma={"d": 0.0},
                          embeds=[("chg", "emb:chg"), ("faq", "emb:faq"), ("chat", "emb:chat")],
                          cost=lambda t, k: COST[k], efficacy=MEASURED,
                          forced={"chg": "RETAIN", "emb:chg": "RE_EMBED"},
                          fixed_quality={"d": (fixed_mass, fixed_mass)} if fixed_mass else {},
                          quality_scope=scope, local_quality=frozenset({"chg", "faq", "chat"}),
                          efficacy_weighted_resolution=weighted)


def acts(inp):
    plans, rep = optimize(inp)
    return {p.artifact_id: p.action for p in plans}, rep


class TestQualityScope(unittest.TestCase):
    def test_domain_scope_reproduces_suppression_only(self):
        """The increment-6 pathology: a diluted domain floor never binds -> cheapest action."""
        a, rep = acts(scenario(scope="domain", weighted=False, fixed_mass=3000.0))
        self.assertEqual((a["faq"], a["chat"]), ("INVALIDATE", "INVALIDATE"))

    def test_conflict_scope_forces_update_when_tau_high(self):
        a, rep = acts(scenario(tau=0.9))
        self.assertEqual(a["faq"], "UPDATE")
        self.assertEqual(a["emb:faq"], "RE_EMBED")               # closure
        self.assertEqual(a["chat"], "INVALIDATE")                # immutable: best achievable is suppression
        self.assertEqual(rep.status, "OPTIMAL")                  # no infeasibility from the chat copy

    def test_tau_crossover_near_0_77(self):
        """Local set = changed chunk (1.0) + faq + immutable chat (best 0.306, both sides).
        UPDATE required iff tau > (1 + 0.306 + 0.306) / (1 + 0.793 + 0.306) = 1.612 / 2.099 = 0.768."""
        self.assertEqual(acts(scenario(tau=0.75))[0]["faq"], "INVALIDATE")
        self.assertEqual(acts(scenario(tau=0.79))[0]["faq"], "UPDATE")


class TestEfficacyWeightedResolution(unittest.TestCase):
    def test_credit(self):
        inp = scenario()
        self.assertAlmostEqual(resolution_credit(inp, "CHUNK", "UPDATE"), 0.77)
        self.assertAlmostEqual(resolution_credit(inp, "CHUNK", "INVALIDATE"), 0.34)
        self.assertEqual(resolution_credit(scenario(weighted=False), "CHUNK", "INVALIDATE"), 1.0)

    def test_slack_is_unresolved_fraction(self):
        m, x, s = build_model(scenario(tau=0.0))
        sol, st = _solve_highs(m, 5)
        self.assertEqual(st, "OPTIMAL")
        # chat can only be suppressed: 1 - 0.34 = 0.66 of that conflict stays unresolved
        self.assertAlmostEqual(float(sol[s["c2"]]), 0.66, places=6)

    def test_high_exposure_buys_update_even_with_low_tau(self):
        inp = scenario(tau=0.0)
        inp.conflicts = [ConflictInput("c1", "chg", "faq", "faq", 1.0, "d"), inp.conflicts[1]]
        self.assertEqual(acts(inp)[0]["faq"], "UPDATE")          # lam*e*(0.77-0.34)=21.5 > cost gap 2.0


class TestHonestStatus(unittest.TestCase):
    def test_status_values(self):
        _, rep = optimize(scenario())
        self.assertIn(rep.status, ("OPTIMAL", "FEASIBLE", "RELAXED", "GREEDY"))
        self.assertFalse(rep.backend.endswith("time_limit") and rep.status == "OPTIMAL")


if __name__ == "__main__":
    unittest.main()
