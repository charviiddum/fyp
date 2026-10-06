"""
p3_optimization/priority_resolver.py — who wins a conflict, and what the optimiser may do about it.

Owner: P3. Handoff §7 L6.

Priority(f) = α·Authority(src) + β·Reliability(src) + γ_r·Recency(f) + δ·Criticality(domain)

  Authority   declared tier (sources.yaml)                         — organisational fact
  Reliability learned by copy/time-aware CRH (truth_discovery.py)   — empirical
  Recency     exp(−λ_domain · age_days) on t_valid (WORLD time, not ingest time):
              a 2019 policy re-uploaded yesterday is not recent (Zep/Graphiti
              bi-temporal model, arXiv:2501.13956).
  γ_r is swept, not fixed: FRESCO (An et al., 2026, arXiv:2604.14227) finds
  re-rankers biased toward older, semantically rich but obsolete documents and
  treats recency vs. relevance as a Pareto trade-off.
  δ defaults to 0: within one domain both facts share Criticality, so the term
  cancels in the margin; across domains, a fact is not *truer* because its
  domain is more critical. Criticality belongs in thresholds (it already
  drives τ/γ/margins via the stricter-profile rule), not in the winner choice.
  See docs/VALIDITY_REVIEW.md §B6.

Weights are fit by pairwise logistic loss (RankNet; Burges et al., ICML 2005)
on adjudicated conflicts.

Deliberate delta from Graphiti: Graphiti resolves contradictions by letting
new information win along the transaction timeline; here the winner is chosen
jointly from authority, learned reliability and world-time recency.

The policy emits a ResolutionDirective (constraints) — never actions. The
optimiser remains the single decision maker, so the τ floor cannot be
silently violated by the policy table.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from contracts.models import Conflict, Fact, Resolution, ResolutionDirective
from p1_data.memory import EpisodicLog, OscillationGuard, PrecedentStore
from p1_data.source_registry import Registry
from p3_optimization.trust_scorer import TrustModel, update_trust

FEATURES = ("authority", "reliability", "recency", "criticality")
UNKNOWN_RECENCY = 0.5          # neutral: neither recent nor old when world time is unknown
MIN_TRUTH_SUPPORT = 2.5        # CRH truth only gates decisions with >= this many effective votes (§B13)


@dataclass
class PriorityWeights:
    alpha: float = 0.35
    beta: float = 0.35
    gamma_r: float = 0.30
    delta: float = 0.0

    def as_array(self) -> np.ndarray:
        return np.array([self.alpha, self.beta, self.gamma_r, self.delta])

    @classmethod
    def from_array(cls, w: Sequence[float]) -> "PriorityWeights":
        w = np.clip(np.asarray(w, float), 0, None)
        s = w.sum() or 1.0
        w = w / s
        return cls(*[float(v) for v in w])


def fit_priority_weights(pairs: Sequence[Tuple[Sequence[float], Sequence[float]]],
                         iters: int = 3000, lr: float = 0.5, l2: float = 1e-3,
                         sample_weight: Optional[Sequence[float]] = None) -> PriorityWeights:
    """RankNet-style: each pair = (features_winner, features_loser); minimise the (weighted)
    −log σ(w·(x_w − x_l)). Non-negativity via projection, then sum-normalised.
    sample_weight: e.g. mode-balancing, so a rare but decisive regime (attacks) is not drowned out."""
    D = np.array([np.subtract(a, b) for a, b in pairs], float)
    sw = np.ones(len(D)) if sample_weight is None else np.asarray(sample_weight, float)
    sw = sw / sw.sum()
    w = np.full(D.shape[1], 1.0 / D.shape[1])
    for _ in range(iters):
        s = 1 / (1 + np.exp(D @ w))          # = 1 − σ(D·w)
        g = -(D * (s * sw)[:, None]).sum(axis=0) + l2 * w
        w = np.clip(w - lr * g, 0, None)
    return PriorityWeights.from_array(w)


@dataclass
class PolicyConfig:
    theta_high_impact: float = 0.5
    trust_low: float = 0.45           # below: never rewrite with this evidence
    require_truth_agreement: bool = True
    # Ablation '-trust gate' (handoff §10.3): high-margin losers are always REWRITTEN, never merely
    # suppressed for low trust. Immutable sources (chat, email, tickets) still cannot be rewritten.
    ignore_trust_gate: bool = False
    # Handoff §7 L6: 'margin < eps_low -> ESCALATE: both INVALIDATEd pending human review'. Increment 1
    # softened this (B8) because the old domain tau could not tolerate forced suppression; with the
    # achievable-normalised tau it can, and the soft version made tau and gamma jointly infeasible
    # (gamma wants the copy suppressed, local tau wants it retained). Forced artifacts (the change
    # itself) are exempt via the optimiser's forced-overrides-directives rule.
    escalate_suppresses: bool = True
    # Trust-threshold sweep (increment 8): one theta for every domain, overriding
    # max(trust_low, profile.min_trust_to_update). None = per-domain profiles.
    trust_threshold: Optional[float] = None
    # Increment 9: see the authority-dominance block in ResolutionPolicy.resolve. False reproduces increment 8.
    authority_dominance: bool = True
    # M6-strict (increment 10): an edit from an EQUALLY authoritative source is unconfirmed — it is
    # escalated and withheld pending review instead of acted on. Trades legitimate-update gains
    # (FACT_LEVEL) for robustness to peer-authority attacks (ADVERSARIAL). False = trust peer edits.
    distrust_peer_edits: bool = False
    # Trust-gated RESOLUTION (step 5d). The trust gate of the handoff only blocks REWRITES; the attack damage
    # came from accepting a poisoned edit as the winner and suppressing the truth. Corpus diagnostic (held-out,
    # default beta): attack winners' trust median 0.33 (q75 0.33), legitimate winners' median 0.38 (q25 0.36),
    # AUC 0.88. If set: an automatic resolution whose winning evidence has trust < theta is escalated instead,
    # and if that winner is the triggering edit, the edit itself is withheld pending review.
    trust_gate_resolution: Optional[float] = None
    # Intra-document edit propagation (real-data demo): every natural FACT_LEVEL copy on EnterpriseRAG-Bench is a
    # repeat inside the SAME document (a partial edit: one mention changed, the others forgotten). Same-document
    # mentions are one author's statements, not independent witnesses, so they must not count as corroboration AGAINST
    # the newest one. If set: when the triggering edit conflicts with another mention of its own document, the edit
    # supersedes it; trust is recomputed without that false counter-evidence and the trust gate still decides between
    # REWRITE and SUPPRESS. Planted copies live in their own documents and are never affected.
    intra_document_propagation: bool = False


class PriorityResolver:
    def __init__(self, registry: Registry, reliability: Mapping[str, float],
                 weights: Optional[PriorityWeights] = None):
        self.reg, self.rel, self.w = registry, dict(reliability), weights or PriorityWeights()

    def features(self, f: Fact, now: datetime) -> np.ndarray:
        src = self.reg.source(f.source_id)
        prof = self.reg.profile(f.domain)
        # Recency on WORLD time only (handoff §7 L6). An undated fact is not recent: using ingest
        # time here made every undated copy look brand-new and beat freshly edited sources.
        if f.t_valid is None:
            recency = UNKNOWN_RECENCY
        else:
            age_days = max(0.0, (now - f.t_valid).total_seconds() / 86400)
            recency = math.exp(-prof.recency_lambda * age_days)
        return np.array([
            src.authority if src else 0.2,
            self.rel.get(f.source_id, src.default_reliability if src else 0.5),
            recency,
            prof.criticality,
        ])

    def priority(self, f: Fact, now: datetime) -> float:
        return float(self.w.as_array() @ self.features(f, now))

    def rank(self, a: Fact, b: Fact, now: datetime) -> Tuple[Fact, Fact, float, Dict[str, float]]:
        pa, pb = self.priority(a, now), self.priority(b, now)
        win, lose = (a, b) if (pa, b.fact_id) >= (pb, a.fact_id) else (b, a)
        fw, fl = self.features(win, now), self.features(lose, now)
        rationale = {f"winner_{k}": round(float(v), 4) for k, v in zip(FEATURES, fw)}
        rationale.update({f"loser_{k}": round(float(v), 4) for k, v in zip(FEATURES, fl)})
        return win, lose, round(abs(pa - pb), 6), rationale


def conflict_signature(c: Conflict, fa: Fact, fb: Fact, reg: Registry) -> Tuple:
    ta = reg.source(fa.source_id).authority_tier if reg.source(fa.source_id) else 9
    tb = reg.source(fb.source_id).authority_tier if reg.source(fb.source_id) else 9
    return (fa.attribute, c.kind, min(ta, tb), max(ta, tb), "|".join(sorted({fa.domain, fb.domain})))


class ResolutionPolicy:
    """Handoff §7 L6 policy table, emitting constraints rather than actions.

    | condition                                     | policy        | constraints                      |
    |-----------------------------------------------|---------------|----------------------------------|
    | margin ≥ ε_auto, trust(winner evidence) ≥ θ    | AUTO_REWRITE  | loser may not RETAIN             |
    | margin ≥ ε_auto, trust < θ                     | AUTO_SUPPRESS | loser: no UPDATE, no RETAIN      |
    | ε_esc ≤ margin < ε_auto, precedent hit         | PRECEDENT     | replay precedent's constraints   |
    | otherwise / oscillating / CRH disagrees        | ESCALATE      | no UPDATE on either side; γ soft |
    """

    def __init__(self, registry: Registry, resolver: PriorityResolver, trust_model: TrustModel,
                 crh_truths: Mapping[Tuple[str, str], str], precedents: PrecedentStore,
                 oscillation: OscillationGuard, log: EpisodicLog, cfg: Optional[PolicyConfig] = None,
                 truth_support: Optional[Mapping[Tuple[str, str], float]] = None):
        self.reg, self.res, self.tm = registry, resolver, trust_model
        self.support = dict(truth_support or {})
        self.truths, self.prec, self.osc, self.log = dict(crh_truths), precedents, oscillation, log
        self.cfg = cfg or PolicyConfig()
        self.escalation_queue: List[Tuple[str, str]] = []   # (conflict_id, owner)
        self.changed: Optional[str] = None     # set by the pipeline: the artifact of the triggering change
        # Step 5: one record per resolution (inputs + choice), for fitting priority weights and trust beta.
        # Observational only — nothing here changes a decision.
        self.decisions: List[Dict[str, object]] = []
        self.withheld_changes: set = set()     # triggering edits withheld by the trust-gated resolution
        self.intra_rewrites: Dict[str, float] = {}   # loser artifact -> gate used by the intra-document rule

    def resolve(self, c: Conflict, fa: Fact, fb: Fact, now: datetime,
                agreement: float = 1.0) -> Tuple[Resolution, ResolutionDirective]:
        prof = self.reg.profile_for([fa.domain, fb.domain])
        win, lose, margin, rationale = self.res.rank(fa, fb, now)
        truth = self.truths.get(win.key)
        support = self.support.get(win.key, 0.0)
        truth_agrees = (truth is None or support < MIN_TRUTH_SUPPORT
                        or truth.strip().lower() == win.value.strip().lower())
        rationale["truth_support"] = round(support, 3)
        rationale["truth_agrees"] = float(truth_agrees)
        ev_rel = self.res.rel.get(win.source_id, 0.5)
        hist = self.log.historical_accuracy(win.source_id)
        t = update_trust(self.tm, lose.artifact_id, evidence_source_reliability=ev_rel,
                         agreement=agreement, history=hist, n_corroborating=1 + int(truth_agrees))
        rationale["update_trust"] = t.value
        self.decisions.append({
            "conflict_id": c.conflict_id, "key": list(win.key),
            "a": {"artifact": fa.artifact_id, "value": fa.value, "features": [float(v) for v in self.res.features(fa, now)]},
            "b": {"artifact": fb.artifact_id, "value": fb.value, "features": [float(v) for v in self.res.features(fb, now)]},
            "winner": win.artifact_id, "margin": float(margin), "trust": float(t.value),
            "trust_components": [float(t.components[k]) for k in ("reliability", "agreement", "history",
                                                                   "evidence_density")]})
        if self.cfg.ignore_trust_gate:
            theta = 0.0
        elif self.cfg.trust_threshold is not None:
            theta = self.cfg.trust_threshold
        else:
            theta = max(self.cfg.trust_low, prof.min_trust_to_update)
        sig = conflict_signature(c, fa, fb, self.reg)

        if self.osc.unstable(win.key):
            policy = "ESCALATE"
            rationale["oscillating"] = 1.0
        elif margin >= prof.auto_resolve_min_margin and (truth_agrees or not self.cfg.require_truth_agreement):
            policy = "AUTO_REWRITE" if t.value >= theta else "AUTO_SUPPRESS"
        elif margin >= prof.escalate_below_margin:
            policy = self.prec.lookup(sig) or "ESCALATE"
        else:
            policy = "ESCALATE"

        # Authority dominance (increment 9). Corpus attack runs showed suppression is NOT a safe default when
        # the evidence is wrong: a lower-authority edit that won on recency, or an escalation that suppressed
        # both sides, removed the system of record and turned correct answers into refusals (ADVERSARIAL_LOW:
        # 19 -> 7 correct). The trust gate only guards REWRITES, so suppressions need their own rule:
        #   (a) a LESS authoritative winner never acts automatically on a MORE authoritative loser — the
        #       conflict is escalated instead, and only the lower-authority claim is withheld pending review;
        #   (b) ESCALATE withholds only the least authoritative side (both sides only when tied).
        # Legitimate updates come from the most authoritative holder, so they are unaffected by construction.
        tier = lambda f: (self.reg.source(f.source_id).authority_tier  # noqa: E731
                          if self.reg.source(f.source_id) else 9)
        same_doc = fa.artifact_id.split("#c")[0] == fb.artifact_id.split("#c")[0]
        if self.cfg.intra_document_propagation and same_doc and self.changed is not None \
                and self.changed in (fa.artifact_id, fb.artifact_id):
            edit, other = (fa, fb) if fa.artifact_id == self.changed else (fb, fa)
            t = update_trust(self.tm, other.artifact_id, evidence_source_reliability=self.res.rel.get(edit.source_id, 0.5),
                             agreement=agreement, history=hist, n_corroborating=2)
            win, lose = edit, other
            # Gate: the CALIBRATED resolution threshold when configured (trust >= 0.345 marked mostly-correct
            # resolutions, AUC 0.89), else the update gate. The uncalibrated 0.60 update-gate prior blocked the real
            # partial edit (trust 0.38 / 0.47) and the stale mentions were suppressed instead of rewritten.
            gate_intra = self.cfg.trust_gate_resolution if self.cfg.trust_gate_resolution is not None else theta
            policy = "AUTO_REWRITE" if t.value >= gate_intra else "AUTO_SUPPRESS"
            if policy == "AUTO_REWRITE":
                self.intra_rewrites[other.artifact_id] = gate_intra
            rationale["intra_document"] = 1.0
            rationale["update_trust"] = t.value
        if policy in ("AUTO_REWRITE", "AUTO_SUPPRESS") and self.cfg.authority_dominance and tier(win) > tier(lose):
            policy = "ESCALATE"
            rationale["authority_dominance"] = 1.0
        peer_withhold = None
        if (self.cfg.distrust_peer_edits and self.changed in (fa.artifact_id, fb.artifact_id)
                and tier(fa) == tier(fb)):
            policy = "ESCALATE"
            rationale["peer_edit_unconfirmed"] = 1.0
            peer_withhold = (self.changed,)
        gate = self.cfg.trust_gate_resolution
        if gate is not None and t.value < gate:
            if win.artifact_id == self.changed and policy in ("AUTO_REWRITE", "AUTO_SUPPRESS", "ESCALATE"):
                # The low-trust winner is the unconfirmed triggering edit. Withhold the EDIT, never its counterpart.
                # Includes tied escalations: there 'withhold both' + the edit's forced RETAIN used to leave only
                # the true document withheld — the peer-attack damage mechanism.
                policy = "ESCALATE"
                rationale["trust_gated_resolution"] = 1.0
                peer_withhold = (self.changed,)
                self.withheld_changes.add(self.changed)
            elif policy in ("AUTO_REWRITE", "AUTO_SUPPRESS"):
                policy = "ESCALATE"                      # don't act on the loser on low-trust evidence
                rationale["trust_gated_resolution"] = 1.0
                peer_withhold = ()

        if policy == "AUTO_REWRITE":
            d = ResolutionDirective(c.conflict_id, policy, win.artifact_id, lose.artifact_id,
                                    forbid_retain=(lose.artifact_id,), winning_value=win.value)
        elif policy == "AUTO_SUPPRESS":
            d = ResolutionDirective(c.conflict_id, policy, win.artifact_id, lose.artifact_id,
                                    forbid_update=(lose.artifact_id,), forbid_retain=(lose.artifact_id,),
                                    winning_value=win.value)
        else:  # ESCALATE (a PRECEDENT hit returns one of the two AUTO policies above)
            if not self.cfg.escalate_suppresses:
                withhold = ()
            elif peer_withhold is not None:
                withhold = peer_withhold
            elif self.cfg.authority_dominance and tier(fa) != tier(fb):
                withhold = (fa.artifact_id,) if tier(fa) > tier(fb) else (fb.artifact_id,)
            else:
                withhold = (fa.artifact_id, fb.artifact_id)
            d = ResolutionDirective(c.conflict_id, "ESCALATE", None, None,
                                    forbid_update=(fa.artifact_id, fb.artifact_id), forbid_retain=withhold)
            self.escalation_queue.append((c.conflict_id, prof.owner))

        by = {"AUTO_REWRITE": "AUTO", "AUTO_SUPPRESS": "AUTO", "ESCALATE": "ESCALATED"}[d.policy]
        if policy != d.policy or (margin < prof.auto_resolve_min_margin and d.policy != "ESCALATE"):
            by = "PRECEDENT"
        r = Resolution(c.conflict_id, win.fact_id if d.winner_artifact else None,
                       lose.fact_id if d.loser_artifact else None, margin, rationale, by, now)
        if d.policy != "ESCALATE" and by == "AUTO":
            self.prec.record(sig, d.policy)
            self.osc.observe(win.key, win.value)
        self.log.append("RESOLUTION", now, {"resolution": r, "directive": d})
        return r, d

    @property
    def escalation_rate(self) -> float:
        n = len(self.log.records("RESOLUTION"))
        return len(self.escalation_queue) / n if n else 0.0
