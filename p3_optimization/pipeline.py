"""
p3_optimization/pipeline.py — wires L3 (audit) and the online loop L4→L5→L6→L7 (handoff §7).

Owner: P3 (integration). Offline loop (L8 feedback) lives in eval/ and is out of
scope for this first increment.

Design additions ([DESIGN — no citation], see docs/VALIDITY_REVIEW.md §C):
  * Immutable source types (CHAT, EMAIL, TICKET): you cannot rewrite someone's
    Slack message, so UPDATE is infeasible there regardless of trust; the only
    repair is suppression. This is also the cleanest demonstration of N4.
  * The optimiser sees every quality-bearing chunk of each affected domain
    (impact 0 if untouched), so τ is measured against the domain, not only
    against the impacted subset.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from contracts.models import (LINK_EDGES, ChangeEvent, Conflict, Fact, MaintenancePlan, Resolution,
                              ResolutionDirective, SolveReport, Supersession)
from p1_data.graph_store import BiTemporalGraph, content_hash
from p1_data.memory import EpisodicLog, OscillationGuard, PrecedentStore
from p1_data.source_registry import Registry
from p2_estimation.conflict_detector import ConflictDetector
from p2_estimation.fact_extractor import FactExtractor
from p2_estimation.link_impact import CrossSourceLinker, LinkCandidate, same_value
from p3_optimization.claim_ledger import ClaimLedger, Dispute, document_of
from p3_optimization.conflict_graph import RetrievalRecord, debt_backlog, exposure, kii
from p3_optimization.impact import DEFAULT_TYPE_WEIGHTS, PPREstimator, TraceEstimator, aggregate
from p3_optimization.optimizer import (ArtifactInput, ConflictInput, OptimizerInput, QUALITY_TYPES,
                                       optimize)
from p3_optimization.priority_resolver import PolicyConfig, PriorityResolver, PriorityWeights, ResolutionPolicy
from p3_optimization.truth_discovery import CRHResult, estimate_reliability
from p3_optimization.trust_scorer import TrustModel

IMMUTABLE_SOURCE_TYPES = {"CHAT", "EMAIL", "TICKET"}
# Staleness probability for a confirmed conflict loser. Fact-level evidence (a typed
# mismatch that lost resolution) dominates structural impact scores, which are
# ranking scores, not probabilities. Calibrate on mutation-engine labels (isotonic)
# before reporting; TRACE/PPR outputs are NOT calibrated probabilities.
LOSER_STALENESS = 0.9


@dataclass
class AuditReport:
    conflicts: List[Conflict]
    supersessions: List[Supersession]
    exposure: Dict[str, float]
    kii: float
    backlog: List[Conflict]


@dataclass
class ChangeOutcome:
    event: ChangeEvent
    impacts: Dict[str, float]
    crh: CRHResult
    conflicts: List[Conflict]
    resolutions: List[Resolution]
    directives: List[ResolutionDirective]
    plans: List[MaintenancePlan]
    report: SolveReport
    new_values: Dict[str, Tuple[str, str]]
    optimizer_input: OptimizerInput
    decisions: List[Dict[str, object]] = field(default_factory=list)   # step 5: resolution records
    # Phase 2 linker (empty without one): facts read through a link, and what is left for a human, best first
    linked_facts: List[Fact] = field(default_factory=list)
    review_queue: List[LinkCandidate] = field(default_factory=list)
    contested_by: List[str] = field(default_factory=list)     # see MaintenancePipeline._contesting
    disputes: List[Dispute] = field(default_factory=list)     # claim ledger: independent sources against the edit


class MaintenancePipeline:
    def __init__(self, graph: BiTemporalGraph, registry: Registry, *,
                 extractor: Optional[FactExtractor] = None, detector: Optional[ConflictDetector] = None,
                 log: Optional[EpisodicLog] = None, precedents: Optional[PrecedentStore] = None,
                 oscillation: Optional[OscillationGuard] = None, trust_model: Optional[TrustModel] = None,
                 weights: Optional[PriorityWeights] = None, policy_cfg: Optional[PolicyConfig] = None,
                 copy_aware: bool = True, backend: Optional[str] = None,
                 linker: Optional[CrossSourceLinker] = None, ledger: Optional[ClaimLedger] = None):
        self.g, self.reg = graph, registry
        self.extractor = extractor or FactExtractor()
        self.detector = detector or ConflictDetector()
        self.log = log or EpisodicLog()
        self.prec = precedents or PrecedentStore()
        self.osc = oscillation or OscillationGuard()
        self.tm = trust_model or TrustModel()
        self.weights = weights or PriorityWeights()
        self.policy_cfg = policy_cfg or PolicyConfig()
        self.copy_aware = copy_aware
        self.backend = backend
        self.ledger = ledger          # Phase 2 claim ledger; None = copies are not told apart from confirmations
        self.linker = linker          # Phase 2 cross-source linking / learned ranking; None = Phase 1 behaviour
        self.efficacy = None          # calibrated efficacy table (eval/efficacy.json); None = priors
        self.regenerator = None       # step 9: FactGuidedRegenerator -> REBUILD offered for GENERATED artifacts

    # ─────────────────────────────── ingestion ───────────────────────────────
    def extract_all(self, t_valid_by_artifact: Optional[Mapping[str, datetime]] = None, *,
                    subject_hints: Optional[Mapping[str, str]] = None,
                    default_t_valid_to_created: bool = True) -> int:
        """default_t_valid_to_created=False for undated corpora (EnterpriseRAG-Bench): an
        unknown world time stays None (unbounded) instead of pretending ingest time is
        when the fact became true."""
        n = 0
        tv_map = t_valid_by_artifact or {}
        for node in self.g.nodes("CHUNK") + self.g.nodes("GENERATED"):
            if self.g.facts_for(node.artifact_id, as_of=None):
                continue
            tv = tv_map.get(node.artifact_id, node.t_created if default_t_valid_to_created else None)
            for f in self.extractor.extract(node.content, artifact_id=node.artifact_id, source_id=node.source_id,
                                            domain=node.domain, t_created=node.t_created, t_valid=tv,
                                            subject_hint=(subject_hints or {}).get(node.artifact_id)):
                self.g.add_fact(f)
                n += 1
        return n

    # ─────────────────────────────── L3 audit ───────────────────────────────
    def audit(self, now: datetime, retrieval_log: Sequence[RetrievalRecord]) -> AuditReport:
        facts = self.g.all_facts(as_of=None)
        conflicts, sups = self.detector.detect(facts, now)
        for s in sups:
            self.g.invalidate_fact(s.older_fact, s.t_boundary)
            self.log.append("SUPERSESSION", now, s)
        exp = exposure(conflicts, retrieval_log, retrievable=lambda a: self.g.get_node(a).retrievable)
        total_w = sum(r.weight for r in retrieval_log)
        crit = lambda c: self.reg.profile_for([c.domain_a, c.domain_b]).criticality  # noqa: E731
        k = kii(conflicts, exp, crit, total_w)
        self.log.append("AUDIT", now, {"n_conflicts": len(conflicts), "kii": k})
        return AuditReport(conflicts, sups, exp, k, debt_backlog(conflicts, exp))

    # ─────────────────────────────── online loop ───────────────────────────────
    def handle_change(self, event: ChangeEvent, new_content: str, effective: datetime, now: datetime,
                      retrieval_log: Sequence[RetrievalRecord], budget: Optional[float] = None,
                      **plan_kw) -> ChangeOutcome:
        """apply_change + plan_change. Defaults reproduce increments 1-4 exactly."""
        self.apply_change(event, new_content, effective, now)
        return self.plan_change(event, now, retrieval_log, budget, **plan_kw)

    def apply_change(self, event: ChangeEvent, new_content: str, effective: datetime, now: datetime,
                     subject_hint: Optional[str] = None) -> None:
        """L4: the authoritative change itself. Old facts of the artifact end at the effective date."""
        aid = event.source_artifact_id
        node = self.g.get_node(aid)
        self.log.append("CHANGE", now, event)
        if self.linker is not None:
            self.linker.observe(event, node.content, new_content)       # reads the pre-change text
        for f in self.g.facts_for(aid):
            self.g.invalidate_fact(f.fact_id, effective)
        self.g.update_node_content(aid, new_content, now)
        for f in self.extractor.extract(new_content, artifact_id=aid, source_id=node.source_id, domain=node.domain,
                                        t_created=now, t_valid=effective, subject_hint=subject_hint):
            fid = f"{f.fact_id}@{event.event_id}"
            if not self.g.has_fact(fid):
                self.g.add_fact(Fact(**{**f.__dict__, "fact_id": fid}))
        if self.linker is not None:
            self.linker.refresh([aid])

    def apply_detected(self, change, effective: datetime, now: datetime) -> None:
        """Apply a DetectedChange (p1_data.change_detector) of any type.
        UPDATE  as apply_change.
        CREATE  new chunk + its embedding node, EMBEDS / PARENT_OF edges, facts valid from `effective`.
        DELETE  invalidate-never-delete: the chunk's facts end at `effective`, the chunk and its embedding stop
                being retrievable; the node and its history stay in the graph."""
        from contracts.models import Edge, Node
        ev, rec = change.event, change.record
        aid = ev.source_artifact_id
        if ev.change_type == "UPDATE":
            self.apply_change(ev, rec.content, effective, now, subject_hint=rec.subject_hint)
            return
        self.log.append("CHANGE", now, ev)
        if ev.change_type == "DELETE":
            for f in self.g.facts_for(aid):
                self.g.invalidate_fact(f.fact_id, effective)
            if self.g.has_node(aid):
                self.g.set_retrievable(aid, False)
            if self.g.has_node(f"emb:{aid}"):
                self.g.set_retrievable(f"emb:{aid}", False)
            if self.linker is not None:
                self.linker.remove_chunk(aid)
            return
        if not self.g.has_node(aid):                                   # CREATE
            self.g.add_node(Node(aid, "CHUNK", rec.source_id, rec.domain, rec.content, ev.new_content_hash,
                                 t_created=now))
            self.g.add_node(Node(f"emb:{aid}", "EMBEDDING", rec.source_id, rec.domain, "", t_created=now))
            self.g.add_edge(Edge(f"em:{aid}", aid, f"emb:{aid}", "EMBEDS", 1.0, t_created=now))
            if rec.parent and self.g.has_node(rec.parent):
                self.g.add_edge(Edge(f"po:{aid}", rec.parent, aid, "PARENT_OF", 1.0, t_created=now))
        else:                                                          # re-created after a delete
            self.g.set_retrievable(aid, True)
            self.g.update_node_content(aid, rec.content, now)
        if self.linker is not None:
            self.linker.add_chunk(aid, now)
            self.linker.observe(ev, None, rec.content)
        for f in self.extractor.extract(rec.content, artifact_id=aid, source_id=rec.source_id, domain=rec.domain,
                                        t_created=now, t_valid=effective, subject_hint=rec.subject_hint):
            fid = f"{f.fact_id}@{ev.event_id}"
            if not self.g.has_fact(fid):
                self.g.add_fact(Fact(**{**f.__dict__, "fact_id": fid}))

    def plan_change(self, event: ChangeEvent, now: datetime, retrieval_log: Sequence[RetrievalRecord],
                    budget: Optional[float] = None, *, typed_only: bool = False,
                    conflict_filter: Optional[Callable[[Fact, Fact, Dict[str, float]], bool]] = None,
                    extra_estimators: Sequence = (), invalidate_superseded: bool = True,
                    conflict_scope: str = "all", fold_quality: bool = False,
                    exposure_prior: float = 0.0, quality_scope: str = "domain",
                    base_estimators: Sequence[str] = ("TRACE", "PPR"),
                    reliability_mode: str = "learned") -> ChangeOutcome:
        """L5 -> L7. With invalidate_superseded=False this is READ-ONLY on the graph, so several
        strategies can plan from one post-change state (maintenance evaluation).
          typed_only       ignore TEXT facts (no NLI model yet)
          conflict_filter  (fact_a, fact_b, impacts) -> keep?  e.g. the ERB same-object rule
          conflict_scope   'all' (audit debt too) | 'change' (conflicts touching the changed artifact)
          fold_quality     untouched chunks enter tau as constants (large corpora)
          base_estimators  which of TRACE / PPR to run (estimator-swap ablation)
          reliability_mode 'learned' (copy/time-aware CRH) | 'plain' (CRH without copy/supersession awareness,
                           flaw B1) | 'uniform' (no truth discovery: every source 0.5 — the handoff's original
                           equal-weights design; handoff §10.3 calls this the most important ablation)
        With a linker, chunks linked to the change that still state a replaced value join the conflict set, and a
        ranker's calibrated probabilities replace the aggregated impact of the chunks it scored. TRACE and PPR ignore
        link edges here, and estimator AGREEMENT stays theirs: it feeds trust, whose gate was calibrated on them.
        If an equally authoritative document still states the replaced value, the change is CONTESTED: links are not
        acted on, only queued for review, and the plan is the one made without a linker. With a claim ledger,
        enough INDEPENDENT sources of any authority that still state it hold the edit (ClaimLedger.disputes): links are
        not acted on either, and no other document is repaired for the disputed value until a person decides."""
        aid = event.source_artifact_id
        ests, names = [], []
        tw = {**DEFAULT_TYPE_WEIGHTS, **{t: 0.0 for t in LINK_EDGES}} if self.linker is not None else None
        if "TRACE" in base_estimators:
            ests += TraceEstimator(self.g, type_weights=tw).estimate(event.event_id, aid)
            names.append("TRACE")
        if "PPR" in base_estimators:
            ests += PPREstimator(self.g, type_weights=tw).estimate(event.event_id, aid)
            names.append("PPR")
        for est in extra_estimators:
            ests += est.estimate(event.event_id, aid)
            names.append(est.name)
        agg = aggregate(ests, names)
        impacts = {a: v.impact for a, v in agg.items()}
        # Relatedness evidence for the conflict filter: the STRONGEST single estimator, not the
        # confidence-weighted mean. The mean is right for staleness (agreement matters), but estimators
        # blind to a copy (TRACE/PPR without links) dragged a clear BM25 match (0.88) down to 0.22 and
        # the conflict was dropped — in INJECTED and ADVERSARIAL modes alike (increment 8).
        related: Dict[str, float] = {}
        for e in ests:
            related[e.artifact_id] = max(related.get(e.artifact_id, 0.0), e.impact_score)
        agreement = {a: v.agreement for a, v in agg.items()}
        evidence = self.linker.evidence(event.event_id) if self.linker is not None else None
        linked: List[Fact] = []
        contested: List[str] = []
        disputes: List[Dispute] = []
        if evidence is not None:
            replaced = self._replaced_facts(aid)
            linked = self.linker.stale_facts(event.event_id, replaced, self.extractor)
            if self.linker.defer_contested:
                contested = self._contesting(aid, replaced, linked)
            if self.ledger is not None:
                disputes = self._disputes(event.event_id, aid, replaced)
                contested = sorted({*contested, *(a for d in disputes for a in d.against)})
            if contested:
                linked = []
            else:
                for a, p in evidence.probabilities().items():
                    impacts[a] = p
                    related[a] = max(related.get(a, 0.0), p)
        facts = self.g.all_facts(as_of=None) + linked
        if typed_only:
            facts = [f for f in facts if f.value_type != "TEXT"]
        if conflict_scope == "change":
            # Only conflicts touching the changed artifact are kept below, and key blocking only pairs
            # facts with equal (subject, attribute) — so detecting on those keys alone is identical.
            keys = {f.key for f in self.g.facts_for(aid)}
            conflicts, sups = self.detector.detect([f for f in facts if f.key in keys], now)
        else:
            conflicts, sups = self.detector.detect(facts, now)
        if invalidate_superseded:
            for sp in sups:
                if self.g.has_fact(sp.older_fact):          # a linked fact is not in the graph
                    self.g.invalidate_fact(sp.older_fact, sp.t_boundary)
            facts = [f for f in self.g.all_facts(as_of=None) if not typed_only or f.value_type != "TEXT"] + linked
        fmap = {f.fact_id: f for f in facts}
        conflicts = [c for c in conflicts if c.fact_a in fmap and c.fact_b in fmap]
        if conflict_scope == "change":
            conflicts = [c for c in conflicts if aid in (c.artifact_a, c.artifact_b)]
        if disputes:
            # held for a person: other documents keep their statements of the disputed values. The page's own other
            # mentions are not evidence against it, so the edit still reaches them.
            held = {d.key for d in disputes}
            conflicts = [c for c in conflicts if fmap[c.fact_a].key not in held
                         or document_of(c.artifact_a) == document_of(c.artifact_b)]
        # Authority of the change (increment 8, ADVERSARIAL mode): an edit is presumptively valid only if its
        # source is at least as authoritative as every source it contradicts. Otherwise it gets none of the
        # protections that assume a trustworthy change: no forced RETAIN, and no superseded-value copy signal
        # (which would treat claims of the old, TRUE value as stale copies and pull CRH toward the edit).
        protect_change = self._change_is_authoritative(aid, conflicts, fmap,
                                                       strict=self.policy_cfg.distrust_peer_edits)
        superseded = self._superseded_values(aid) if (protect_change and reliability_mode == "learned") else {}
        if conflict_filter is not None:
            def keep(c):
                fa, fb = fmap[c.fact_a], fmap[c.fact_b]
                other = fb if fa.artifact_id == aid else fa
                if other.value.strip().lower() in superseded.get(other.key, {}):
                    return True          # states exactly the value this change replaced: same fact by construction
                return conflict_filter(fa, fb, related)
            conflicts = [c for c in conflicts if keep(c)]
        if reliability_mode == "uniform":
            from p3_optimization.truth_discovery import CRHResult
            srcs = sorted({f.source_id for f in facts})
            crh = CRHResult({x: 0.5 for x in srcs}, {x: 0.5 for x in srcs}, {}, {}, 0, True, False)
        else:
            crh = estimate_reliability(facts, graph=self.g, prior=self.reg.reliability_prior(),
                                       copy_aware=self.copy_aware and reliability_mode == "learned",
                                       superseded=superseded)
        resolver = PriorityResolver(self.reg, crh.reliability, self.weights)
        policy = ResolutionPolicy(self.reg, resolver, self.tm, crh.truths, self.prec, self.osc, self.log,
                                  self.policy_cfg, truth_support=crh.support)
        policy.changed = aid
        resolutions, directives = [], []
        new_values: Dict[str, Tuple[str, str]] = {}
        update_trust: Dict[str, float] = {}
        for c in conflicts:
            r, d = policy.resolve(c, fmap[c.fact_a], fmap[c.fact_b], now,
                                  agreement=min(agreement.get(c.artifact_a, 1.0), agreement.get(c.artifact_b, 1.0)))
            resolutions.append(r)
            if d.loser_artifact and self._immutable(d.loser_artifact) and d.policy == "AUTO_REWRITE":
                d = ResolutionDirective(d.conflict_id, "AUTO_SUPPRESS", d.winner_artifact, d.loser_artifact,
                                        forbid_update=(d.loser_artifact,), forbid_retain=(d.loser_artifact,),
                                        winning_value=d.winning_value)
            directives.append(d)
            if d.policy == "AUTO_REWRITE" and d.loser_artifact:
                loser_fact = fmap[r.loser_fact]
                new_values[d.loser_artifact] = (loser_fact.value, d.winning_value)
                update_trust[d.loser_artifact] = max(update_trust.get(d.loser_artifact, 0.0),
                                                     r.rationale["update_trust"])
        exp = exposure(conflicts, retrieval_log, retrievable=lambda a: self.g.get_node(a).retrievable)
        if exposure_prior > 0:
            # Smoothing: 'not seen in a sparse query log' is not 'never retrieved'. Prior mass is
            # proportional to both chunks' retrieval weights ([DESIGN]; sweep exposure_prior).
            for c in conflicts:
                wa = self._retrieval_weight(self.g.get_node(c.artifact_a))
                wb = self._retrieval_weight(self.g.get_node(c.artifact_b))
                exp[c.conflict_id] = exp.get(c.conflict_id, 0.0) + exposure_prior * wa * wb
        losers = {d.loser_artifact for d in directives if d.loser_artifact}
        self.last_withheld = set(policy.withheld_changes)
        self._intra_gates = dict(policy.intra_rewrites)
        if aid in policy.withheld_changes:
            # the trust-gated resolution withheld the triggering edit: it must not keep its forced RETAIN, or the
            # withholding directive is silently overridden (forced actions beat directives)
            protect_change = False
        inp = self._build_input(conflicts, directives, impacts, update_trust, exp, budget, losers, aid,
                                fold_quality=fold_quality, protect_change=protect_change)
        if quality_scope != "domain":
            inp.quality_scope = quality_scope
            inp.local_quality = frozenset({c.artifact_a for c in conflicts} | {c.artifact_b for c in conflicts})
        plans, report = optimize(inp, backend=self.backend)
        self.log.append("PLAN", now, {"event": event.event_id, "report": report,
                                      "plans": [p.__dict__ for p in plans if p.action != "RETAIN"]})
        acted = {p.artifact_id for p in plans if p.action != "RETAIN"}
        queue = [c for c in evidence.candidates if c.artifact_id not in acted] if evidence is not None else []
        return ChangeOutcome(event, impacts, crh, conflicts, resolutions, directives, plans, report,
                             new_values, inp, list(policy.decisions), linked, queue, contested, disputes)

    def commit_linked_facts(self, out: ChangeOutcome) -> int:
        """Store the linked facts of the chunks a plan acts on, so the executor can locate, invalidate and roll back
        the value. plan_change itself never writes them."""
        acted = {p.artifact_id for p in out.plans if p.action != "RETAIN"}
        new = [f for f in out.linked_facts if f.artifact_id in acted and not self.g.has_fact(f.fact_id)]
        for f in new:
            self.g.add_fact(f)
        return len(new)

    def commit_ledger(self, out: ChangeOutcome, touched: Sequence[str], now: datetime) -> int:
        """Update the claim table once the plan has been executed. plan_change itself never writes it."""
        return self.ledger.commit(touched, self._replaced_facts(out.event.source_artifact_id), out.disputes, now)

    # ─────────────────────────────── helpers ───────────────────────────────
    def _change_is_authoritative(self, aid: str, conflicts, fmap, strict: bool = False) -> bool:
        tier = lambda a: (self.reg.source(self.g.get_node(a).source_id).authority_tier  # noqa: E731
                          if self.reg.source(self.g.get_node(a).source_id) else 9)
        t = tier(aid)
        others = {c.artifact_b if c.artifact_a == aid else c.artifact_a for c in conflicts
                  if aid in (c.artifact_a, c.artifact_b)}
        return all((t < tier(o)) if strict else (t <= tier(o)) for o in others)

    def _contesting(self, aid: str, replaced: Sequence[Fact], linked: Sequence[Fact]) -> List[str]:
        """Chunks of OTHER documents, at least as authoritative as `aid`, that still state a value the change replaced.
        Each lower-tier copy loses to the change on its own, so without this check one wrong edit that a peer
        contradicts would still overwrite every correct copy the links reach."""
        def tier(f: Fact) -> int:
            src = self.reg.source(f.source_id)
            return src.authority_tier if src else 9
        doc = lambda a: a.split("#c")[0]  # noqa: E731
        t = min((tier(f) for f in replaced), default=9)
        old = {f.key: f for f in replaced if f.value_type != "TEXT"}
        return sorted({f.artifact_id for f in self.g.all_facts() + list(linked)
                       if f.key in old and same_value(f, old[f.key]) and doc(f.artifact_id) != doc(aid)
                       and tier(f) <= t and self.g.get_node(f.artifact_id).retrievable})

    def _disputes(self, event_id: str, aid: str, replaced: Sequence[Fact]) -> List[Dispute]:
        """Who else states the old value, and who the new one? The links find copies; a source that did not copy is
        worded differently, so the ledger searches for those itself."""
        keys = {f.key for f in replaced}
        current = [f for f in self.g.facts_for(aid) if f.key in keys]
        read = [f for facts in (replaced, current) for f in self.linker.stale_facts(event_id, facts, self.extractor)]
        read += [w for f in (*replaced, *current) for w in self.ledger.witnesses(f, self.linker.bm25, self.extractor)]
        return self.ledger.disputes(aid, replaced, current, self.g.all_facts() + read)

    def _replaced_facts(self, aid: str) -> List[Fact]:
        """The newest invalidated fact per key that `aid` has since restated with a different value."""
        old = {k: set(v) for k, v in self._superseded_values(aid).items()}
        out: Dict[Tuple[str, str], Fact] = {}
        for f in self.g.all_facts(include_invalid=True):
            if f.artifact_id == aid and f.t_invalid is not None and f.value.strip().lower() in old.get(f.key, ()):
                if f.key not in out or f.t_invalid >= out[f.key].t_invalid:
                    out[f.key] = f
        return [out[k] for k in sorted(out)]

    def _superseded_values(self, aid: str) -> Dict[Tuple[str, str], Dict[str, str]]:
        """{key: {old value: aid}} for facts of `aid` that were invalidated and replaced by a
        different value for the same key."""
        current = {f.key: f.value.strip().lower() for f in self.g.facts_for(aid)}
        out: Dict[Tuple[str, str], Dict[str, str]] = {}
        for f in self.g.all_facts(include_invalid=True):
            if f.artifact_id == aid and f.t_invalid is not None and f.key in current:
                v = f.value.strip().lower()
                if v != current[f.key]:
                    out.setdefault(f.key, {})[v] = aid
        return out

    def _immutable(self, artifact_id: str) -> bool:
        src = self.reg.source(self.g.get_node(artifact_id).source_id)
        return bool(src and src.type in IMMUTABLE_SOURCE_TYPES)

    def _build_input(self, conflicts, directives, impacts, update_trust, exp, budget,
                     losers=frozenset(), changed: Optional[str] = None, fold_quality: bool = False,
                     min_impact: float = 0.05, protect_change: bool = True) -> OptimizerInput:
        touched = set(impacts) | {c.artifact_a for c in conflicts} | {c.artifact_b for c in conflicts}
        if changed:
            touched.add(changed)
        domains = {self.g.get_node(a).domain for a in touched if self.g.has_node(a)}
        in_conflict = {c.artifact_a for c in conflicts} | {c.artifact_b for c in conflicts}
        if fold_quality:                        # drop negligible impacts; they are folded below
            touched = {a for a in touched if impacts.get(a, 0.0) >= min_impact or a == changed or a in in_conflict}
        chosen = set(touched)
        fixed: Dict[str, List[float]] = {}
        for n in self.g.nodes(retrievable_only=True):
            if n.domain in domains and n.artifact_type in QUALITY_TYPES:
                if fold_quality and n.artifact_id not in touched:
                    w = self._retrieval_weight(n)
                    acc = fixed.setdefault(n.domain, [0.0, 0.0])
                    acc[0] += w
                    acc[1] += w * 1.0                # untouched + retained => expected quality 1
                else:
                    chosen.add(n.artifact_id)
        embeds = [(e.src, e.dst) for e in self.g.edges("EMBEDS")]
        for chk, emb in embeds:
            if chk in chosen:
                chosen.add(emb)
        arts = []
        for a in sorted(chosen):
            n = self.g.get_node(a)
            if n.artifact_type not in ("CHUNK", "GENERATED", "EMBEDDING"):
                continue                      # DOCUMENT/SOURCE are containers, not retrieved content
            imp = 0.0 if (a == changed and protect_change) else impacts.get(a, 0.0)
            if a in losers and (a != changed or not protect_change):   # a trusted change is the FRESH value
                imp = max(imp, LOSER_STALENESS)
            if n.artifact_type == "EMBEDDING":
                chk = next((c for c, e in embeds if e == a), None)
                if chk:
                    imp = max(imp, impacts.get(chk, 0.0) if chk != changed else 0.0)
                if chk in losers:
                    imp = max(imp, LOSER_STALENESS)
            weight = self._retrieval_weight(n)
            arts.append(ArtifactInput(a, n.artifact_type, n.domain, round(min(1.0, imp), 6), weight,
                                      None if self._immutable(a) else update_trust.get(a)))
        cins = []
        for c in conflicts:
            d_c = next((d for d in directives if d.conflict_id == c.conflict_id), None)
            loser = d_c.loser_artifact if d_c else None
            if loser is None and d_c is not None and len(d_c.forbid_retain) == 1:
                # An escalation that withholds ONE side (authority dominance) is resolved by acting on that side.
                # Targeting both made gamma push to suppress the system of record while the local tau kept it
                # (jointly infeasible: GREEDY in 58/60 corpus ADVERSARIAL_LOW cases, increment 9).
                loser = d_c.forbid_retain[0]
            dom = max([c.domain_a, c.domain_b], key=lambda d: (self.reg.profile(d).gamma, d))
            cins.append(ConflictInput(c.conflict_id, c.artifact_a, c.artifact_b, loser, exp.get(c.conflict_id, 0.0), dom))
        ds = {a.domain for a in arts}
        forced = {}
        restricted: Dict[str, Tuple[str, ...]] = {}
        if changed and protect_change:
            forced[changed] = "RETAIN"                      # already rewritten by the change itself
            for c, e in embeds:
                if c == changed and e in chosen:
                    forced[e] = "RE_EMBED"                  # closure for the triggering change
        elif changed:
            # Untrusted edit: keep it (RETAIN), suppress it pending review (INVALIDATE), or revert it (UPDATE,
            # only if it LOST a confident resolution). Its vector must be refreshed or removed either way.
            for c, e in embeds:
                if c == changed and e in chosen:
                    restricted[e] = ("RE_EMBED", "INVALIDATE")
        return OptimizerInput(
            restricted=restricted, allow_rebuild_generated=self.regenerator is not None,
            gate_overrides=dict(getattr(self, "_intra_gates", {})),
            fixed_quality={d: (v[0], v[1]) for d, v in fixed.items()},
            forced=forced, artifacts=arts, conflicts=cins, embeds=[(c, e) for c, e in embeds if c in chosen and e in chosen],
            directives=directives, tau={d: self.reg.profile(d).tau for d in ds},
            gamma={d: self.reg.profile(d).gamma for d in ds}, cost=self.reg.cost,
            theta_low=(0.0 if self.policy_cfg.ignore_trust_gate else
                       self.policy_cfg.trust_threshold if self.policy_cfg.trust_threshold is not None
                       else self.policy_cfg.trust_low),
            theta_high=self.policy_cfg.theta_high_impact, budget=budget,
            **({"efficacy": self.efficacy} if self.efficacy else {}))

    def _retrieval_weight(self, n) -> float:
        src = self.reg.source(n.source_id)
        return src.criticality if src else 0.5
