"""
eval/maintenance_eval.py — do maintenance strategies keep answers correct, and at what cost?

For each mutation case (mutation engine, FACT_LEVEL or INJECTED gold):
  1. copy the graph; apply the authoritative change (always re-indexed — every system does that);
  2. plan once (read-only) with the full pipeline: impact (TRACE + PPR + BM25), conflicts
     scoped to the change + ERB same-object rule, copy/time-aware CRH, trust, resolution,
     optimiser with folded quality;
  3. for each strategy: apply its actions to an EvalView (content vs index state), answer
     the probe, score it, revert.

Strategies (handoff §8.3):
  M0  no maintenance
  M2  periodic batch reindex every `batch_period` changes (cost amortised); like M1, repairs no content
  M3  append-only merge (LightRAG-style, Guo et al., 2024, arXiv:2410.05779): the new version is indexed but
      the OLD version is never removed, so both stay retrievable
  M1  full reindex: re-embed every chunk. Content is unchanged, so answers equal M0 — the
      point being measured is that rebuilding an index does not repair stale content.
  M5  threshold rule on impact (UPDATE >= 0.8, INVALIDATE >= 0.4), physically feasible only
  M6  this system (trust-gated CP-SAT/HiGHS plan)
  M7  query-time conflict filter only (no store change)
  M8  M6 + M7
Not yet: M2 periodic batch, M3 append-only (LightRAG-style), M4 selective re-cluster
(EraRAG-style, needs its LSH partitioning adapted to modifications — VALIDITY_REVIEW §B12).

Reported per strategy, on ALL cases and on EXPOSED cases (a stale copy is in the M0 top-k,
i.e. maintenance can matter at all): label counts, mean CRAG score with 95 % bootstrap CI,
mean maintenance cost (registry cost units).
"""
from __future__ import annotations

import copy
import random
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from p1_data.executor import replace_value, rewrite_by_fact
from p1_data.memory import EpisodicLog
from p1_data.mutation_engine import MutationEngine
from p2_estimation.erb_lexicon import erb_extractor, normalise_title
from p3_optimization.optimizer import threshold_plan
from p3_optimization.pipeline import MaintenancePipeline
from serving.bm25 import BM25Estimator
from serving.readers import ExtractiveReader
from serving.view import EvalView
from eval.erb_setup import doc_of, same_object
from eval.probes import context_values, CRAG, LABELS, make_probe, score

STRATEGIES = ("M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8")
# Ablation matrix (handoff §10.3) + the peer-edit operating point. name -> strategy label
ABLATIONS = {
    "strict": "M6-strict",          # distrust equal-authority edits (peer-attack robustness vs update gains)
    "uniform_rel": "M6-unirel",     # -learned reliability: every source 0.5, no truth discovery
    "plain_crh": "M6-plainCRH",     # CRH without copy / supersession awareness (flaw B1)
    "no_memory": "M6-nomem",        # -precedent memory: fresh memory per change
    "no_closure": "M6-noclose",     # -RE_EMBED closure
    "no_gamma": "M6-nogamma",       # -conflict constraint
    "est_trace": "M6-est:TRACE", "est_ppr": "M6-est:PPR", "est_bm25": "M6-est:BM25", "est_semantic": "M6-est:SEM",
    "est_coret": "M6-est:CORET",
    "intra_doc": "M6-ID",           # + intra-document edit propagation
    "intra_doc_tr": "M6-TR-ID",     # final system (trust-gated resolution, theta 0.345) + intra-document propagation
}
FILTERING = {"M7", "M8"}


@dataclass
class CaseRecord:
    case_id: str
    mode: str
    strategy: str
    label: str
    crag: int
    cost: float
    exposed: bool
    source_in_topk: bool
    n_actions: int
    answer: Optional[str] = None
    n_conflicts: int = 0
    policies: str = ""
    solve_status: str = ""
    n_injected_with_facts: int = 0
    actions: str = ""
    case_seconds: float = 0.0
    ctx_mixed: bool = False          # top-k holds BOTH the stale and the current value (contradiction in context)
    ctx_has_stale: bool = False
    ctx_distinct_values: int = 0


def make_conflict_filter(setup) -> Callable:
    """Same-object rule (siblings or shared marked entity), OR same subject with impact evidence:
    impact estimation is itself evidence that two chunks concern the same thing."""
    def cf(fa, fb, impacts) -> bool:
        if same_object(setup, fa, fb)[0]:
            return True
        return fa.subject == fb.subject and max(impacts.get(fa.artifact_id, 0.0),
                                                impacts.get(fb.artifact_id, 0.0)) >= 0.3
    return cf


def _chunk_of_embedding(g, emb_id: str) -> Optional[str]:
    for e in g.neighbors(emb_id, edge_types=["EMBEDS"], direction="in"):
        return e.src
    return None


def apply_plans(view: EvalView, g, plans, new_values: Dict[str, Tuple[str, str]], linked_facts=()) -> int:
    """Apply MaintenancePlans to the view. Chunk actions first, then embedding actions.
    linked_facts: ChangeOutcome.linked_facts, which locate the value in chunks the graph holds no fact for."""
    n = 0
    ordered = sorted(plans, key=lambda p: g.get_node(p.artifact_id).artifact_type == "EMBEDDING")
    for p in ordered:
        if p.action == "RETAIN":
            continue
        node = g.get_node(p.artifact_id)
        if node.artifact_type in ("CHUNK", "GENERATED"):
            if p.action == "UPDATE" and p.artifact_id in new_values:
                old, new = new_values[p.artifact_id]
                cur = view.content(p.artifact_id)
                facts = g.facts_for(p.artifact_id, as_of=None) + [f for f in linked_facts
                                                                  if f.artifact_id == p.artifact_id]
                text = rewrite_by_fact(cur, facts, old, new) \
                    or replace_value(cur, old, new)
                if text != cur:
                    view.set_content(p.artifact_id, text)
                    n += 1
            elif p.action == "INVALIDATE":
                view.set_retrievable(p.artifact_id, False)
                n += 1
        elif node.artifact_type == "EMBEDDING":
            chunk = _chunk_of_embedding(g, p.artifact_id)
            if chunk is None:
                continue
            if p.action in ("RE_EMBED", "REBUILD") and view.indexed_text(chunk) is not None:
                view.reindex(chunk, view.content(chunk))
                n += 1
            elif p.action == "INVALIDATE":
                view.set_retrievable(chunk, False)
                n += 1
    return n


def authoritative_candidates(setup, engine: MutationEngine, mode: str, max_source_tier: int = 2):
    """Mutate only the MOST authoritative holder of a fact (handoff §0: 'a fact changes in the
    authoritative source; copies elsewhere keep serving the old value'). Mutating a Drive draft
    while its Confluence sibling disagrees tests a different, human-review situation."""
    tier = lambda src: setup.registry.source(src).authority_tier if setup.registry.source(src) else 9  # noqa: E731
    out = []
    for f in engine.candidates(require_copies=(mode == "FACT_LEVEL")):
        t = tier(f.source_id)
        if t > max_source_tier:
            continue
        holders = engine._value_index().get((f.subject, f.attribute, f.value.strip().lower()), set())
        if all(t <= tier(engine.g.get_node(h).source_id) for h in holders if engine.g.has_node(h)):
            out.append(f)
    return out


def adversarial_candidates(setup, engine: MutationEngine):
    """ADVERSARIAL mode: mutate a NON-authoritative holder of a fact to a WRONG value. The truth stays
    the old value, which a more authoritative document still states. The poisoned edit is the newest
    (dated) claim, so the resolver may crown it; the trust gate then decides between rewriting the good
    copies with the poison and merely suppressing them. This is the situation the gate exists for, and
    the only one in which its benefit (not just its cost) can be measured (VALIDITY_REVIEW §L)."""
    tier = lambda src: setup.registry.source(src).authority_tier if setup.registry.source(src) else 9  # noqa: E731
    out = []
    for f in engine.candidates(require_copies=True):
        holders = engine._value_index().get((f.subject, f.attribute, f.value.strip().lower()), set())
        t = tier(f.source_id)
        if any(tier(engine.g.get_node(h).source_id) < t for h in holders if engine.g.has_node(h) and h != f.artifact_id):
            out.append(f)
    return out


def _bootstrap_ci(xs: Sequence[float], n_boot: int = 2000, seed: int = 0) -> Tuple[float, float]:
    if not xs:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(xs) for _ in xs) / len(xs) for _ in range(n_boot))
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


def summarise(records: Sequence[CaseRecord]) -> Dict[str, Dict[str, Dict[str, float]]]:
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for subset in ("all", "exposed"):
        by: Dict[str, List[CaseRecord]] = defaultdict(list)
        for r in records:
            if subset == "all" or r.exposed:
                by[r.strategy].append(r)
        out[subset] = {}
        order = list(dict.fromkeys(r.strategy for r in records))
        for strat in order:
            rs = by.get(strat, [])
            if not rs:
                continue
            c = Counter(r.label for r in rs)
            cr = [r.crag for r in rs]
            lo, hi = _bootstrap_ci(cr)
            out[subset][strat] = {"n": len(rs), **{k.lower(): c.get(k, 0) for k in LABELS},
                                  "correct_rate": round(c.get("CORRECT", 0) / len(rs), 4),
                                  "stale_rate": round(c.get("STALE", 0) / len(rs), 4),
                                  "crag_mean": round(sum(cr) / len(rs), 4), "crag_ci95": (round(lo, 4), round(hi, 4)),
                                  "cost_mean": round(sum(r.cost for r in rs) / len(rs), 3),
                                  "ctx_mixed_rate": round(sum(r.ctx_mixed for r in rs) / len(rs), 4),
                                  "ctx_stale_rate": round(sum(r.ctx_has_stale for r in rs) / len(rs), 4)}
    return out


class LSHBuckets:
    """M4 'EraRAG-style' (Zhang et al., 2025, arXiv:2506.20963): random-hyperplane LSH buckets over
    chunk embeddings; an update re-processes only the affected bucket(s). EraRAG targets
    INSERTIONS into growing corpora; for a MODIFICATION we use the closest faithful adaptation —
    delete + re-insert, i.e. re-embed every chunk in the changed chunk's bucket (VALIDITY_REVIEW
    §B12). It repairs no content, matching EraRAG's goal (cheap index upkeep, not consistency)."""

    def __init__(self, ids: Sequence[str], M, n_planes: int = 10, seed: int = 7):
        import numpy as np
        rng = np.random.default_rng(seed)
        self.P = rng.standard_normal((M.shape[1], n_planes)).astype("float32")
        codes = (np.asarray(M) @ self.P > 0) @ (1 << np.arange(n_planes))
        self.bucket = {cid: int(c) for cid, c in zip(ids, codes)}
        self.members: Dict[int, List[str]] = defaultdict(list)
        for cid, c in self.bucket.items():
            self.members[c].append(cid)

    def code(self, vec) -> int:
        import numpy as np
        return int((np.asarray(vec) @ self.P > 0) @ (1 << np.arange(self.P.shape[1])))


def same_value(a: str, b: str) -> bool:
    """Canonical value equality (units, currency, number formats) — the oracle's own comparison."""
    from eval.probes import _same, parse_values
    return any(_same(x, y) for x in parse_values(a) for y in parse_values(b))


def _actions(plans) -> str:
    c = Counter(f"{p.action}" for p in plans if p.action != "RETAIN")
    return ",".join(f"{k}:{v}" for k, v in sorted(c.items()))


def run(setup, index, *, n_cases: int, mode: str, at: datetime, seed: int = 11, k: int = 5,
        strategies: Sequence[str] = STRATEGIES, reader=None, backend: Optional[str] = None,
        k_inject: int = 2, inject_sources: Sequence[str] = ("slack", "gmail"), exposure_prior: float = 0.1,
        max_source_tier: int = 2, ablation: bool = True, tau_sweep: Sequence[float] = (),
        efficacy_obs: Optional[list] = None, efficacy_table=None, lsh: Optional[LSHBuckets] = None,
        quality_scope: str = "conflicts", include_v1: bool = True, trust_sweep: Sequence[float] = (),
        poison_sources: Sequence[str] = ("jira", "linear", "slack"),
        ablations: Sequence[str] = (), batch_period: int = 24,
        decision_log: Optional[list] = None, procedural=None,
        trust_resolution_sweep: Sequence[float] = (),
        progress: Optional[Callable[[int, int], None]] = None,
        trace: Optional[list] = None, thresholds=None, cases: Optional[Sequence] = None) -> List[CaseRecord]:
    """thresholds: p1_data.thresholds.Thresholds; None -> setup.thresholds -> the Phase 1 literal (θ = 0.345).
    cases: prebuilt MutationCase objects against setup.graph (e.g. REAL changes from eval/real_history_eval.py);
    when given they replace the mutation engine and n_cases/seed only order them. Not for adversarial modes."""
    from p3_optimization.priority_resolver import PolicyConfig
    from p3_optimization.optimizer import optimize
    from p3_optimization.conflict_graph import EfficacyObservation
    th = thresholds if thresholds is not None else getattr(setup, "thresholds", None)
    theta_tr = th.trust_gate_resolution if th is not None else 0.345
    base = setup.graph
    reader = reader or ExtractiveReader(lambda: erb_extractor(setup.whitelist))
    tier = lambda src: setup.registry.source(src).authority_tier if setup.registry.source(src) else 9  # noqa: E731
    # ADVERSARIAL modes plant the attack (make_poison_case); natural cross-tier copies of one fact are too
    # rare on EnterpriseRAG-Bench (the increment-8 corpus run found none).
    #   ADVERSARIAL      poison planted in a PEER source (same authority tier as the fact's holder). By
    #                    authority alone the edit is indistinguishable from a legitimate update, so the
    #                    trust gate is the remaining defence. Facts of ANY tier are eligible: low-tier facts
    #                    are where trust is lowest and the gate actually decides.
    #   ADVERSARIAL_LOW  poison from a source ONE tier below: contested resolution, the gate decides.
    adversarial = mode in ("ADVERSARIAL", "ADVERSARIAL_LOW")
    peer_attack = mode == "ADVERSARIAL"
    if cases is not None and adversarial:
        raise ValueError("prebuilt cases cannot be used with adversarial modes")
    pool = list(cases) if cases is not None else authoritative_candidates(
        setup, MutationEngine(base, seed=seed), "INJECTED" if adversarial else mode,
        9 if peer_attack else max_source_tier)
    sources_by_tier: Dict[int, List[str]] = defaultdict(list)
    for sid, info in sorted(setup.registry.sources.items()):
        sources_by_tier[info.authority_tier].append(sid)
    rng = random.Random(seed)
    chosen = rng.sample(pool, min(n_cases, len(pool)))
    base_text = lambda cid: base.get_node(cid).content if base.has_node(cid) else None  # noqa: E731
    emb_of = {e.src: e.dst for e in base.edges("EMBEDS")}
    m1_cost = len(emb_of) * setup.registry.cost("EMBEDDING", "RE_EMBED")
    cf = make_conflict_filter(setup)
    semantic = None
    if setup.dense is not None:
        from serving.dense import SemanticEstimator
        semantic = SemanticEstimator(setup.dense, None)
    if lsh is None and "M4" in strategies:
        if setup.dense is not None:
            lsh = LSHBuckets(setup.dense.ids, setup.dense.M)
        else:                                   # no embedder given: hashing embeddings, cost-only effect
            from serving.dense import HashEmbedder
            ids = sorted(emb_of)
            lsh = LSHBuckets(ids, HashEmbedder().encode([base.get_node(c).content for c in ids]))
    from p1_data.memory import OscillationGuard, PrecedentStore
    shared_prec, shared_osc = PrecedentStore(), OscillationGuard()       # memory persists across changes
    ablations = [a for a in ablations if a != "est_semantic" or setup.dense is not None]
    unknown = set(ablations) - set(ABLATIONS)
    if unknown:
        raise ValueError(f"unknown ablations {sorted(unknown)}; choose from {sorted(ABLATIONS)}")
    order = (list(strategies) + (["M6-v1", "M6-v8"] if include_v1 else []) + (["M6-ng"] if ablation else [])
             + [ABLATIONS[a] for a in ablations]
             + [f"M6@{t:.2f}" for t in tau_sweep] + [f"M6@th{t:.2f}" for t in trust_sweep]
             + [f"M6-tr@{t:.2f}" for t in trust_resolution_sweep])
    records: List[CaseRecord] = []
    skipped: List[str] = []
    run.last_skipped = skipped
    for i, f0 in enumerate(chosen):
        if progress:
            progress(i, len(chosen))
        t_case = time.perf_counter()
        g = base.fork()
        eng = MutationEngine(g, seed=seed * 1000 + i, extractor=erb_extractor(setup.whitelist))
        if adversarial:
            from p1_data.mutation_engine import make_poison_case
            src_tier = tier(f0.source_id)
            if peer_attack:
                options = sources_by_tier.get(src_tier) or [f0.source_id]
            else:   # ADVERSARIAL_LOW: exactly ONE tier below — the contested regime where a dated poisoned edit
                    # can beat an undated truth on recency, so the trust gate decides. Two or more tiers below,
                    # authority alone defeats it (fixture: Slack/Jira poison never won resolution).
                options = (sources_by_tier.get(src_tier + 1) or sources_by_tier.get(src_tier + 2)
                           or [x for x in poison_sources if tier(x) > src_tier] or list(poison_sources))
            try:
                case = make_poison_case(eng, g.get_fact(f0.fact_id), options[i % len(options)], at=at, effective=at)
            except ValueError:
                skipped.append(f0.fact_id)            # copy not extractable as the same fact: skip, count
                continue
        elif cases is not None:
            case = f0                                 # prebuilt case: ids refer to the base graph, kept by fork()
        else:
            case = eng.make_case(g.get_fact(f0.fact_id), mode=mode, at=at, effective=at, k_inject=k_inject,
                                 inject_sources=inject_sources)

        mem_snapshot = (copy.deepcopy(shared_prec), copy.deepcopy(shared_osc))   # state BEFORE this change

        def new_pipe(cfg=None, memory="snapshot"):
            """memory: 'shared' (the main M6, writes back), 'snapshot' (same state, no write-back), 'fresh'."""
            if memory == "shared":
                prec, osc = shared_prec, shared_osc
            elif memory == "snapshot":
                prec, osc = copy.deepcopy(mem_snapshot[0]), copy.deepcopy(mem_snapshot[1])
            else:
                prec, osc = PrecedentStore(), OscillationGuard()
            pp = MaintenancePipeline(g, setup.registry, extractor=erb_extractor(setup.whitelist), log=EpisodicLog(),
                                     backend=backend, policy_cfg=cfg, precedents=prec, oscillation=osc)
            pp.efficacy = efficacy_table
            if procedural is not None:                 # fitted weights / trust beta / efficacy (step 5)
                procedural.apply(pp)
                if efficacy_table is not None:         # an explicit --efficacy-in wins over the store's
                    pp.efficacy = efficacy_table
            return pp
        pipe = new_pipe(memory="shared")
        view = EvalView(g, index, base_text=base_text)
        view.checkpoint()                                             # case level
        for inj in case.injected:
            view.reindex(inj, g.get_node(inj).content)
        # planted poison has no document title; detection is assumed, so its edit keeps the inherited subject
        pre_content = g.get_node(case.artifact_id).content          # for M3: the version an append-only index keeps
        pre_source = g.get_node(case.artifact_id).source_id
        hint = f0.subject if adversarial else normalise_title(setup.titles.get(doc_of(case.artifact_id), ""))
        pipe.apply_change(case.event, case.new_content, case.effective, at, subject_hint=hint)
        view.reindex(case.artifact_id, case.new_content)
        ests = [BM25Estimator(index, g)] + ([type(semantic)(setup.dense, g)] if semantic is not None else [])
        plan_kw = dict(typed_only=True, conflict_filter=cf, extra_estimators=ests, invalidate_superseded=False,
                       conflict_scope="change", fold_quality=True, exposure_prior=exposure_prior,
                       quality_scope=quality_scope)
        outcome = pipe.plan_change(case.event, at, setup.exposure_log, **plan_kw)
        if decision_log is not None:            # step 5: label M6's resolutions with the known truth
            from p3_optimization.calibration import label_decisions
            truth = case.old_value if adversarial else case.new_value
            decision_log.extend(label_decisions(outcome.decisions, key=case.key, truth=truth, same=same_value,
                                                meta={"mode": mode, "seed": seed, "case": i}))
        probe = make_probe(case)
        if adversarial:                         # truth is the OLD value; the new value is the poison
            probe = type(probe)(probe.case_id, probe.question, probe.attribute, probe.subject,
                                gold=case.old_value, stale=case.new_value)
        if trace is not None:
            trace.append((case, outcome))
        gold_chunks = {a for a in case.gold_impacted if g.has_node(a) and g.get_node(a).artifact_type == "CHUNK"}
        m0_hits = view.search(probe.question, k)
        # exposed = maintenance can matter: a stale copy (normal modes) / the poisoned chunk or a copy the
        # poison could be propagated into (adversarial) is in the M0 top-k
        if adversarial:      # the attack can matter only if the poisoned chunk itself reaches the top-k
            exposed = any(cid == case.artifact_id for cid, _, _ in m0_hits)
        else:                # a stale copy reaches the top-k
            exposed = any(cid in gold_chunks for cid, _, _ in m0_hits)
        source_in = any(cid == case.artifact_id for cid, _, _ in m0_hits)
        plans_for: Dict[str, Tuple[list, Dict]] = {
            "M0": ([], {}), "M1": ([], {}), "M2": ([], {}), "M3": ([], {}),
            "M5": (threshold_plan(outcome.optimizer_input), outcome.new_values),
            "M6": (outcome.plans, outcome.new_values), "M7": ([], {}), "M8": (outcome.plans, outcome.new_values)}
        if "M4" in strategies:
            from contracts.models import MaintenancePlan
            bucket = lsh.bucket.get(case.artifact_id)
            members = [c for c in lsh.members.get(bucket, []) if c in emb_of]
            m4 = [MaintenancePlan(emb_of[c], "RE_EMBED", "M4 bucket re-embed",
                                  setup.registry.cost("EMBEDDING", "RE_EMBED"), 0.0, 0.0) for c in members]
            plans_for["M4"] = (m4, {})
        if include_v1:                         # increment-6 formulation: diluted domain tau, unweighted resolution
            inp_v1 = copy.copy(outcome.optimizer_input)
            inp_v1.quality_scope, inp_v1.efficacy_weighted_resolution = "domain", False
            plans_for["M6-v1"] = (optimize(inp_v1, backend=backend)[0], outcome.new_values)
        if include_v1:                         # increment-8 resolution: no authority dominance
            v8 = new_pipe(PolicyConfig(authority_dominance=False)).plan_change(case.event, at, setup.exposure_log,
                                                                              **plan_kw)
            plans_for["M6-v8"] = (v8.plans, v8.new_values)
        if ablation:
            # The gate can only matter if some mutable loser was SUPPRESSED for low trust, or some UPDATE
            # is blocked by the optimiser's trust condition. Otherwise the ablation is identical by
            # construction and re-planning is skipped (increment 6 spent ~half its run time on this).
            inp = outcome.optimizer_input
            gate_active = any(d.policy == "AUTO_SUPPRESS" and not pipe._immutable(d.loser_artifact)
                              for d in outcome.directives if d.loser_artifact) or \
                any(a.update_trust is not None and a.update_trust < inp.theta_low and a.impact > inp.theta_high
                    for a in inp.artifacts)
            if gate_active:
                ng = new_pipe(PolicyConfig(ignore_trust_gate=True)).plan_change(case.event, at, setup.exposure_log,
                                                                               **plan_kw)
                plans_for["M6-ng"] = (ng.plans, ng.new_values)
            else:
                plans_for["M6-ng"] = plans_for["M6"]
        for a in ablations:
            name = ABLATIONS[a]
            if a in ("no_closure", "no_gamma"):                      # optimiser-level: re-solve the same input
                inp_a = copy.copy(outcome.optimizer_input)
                if a == "no_closure":
                    inp_a.closure = False
                else:
                    inp_a.consistency = False
                plans_for[name] = (optimize(inp_a, backend=backend)[0], outcome.new_values)
                continue
            kw = dict(plan_kw)
            cfg = None
            mem = "snapshot"
            if a == "strict":
                cfg = PolicyConfig(distrust_peer_edits=True)
            elif a == "intra_doc":
                cfg = PolicyConfig(intra_document_propagation=True)
            elif a == "intra_doc_tr":
                cfg = PolicyConfig(intra_document_propagation=True, trust_gate_resolution=theta_tr)
            elif a == "uniform_rel":
                kw["reliability_mode"] = "uniform"
            elif a == "plain_crh":
                kw["reliability_mode"] = "plain"
            elif a == "no_memory":
                mem = "fresh"
            elif a.startswith("est_"):
                which = {"est_trace": "TRACE", "est_ppr": "PPR", "est_bm25": "BM25", "est_semantic": "SEMANTIC",
                         "est_coret": "CORET"}[a]
                kw["base_estimators"] = tuple(x for x in ("TRACE", "PPR") if x == which)
                if which == "CORET":
                    from p3_optimization.impact import CoRetrievalEstimator
                    kw["extra_estimators"] = [CoRetrievalEstimator(setup.exposure_log, g)]
                else:
                    kw["extra_estimators"] = [e for e in ests if e.name == which]
            out_a = new_pipe(cfg, memory=mem).plan_change(case.event, at, setup.exposure_log, **kw)
            plans_for[name] = (out_a.plans, out_a.new_values)
        for t in trust_resolution_sweep:
            tr = new_pipe(PolicyConfig(trust_gate_resolution=t)).plan_change(case.event, at, setup.exposure_log,
                                                                            **plan_kw)
            plans_for[f"M6-tr@{t:.2f}"] = (tr.plans, tr.new_values)
        for t in trust_sweep:
            th = new_pipe(PolicyConfig(trust_threshold=t)).plan_change(case.event, at, setup.exposure_log, **plan_kw)
            plans_for[f"M6@th{t:.2f}"] = (th.plans, th.new_values)
        for t in tau_sweep:
            inp_t = copy.copy(outcome.optimizer_input)
            inp_t.tau = {d: t for d in outcome.optimizer_input.tau}
            plans_for[f"M6@{t:.2f}"] = (optimize(inp_t, backend=backend)[0], outcome.new_values)
        for strat in order:
            plans, nv = plans_for[strat]
            view.checkpoint()
            if strat == "M3":           # append-only: the new version is indexed, the old one is never removed
                view.add_virtual(f"{case.artifact_id}@prev", pre_content, pre_source)
            n_act = apply_plans(view, g, plans, nv)
            hits = view.search(probe.question, k)
            res = reader.read(probe, hits, authority=tier if strat in FILTERING else None)
            extractive = reader if hasattr(reader, "candidates") else getattr(reader, "extractive", None)
            cv = (context_values(probe, [v for _, v, _, _ in extractive.candidates(probe.attribute, hits)])
                  if extractive is not None else {"mixed": False, "has_stale": False, "distinct_values": 0})
            label = score(probe, res.answer)
            if strat == "M1":
                cost = m1_cost
            elif strat == "M2":         # periodic full reindex, amortised over its batch period
                cost = m1_cost / max(1, batch_period)
            elif strat == "M3":         # embed the new version only
                cost = setup.registry.cost("EMBEDDING", "RE_EMBED")
            else:
                cost = sum(p.cost for p in plans if p.action != "RETAIN")
            records.append(CaseRecord(case.case_id if cases is not None else f"s{seed}-{mode[0]}{i:04d}", mode, strat, label, CRAG[label], round(cost, 3),
                                      exposed, source_in, n_act, res.answer, len(outcome.conflicts),
                                      ",".join(sorted(d.policy for d in outcome.directives)), outcome.report.status,
                                      sum(1 for inj in case.injected if g.facts_for(inj)),
                                      "all cost" if strat in ("M1", "M2") else _actions(plans),
                                      round(time.perf_counter() - t_case, 2),
                                      cv["mixed"], cv["has_stale"], cv["distinct_values"]))
            view.revert()
        if efficacy_obs is not None and exposed and not adversarial:
            s0 = CRAG[score(probe, reader.read(probe, m0_hits).answer)]
            if s0 < 1:
                stale_in = [cid for cid, _, _ in m0_hits if cid in gold_chunks][:3]
                for cid in stale_in:
                    for action in ("UPDATE", "INVALIDATE"):
                        view.checkpoint()
                        if action == "UPDATE":
                            cur = view.content(cid)
                            txt = rewrite_by_fact(cur, g.facts_for(cid), case.old_value, case.new_value)
                            if txt is None:
                                view.revert()
                                continue
                            view.set_content(cid, txt)
                            view.reindex(cid, txt)               # UPDATE + its closure RE_EMBED
                        else:
                            view.set_retrievable(cid, False)
                        sa = CRAG[score(probe, reader.read(probe, view.search(probe.question, k)).answer)]
                        efficacy_obs.append(EfficacyObservation("CHUNK", action, float(sa - s0), float(1 - s0)))
                        view.revert()
        view.revert()                                                  # restore the base index
    run.last_memory_stats = {"lookups": shared_prec.lookups, "hits": shared_prec.hits,
                             "hit_rate": round(shared_prec.hit_rate, 4),
                             "mean_outcome_entropy": round(shared_prec.mean_entropy(), 4),
                             "signatures": len(shared_prec._p)}
    return records


def paired_vs(records: Sequence[CaseRecord], ref: str = "M6", subset: str = "exposed",
              n_boot: int = 4000, seed: int = 0) -> Dict[str, Dict[str, float]]:
    """Paired comparison on identical cases: mean(CRAG_ref - CRAG_other), percentile bootstrap 95% CI,
    and the bootstrap share of resamples where ref is NOT better (a one-sided p-value proxy)."""
    by: Dict[Tuple[str, str], int] = {}
    for r in records:
        if subset == "all" or r.exposed:
            by[(r.case_id, r.strategy)] = r.crag
    cases = sorted({c for c, s in by if s == ref})
    out = {}
    rng = random.Random(seed)
    for strat in sorted({s for _, s in by} - {ref}):
        diffs = [by[(c, ref)] - by[(c, strat)] for c in cases if (c, strat) in by]
        if not diffs:
            continue
        means = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n_boot))
        out[strat] = {"n": len(diffs), "mean_diff": round(sum(diffs) / len(diffs), 4),
                      "ci95": (round(means[int(0.025 * n_boot)], 4), round(means[int(0.975 * n_boot) - 1], 4)),
                      "p_ref_not_better": round(sum(m <= 0 for m in means) / n_boot, 4)}
    return out
