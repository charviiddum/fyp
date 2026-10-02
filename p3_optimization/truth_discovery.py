"""
p3_optimization/truth_discovery.py — source reliability via CRH, made copy- and time-aware.

Owner: P3. Handoff §7 L6, novelty claim N3.

Base algorithm: CRH (Li, Li, Gao, Zhao, Fan, Han, SIGMOD 2014, pp. 1187–1198).
Alternate
    truth_o   = argmin_v Σ_s w_s · d(v, claim_{s,o})      (weighted median / vote)
    w_s       = −log( Σ_o d(truth_o, claim_{s,o}) / Σ_s' Σ_o d(truth_o, claim_{s',o}) )
with per-type distances: normalised absolute deviation for NUMERIC/DATE,
0/1 for ENUM/ENTITY, token-Jaccard distance for TEXT.

WHY THE PLAIN VERSION IS INVALID FOR THIS PROJECT (see docs/VALIDITY_REVIEW.md §B1)
CRH assumes sources err independently. Enterprise copies violate that by
construction — the FAQ *copies* the policy. In the canonical scenario the
master changes $500 → $750 while the FAQ and a Slack thread still say $500:
plain CRH sees 2 votes vs 1, crowns $500, and *down-weights the only source
that was updated*. It would punish exactly the behaviour the system exists to
reward. Dong, Berti-Equille & Srivastava (PVLDB 2(1):550–561, 2009) show that
copying makes a false value look like the majority; their companion paper
'Truth discovery and copying detection in a dynamic world' (PVLDB 2(1):562–573,
2009) covers the temporal case.

Two modifications ([DESIGN], grounded in the two Dong et al. papers above):
  1. Time-aware: only claims valid at `as_of` (world + system time) take part.
  2. Copy-aware: claims connected by dependence edges (DUPLICATES,
     DERIVED_FROM, CITES) on the same object form a lineage group. Inside a
     group, the most recently asserted claim (max t_valid, then t_created) is
     the group's independent vote; members that AGREE with it split one vote;
     members that DISAGREE are stale copies and get weight `stale_copy_weight`
     (default 0.1) — they carry almost no independent evidence.
Damping (w ← ½w_new + ½w_old) and fallback to the authority prior on
non-convergence follow the handoff's feasibility plan (§12).
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from contracts.models import DEPENDENCE_EDGES, Fact

EPS = 1e-9


@dataclass
class CRHResult:
    reliability: Dict[str, float]                 # source_id -> [0,1] (max-normalised)
    raw_weights: Dict[str, float]
    truths: Dict[Tuple[str, str], str]            # object key -> truth value string
    claim_weights: Dict[str, float]               # fact_id -> effective vote multiplier
    iterations: int
    converged: bool
    used_prior_fallback: bool
    history: List[Dict[str, float]] = field(default_factory=list)
    support: Dict[Tuple[str, str], float] = field(default_factory=dict)   # effective independent votes


# ─────────────────────────────── distances ───────────────────────────────
def _tokens(s: str) -> Set[str]:
    return set(s.lower().split())


def distance(f: Fact, truth: Fact, scale: float) -> float:
    if f.value_type in ("NUMERIC",) and f.numeric_value is not None and truth.numeric_value is not None:
        if f.unit != truth.unit:
            return 1.0
        return min(1.0, abs(f.numeric_value - truth.numeric_value) / max(scale, EPS))
    if f.value_type == "TEXT":
        a, b = _tokens(f.value), _tokens(truth.value)
        return 1.0 - (len(a & b) / len(a | b) if a | b else 1.0)
    return 0.0 if f.value.strip().lower() == truth.value.strip().lower() else 1.0


def _numeric_scale(claims: Sequence[Fact]) -> float:
    vals = [c.numeric_value for c in claims if c.numeric_value is not None]
    if len(vals) < 2:
        return 1.0
    sd = float(np.std(vals))
    return sd if sd > EPS else max(abs(v) for v in vals) or 1.0


def _weighted_truth(claims: Sequence[Fact], weights: Sequence[float]) -> Fact:
    """Weighted median for NUMERIC (robust, CRH's L1 solution); weighted vote otherwise.
    Returns the claim whose value is the truth (ties -> lowest fact_id for determinism)."""
    if all(c.value_type == "NUMERIC" and c.numeric_value is not None for c in claims):
        order = sorted(range(len(claims)), key=lambda i: (claims[i].numeric_value, claims[i].fact_id))
        total, acc = sum(weights), 0.0
        for i in order:
            acc += weights[i]
            if acc >= total / 2 - EPS:
                return claims[i]
    votes: Dict[str, float] = defaultdict(float)
    rep: Dict[str, Fact] = {}
    for c, w in zip(claims, weights):
        k = c.value.strip().lower()
        votes[k] += w
        if k not in rep or c.fact_id < rep[k].fact_id:
            rep[k] = c
    best = sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    return rep[best]


# ─────────────────────────────── copy structure ───────────────────────────────
def lineage_groups(claims: Sequence[Fact], graph, as_of: Optional[datetime]) -> List[List[Fact]]:
    """Connected components of claims whose artifacts are linked by dependence edges."""
    by_art: Dict[str, List[Fact]] = defaultdict(list)
    for c in claims:
        by_art[c.artifact_id].append(c)
    arts = sorted(by_art)
    parent = {a: a for a in arts}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    art_set = set(arts)
    for a in arts:
        if graph is None or not graph.has_node(a):
            continue
        for e in graph.neighbors(a, edge_types=DEPENDENCE_EDGES, as_of=as_of):
            b = e.dst if e.src == a else e.src
            if b in art_set:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
    groups: Dict[str, List[Fact]] = defaultdict(list)
    for a in arts:
        groups[find(a)].extend(by_art[a])
    return [sorted(g, key=lambda f: f.fact_id) for _, g in sorted(groups.items())]


def copy_multipliers(claims: Sequence[Fact], graph, as_of: Optional[datetime],
                     stale_copy_weight: float = 0.1) -> Dict[str, float]:
    """Per-claim vote multipliers inside lineage groups.

    Temporal case (head identifiable): the most recent assertion is the group's vote;
    agreeing members split it; disagreeing members are stale copies (stale_copy_weight).
    Atemporal case (the newest timestamp is shared by members with DIFFERENT values —
    e.g. EnterpriseRAG-Bench, which has no timestamps): time cannot say who is fresh,
    so we only apply the dependence discount of Dong et al. (PVLDB 2009): the group
    casts ONE vote in total, split equally across its distinct values, then across the
    members holding each value. No member is declared stale."""
    mult: Dict[str, float] = {}
    for grp in lineage_groups(claims, graph, as_of):
        if len(grp) == 1:
            mult[grp[0].fact_id] = 1.0
            continue
        scale = _numeric_scale(grp)
        stamp = lambda f: (f.t_valid or datetime.min, f.t_created or datetime.min)  # noqa: E731
        newest = max(stamp(f) for f in grp)
        tops = [f for f in grp if stamp(f) == newest]
        heads_disagree = any(distance(a, tops[0], scale) > 1e-6 for a in tops[1:])
        if heads_disagree or newest == (datetime.min, datetime.min):
            values: Dict[str, List[Fact]] = defaultdict(list)
            for f in grp:
                values[f.value.strip().lower()].append(f)
            for members in values.values():
                for f in members:
                    mult[f.fact_id] = 1.0 / (len(values) * len(members))
            continue
        head = max(tops, key=lambda f: f.fact_id)
        agree = [f for f in grp if distance(f, head, scale) < 1e-6]
        for f in grp:
            mult[f.fact_id] = (1.0 / len(agree)) if f in agree else stale_copy_weight
    return mult


# ─────────────────────────────── CRH ───────────────────────────────
def estimate_reliability(facts: Iterable[Fact], *, graph=None, as_of: Optional[datetime] = None,
                         prior: Optional[Mapping[str, float]] = None, copy_aware: bool = True,
                         time_aware: bool = True, stale_copy_weight: float = 0.1,
                         max_iters: int = 50, tol: float = 1e-6, damping: float = 0.5,
                         include_text: bool = False,
                         superseded: Optional[Mapping[Tuple[str, str], Mapping[str, str]]] = None) -> CRHResult:
    """superseded: {object key: {old value: updating artifact}}. A claim that still states a
    value its own source has REPLACED is treated as a stale copy even without a detected copy
    edge — the temporal-copying signal of Dong, Berti-Equille & Srivastava, 'Truth discovery
    and copying detection in a dynamic world', PVLDB 2(1):562–573, 2009. Without this, three
    unlinked copies of the old value outvote the freshly updated source (flaw B1 again)."""
    pool = [f for f in facts if (include_text or f.value_type != "TEXT") and f.attribute != "_text"]
    if time_aware:
        pool = [f for f in pool if f.valid_at(as_of)]
    objects: Dict[Tuple[str, str], List[Fact]] = defaultdict(list)
    for f in sorted(pool, key=lambda f: f.fact_id):
        objects[f.key].append(f)
    objects = {k: v for k, v in objects.items() if len({c.source_id for c in v}) >= 2 or len(v) >= 2}
    sources = sorted({c.source_id for cs in objects.values() for c in cs})
    prior = dict(prior or {})
    w = {s: prior.get(s, 0.5) for s in sources}
    mult: Dict[str, float] = {}
    for key, cs in objects.items():
        mult.update(copy_multipliers(cs, graph, as_of, stale_copy_weight) if copy_aware
                    else {c.fact_id: 1.0 for c in cs})
    for key, olds in (superseded or {}).items():
        for c in objects.get(key, []):
            v = c.value.strip().lower()
            if v in olds and c.artifact_id != olds[v]:
                mult[c.fact_id] = min(mult.get(c.fact_id, 1.0), stale_copy_weight)
    scales = {k: _numeric_scale(cs) for k, cs in objects.items()}
    history, converged, it = [dict(w)], False, 0
    truths: Dict[Tuple[str, str], Fact] = {}
    for it in range(1, max_iters + 1):
        truths = {k: _weighted_truth(cs, [w[c.source_id] * mult[c.fact_id] for c in cs])
                  for k, cs in objects.items()}
        # Copy multipliers change VOTING only. A stale copy is still wrong, so its
        # full distance counts against its source. Loss is averaged per source
        # (claim-count normalised) so prolific sources are not penalised for volume.
        loss = {s: 0.0 for s in sources}
        n_claims = {s: 0 for s in sources}
        for k, cs in objects.items():
            for c in cs:
                loss[c.source_id] += distance(c, truths[k], scales[k])
                n_claims[c.source_id] += 1
        loss = {s: loss[s] / max(1, n_claims[s]) for s in sources}
        total = sum(loss.values())
        if total <= EPS:                       # everyone agrees: nothing to learn
            converged = True
            break
        new = {s: -math.log(max(loss[s], EPS * total) / total) for s in sources}
        z = max(new.values()) or 1.0
        new = {s: v / z for s, v in new.items()}
        new = {s: damping * new[s] + (1 - damping) * w[s] for s in sources}
        delta = max(abs(new[s] - w[s]) for s in sources) if sources else 0.0
        w = new
        history.append(dict(w))
        if delta < tol:
            converged = True
            break
    fallback = False
    if not converged:
        fallback = True
        w = {s: prior.get(s, 0.5) for s in sources}
    top = max(w.values()) if w else 1.0
    rel = {s: round(v / top, 6) if top > 0 else 0.0 for s, v in w.items()}
    support = {k: round(sum(mult[c.fact_id] for c in cs), 4) for k, cs in objects.items()}
    return CRHResult(reliability=rel, raw_weights=w, truths={k: f.value for k, f in truths.items()},
                     claim_weights=mult, iterations=it, converged=converged,
                     used_prior_fallback=fallback, history=history, support=support)


def spearman_vs_authority(reliability: Mapping[str, float], authority_tier: Mapping[str, int]) -> float:
    """Reportable finding (handoff §11.1): does learned reliability track declared tier?
    Tier 1 is best, so we correlate reliability with −tier."""
    from scipy.stats import spearmanr
    ss = sorted(set(reliability) & set(authority_tier))
    if len(ss) < 3:
        return float("nan")
    rho, _ = spearmanr([reliability[s] for s in ss], [-authority_tier[s] for s in ss])
    return float(rho)
