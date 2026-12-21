"""
p3_optimization/impact.py — impact estimators sharing the ImpactEstimate contract.

Owner: P3. Handoff §7 L4–L5, §10.1 (B7 TRACE, B8 PPR, aggregator).

TRACE (B7) — rewritten on GraphClient v2. The inherited version did k-hop BFS
over untyped get_candidates(); it could not tell a DUPLICATES edge (a copy that
will go stale) from a PARENT_OF edge (structural containment). Now:
    score(v) = max over paths  Π_edges  decay · type_weight(e) · e.weight
computed by best-first search (all factors ≤ 1, so the first pop of a node is
its best path — a max-product Dijkstra). decay=0.7, max 3 hops as in the
inherited code. `as_of` is honoured, so invalidated edges do not propagate.

PPR (B8) — Personalised PageRank from the changed node (Page et al., 1999),
power iteration on the typed-weighted, symmetrised adjacency. Training-free
graph-structural baseline; motivates demoting GraphSAGE (handoff §10.4).
Influence-propagation framing also relates to NIM (Li et al., 2025,
arXiv:2501.11823), cited as theory only.

Aggregator — confidence-weighted, order-independent mean (inherited), plus
estimator agreement = 1 − Var/0.25 (0.25 is the max variance of values in
[0,1]), which feeds the Trust score.
"""
from __future__ import annotations

import heapq
from collections import defaultdict
from datetime import datetime
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np

from contracts.models import AggregatedImpact, ImpactEstimate

# Edge types that carry *content* impact, with propagation strength. Weights are
# a design prior ([DESIGN — no citation]); refit via the E1 estimator study.
DEFAULT_TYPE_WEIGHTS: Dict[str, float] = {
    "DUPLICATES": 1.0,     # a copy: changes almost surely apply
    "DERIVED_FROM": 0.9,   # generated summary built from the source
    "EMBEDS": 1.0,         # vector of the chunk
    "ASSERTS": 0.9,
    "CITES": 0.6,
    "PARENT_OF": 0.3,      # containment: sibling chunks rarely change together
    "SUPERSEDES": 0.0,     # history, not a propagation path
    "CONTRADICTS": 0.0,    # handled by the audit, not by impact propagation
    # Phase 2 link edges. They exist only when a linker has run, so Phase 1 numbers are unchanged.
    "CONTAINS": 0.9,       # a contained sentence restates its container: near-copy
    "SIMILAR_TO": 0.4,     # topical relatedness, weaker than a copy
    "SAME_ENTITY": 0.0,    # conflict blocking only; as a propagation path it would approximate the FACT_LEVEL label
}


class TraceEstimator:
    name = "TRACE"

    def __init__(self, graph, decay: float = 0.7, max_hops: int = 3,
                 type_weights: Optional[Mapping[str, float]] = None):
        self.g, self.decay, self.max_hops = graph, decay, max_hops
        self.tw = dict(type_weights or DEFAULT_TYPE_WEIGHTS)

    def estimate(self, event_id: str, changed: str, as_of: Optional[datetime] = None) -> List[ImpactEstimate]:
        best: Dict[str, float] = {changed: 1.0}
        hops: Dict[str, int] = {changed: 0}
        heap = [(-1.0, 0, changed)]
        done = set()
        while heap:
            neg, h, u = heapq.heappop(heap)
            if u in done:
                continue
            done.add(u)
            if h >= self.max_hops:
                continue
            for e in self.g.neighbors(u, as_of=as_of):
                v = e.dst if e.src == u else e.src
                s = -neg * self.decay * self.tw.get(e.edge_type, 0.0) * e.weight
                if s > best.get(v, 0.0) + 1e-12:
                    best[v], hops[v] = s, h + 1
                    heapq.heappush(heap, (-s, h + 1, v))
        out = []
        for aid, s in sorted(best.items()):
            if aid == changed or s <= 0:
                continue
            node = self.g.get_node(aid)
            if node.artifact_type == "SOURCE":
                continue
            out.append(ImpactEstimate(event_id, aid, node.artifact_type, round(min(1.0, s), 6),
                                      1.0, self.name, {"hops": float(hops[aid])}))
        return out


class PPREstimator:
    name = "PPR"

    def __init__(self, graph, alpha: float = 0.15, iters: int = 100, tol: float = 1e-10,
                 type_weights: Optional[Mapping[str, float]] = None, confidence: float = 0.8,
                 max_out: int = 500):
        self.g, self.alpha, self.iters, self.tol = graph, alpha, iters, tol
        self.tw = dict(type_weights or DEFAULT_TYPE_WEIGHTS)
        self.confidence = confidence
        self.max_out = max_out            # tail scores below the top-max_out are negligible (<1e-3 typ.)

    def estimate(self, event_id: str, changed: str, as_of: Optional[datetime] = None) -> List[ImpactEstimate]:
        from scipy.sparse import csr_matrix, diags
        nodes = sorted(n.artifact_id for n in self.g.nodes())
        idx = {a: i for i, a in enumerate(nodes)}
        n = len(nodes)
        rows, cols, vals = [], [], []
        for e in self.g.edges(as_of=as_of):
            w = self.tw.get(e.edge_type, 0.0) * e.weight
            if w > 0:
                i, j = idx[e.src], idx[e.dst]
                rows += [i, j]; cols += [j, i]; vals += [w, w]          # impact flows both ways
        W = csr_matrix((vals, (rows, cols)), shape=(n, n))              # sparse: O(edges), not O(n^2)
        deg = np.asarray(W.sum(axis=1)).ravel()
        inv = np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 0)
        PT = (diags(inv) @ W).T.tocsr()
        seed = np.zeros(n)
        seed[idx[changed]] = 1.0
        r = seed.copy()
        dangling_mask = deg == 0
        for _ in range(self.iters):
            nxt = self.alpha * seed + (1 - self.alpha) * (PT @ r)
            nxt += (1 - self.alpha) * r[dangling_mask].sum() * seed   # teleport dangling mass to the seed
            if np.abs(nxt - r).sum() < self.tol:
                r = nxt
                break
            r = nxt
        r[idx[changed]] = 0.0
        top = r.max()
        out = []
        if top <= 0:
            return out
        keep = np.argsort(-r)[: self.max_out]
        for aid in sorted(nodes[i] for i in keep):
            s = r[idx[aid]] / top
            if s < 1e-6:
                continue
            node = self.g.get_node(aid)
            if node.artifact_type == "SOURCE":
                continue
            out.append(ImpactEstimate(event_id, aid, node.artifact_type, round(float(s), 6),
                                      self.confidence, self.name, {"ppr_raw": float(r[idx[aid]])}))
        return out


class CoRetrievalEstimator:
    """B5 (handoff §10.1): chunks retrieved TOGETHER with the changed chunk in a query log, share of the
    changed chunk's appearances, max-normalised. Purely behavioural — no graph, no text similarity.
    Weak when the log is sparse (as on EnterpriseRAG-Bench: ~250 exposure-split questions)."""
    name = "CORET"

    def __init__(self, retrieval_log, graph, confidence: float = 0.5):
        self.log, self.g, self.confidence = list(retrieval_log), graph, confidence

    def estimate(self, event_id: str, changed: str, as_of=None) -> List[ImpactEstimate]:
        co: Dict[str, float] = defaultdict(float)
        for rec in self.log:
            if changed in rec.retrieved:
                for d in rec.retrieved:
                    if d != changed:
                        co[d] += rec.weight
        top = max(co.values(), default=0.0)
        out = []
        for d, w in sorted(co.items()):
            if top > 0 and self.g.has_node(d) and self.g.get_node(d).artifact_type in ("CHUNK", "GENERATED"):
                out.append(ImpactEstimate(event_id, d, self.g.get_node(d).artifact_type, round(w / top, 6),
                                          self.confidence, self.name, {"co_weight": round(w, 4)}))
        return out


def aggregate(estimates: Iterable[ImpactEstimate], estimator_names: Sequence[str]) -> Dict[str, AggregatedImpact]:
    """Confidence-weighted mean. An estimator that did not report an artifact
    counts as impact 0 with its median confidence — otherwise an artifact seen by
    only one estimator would get full agreement, which inflates trust."""
    by_art: Dict[str, Dict[str, ImpactEstimate]] = defaultdict(dict)
    confs: Dict[str, List[float]] = defaultdict(list)
    types: Dict[str, str] = {}
    for e in estimates:
        by_art[e.artifact_id][e.estimator] = e
        confs[e.estimator].append(e.confidence)
        types[e.artifact_id] = e.artifact_type
    med = {k: float(np.median(v)) for k, v in confs.items()}
    out: Dict[str, AggregatedImpact] = {}
    for aid in sorted(by_art):
        vals, ws = [], []
        for name in estimator_names:
            e = by_art[aid].get(name)
            vals.append(e.impact_score if e else 0.0)
            ws.append(e.confidence if e else med.get(name, 0.5))
        vals_a, ws_a = np.array(vals), np.array(ws)
        mean = float((vals_a * ws_a).sum() / ws_a.sum()) if ws_a.sum() > 0 else 0.0
        agreement = 1.0 - min(1.0, float(vals_a.var()) / 0.25)
        out[aid] = AggregatedImpact(aid, types[aid], round(mean, 6), round(float(ws_a.mean()), 6),
                                    round(agreement, 6))
    return out


def compute_impact_metrics(predicted: Mapping[str, float], gold: Iterable[str],
                           threshold: float = 0.5, budget: Optional[int] = None) -> Dict[str, float]:
    """Public, tested metric function (handoff §13.1 checklist item — was buried in
    test assertions in the inherited code). Returns P/R/F1, PR-AUC (average
    precision), Recall@budget."""
    gold_s = set(gold)
    pred = {a for a, s in predicted.items() if s >= threshold}
    tp = len(pred & gold_s)
    p = tp / len(pred) if pred else (1.0 if not gold_s else 0.0)
    r = tp / len(gold_s) if gold_s else 1.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    ranked = sorted(predicted.items(), key=lambda kv: (-kv[1], kv[0]))
    hits, ap = 0, 0.0
    for i, (a, _) in enumerate(ranked, 1):
        if a in gold_s:
            hits += 1
            ap += hits / i
    ap = ap / len(gold_s) if gold_s else 1.0
    k = budget if budget is not None else len(gold_s)
    rab = (len({a for a, _ in ranked[:k]} & gold_s) / len(gold_s)) if gold_s else 1.0
    return {"precision": p, "recall": r, "f1": f1, "pr_auc": ap, "recall_at_budget": rab}
