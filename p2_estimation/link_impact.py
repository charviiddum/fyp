"""
p2_estimation/link_impact.py — cross-source linking and learned impact ranking for the LIVE maintenance loop.

Owner: P2. Review 1 evaluated the linkers (M3) and the graph rankers (P2-5) on exported cases; the maintenance loop
itself still used TRACE, PPR and BM25. This module is the bridge. `CrossSourceLinker` watches the changes the
pipeline applies and answers two questions about each of them:

  1. evidence(event)   which chunks are linked to the change, best first? Candidates are the Review 1 pool
                       (Phase 1 pool ∪ containment ∪ edit-focused BM25); with a ranker, each one carries a
                       CALIBRATED probability of being impacted.
  2. stale_facts(...)  which of them still state the value the change replaced? The extractor cannot name the
                       subject of "FYI: the p99 target is 250 ms" on its own, so the statement never became a
                       comparable fact and the loop could not act on it. The link supplies the missing subject:
                       a linked chunk is re-read with the changed fact's subject as the hint, and it is accepted
                       only if it states the SAME attribute and the SAME old value. The result is an ordinary Fact,
                       so conflict detection, truth discovery, the trust gate, authority dominance and the optimiser
                       all apply to it unchanged. A link alone never triggers a repair.

Nothing here reads gold labels. The evidence is computed from the PRE-change text (`observe` runs before the change is
applied), because that is what the rankers were trained on and what the copies were copied from.

Rankers (`CalibratedRanker`): R-SAGE, SGC, or gradient boosting on the pair features. All are trained the same way: one model
per seed on 80% of the DEV cases, Platt-scaled (Platt, 1999) on the other 20%, then averaged in logit space. Only R-SAGE
can be saved to disk, as plain arrays (no pickle).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from contracts.models import ChangeEvent, Fact
from p2_estimation.containment import (ContainmentEstimator, ContainmentIndex, EditFocusEstimator,
                                       SentenceAnchorEstimator, changed_sentence, link_new_chunk)
from p2_estimation.gnn import Case, Reducer, RelSAGE, SGCRanker, prepare_cases
from p2_estimation.graph_dataset import GraphData, ImpactExample, case_extension
from p2_estimation.lgbm_estimator import CONTENT_FEATURES, FeatureBuilder

RANKER_KINDS = ("R-SAGE", "SGC", "pair-GBM")
VALUE_TOL = 1e-6                 # the old value must be restated exactly, up to unit conversion


# ─────────────────────────────── calibrated rankers ───────────────────────────────
def platt(scores: np.ndarray, y: np.ndarray, iters: int = 100) -> Tuple[float, float]:
    """(a, b) with P(y=1 | s) = sigmoid(a·s + b), by Newton's method on Platt's smoothed targets. a >= 0, so
    calibration never reverses a ranking; scores without signal fall back to the base rate."""
    s, y = np.asarray(scores, float), np.asarray(y, float)
    pos, neg = y.sum(), len(y) - y.sum()
    t = np.where(y > 0, (pos + 1) / (pos + 2), 1 / (neg + 2))
    base = float(np.log((pos + 1) / (neg + 1)))
    mu, sd = float(s.mean()), float(s.std())
    if sd < 1e-12:
        return 0.0, base
    X = np.stack([(s - mu) / sd, np.ones(len(s))], axis=1)
    w = np.array([0.0, base])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -35, 35)))
        g = X.T @ (p - t) + 1e-6 * w
        H = (X * (p * (1 - p))[:, None]).T @ X + 1e-6 * np.eye(2)
        step = np.linalg.solve(H, g)
        w = w - step
        if np.abs(step).max() < 1e-9:
            break
    if w[0] <= 0:
        return 0.0, base
    return float(w[0] / sd), float(w[1] - w[0] * mu / sd)


def _split(n: int, val_frac: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    idx = np.random.default_rng(seed).permutation(n)
    k = max(1, int(round(val_frac * n)))
    return idx[k:], idx[:k]


class PairGBM:
    """Gradient boosting on the pair features: the non-graph ranker."""

    def __init__(self, seed: int = 0):
        from sklearn.ensemble import HistGradientBoostingClassifier
        self.model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, class_weight="balanced",
                                                    random_state=seed)

    def fit(self, cases: Sequence[Case]) -> "PairGBM":
        self.model.fit(np.vstack([c.pf for c in cases]), np.concatenate([c.y for c in cases]))
        return self

    def score(self, c: Case) -> np.ndarray:
        return self.model.decision_function(c.pf)


def _fit_one(kind: str, train: Sequence[Case], val: Sequence[Case], *, seed: int, hidden: int, epochs: int):
    if kind == "R-SAGE":
        return RelSAGE(train[0].X1.shape[1], train[0].pf.shape[1], hidden=hidden, seed=seed).fit(
            train, val, epochs=epochs, seed=seed)
    if kind == "SGC":
        return SGCRanker().fit(train)
    if kind == "pair-GBM":
        return PairGBM(seed).fit(train)
    raise ValueError(f"unknown ranker {kind!r}; choose from {RANKER_KINDS}")


@dataclass
class CalibratedRanker:
    kind: str
    data: GraphData                      # base graph the models were trained on
    reducer: Reducer
    models: List[object]
    calibration: List[Tuple[float, float]]
    pair_feature_names: Tuple[str, ...]
    embedder: object = None
    registry: object = None
    act_threshold: float = 0.5           # P(impacted) a chunk needs before the loop may repair it; learned on DEV

    @classmethod
    def train(cls, kind: str, data: GraphData, examples: Sequence[ImpactExample], *, registry=None, embedder=None,
              seeds: Sequence[int] = (0, 1, 2), hidden: int = 64, epochs: int = 40, val_frac: float = 0.2,
              cases: Optional[Sequence[Case]] = None, reducer: Optional[Reducer] = None) -> "CalibratedRanker":
        """Trains on the DEV examples only. cases / reducer: already prepared DEV cases, shared between rankers."""
        names = tuple(examples[0].pair_feature_names)
        reducer = reducer or Reducer.fit(data, 64)
        if cases is None:
            cases = prepare_cases(data, [e for e in examples if e.split == "dev"], reducer=reducer,
                                  embedder=embedder, registry=registry)
        cases = [c for c in cases if c.split == "dev" and c.y.sum() > 0 and (c.y < 1).any()]
        if len(cases) < 5:
            raise ValueError(f"{len(cases)} usable DEV cases — export a larger cross-source dataset")
        models, cal = [], []
        for sd in seeds:
            tr, va = _split(len(cases), val_frac, sd)
            train, val = [cases[i] for i in tr], [cases[i] for i in va]
            m = _fit_one(kind, train, val, seed=sd, hidden=hidden, epochs=epochs)
            models.append(m)
            cal.append(platt(np.concatenate([m.score(c) for c in val]), np.concatenate([c.y for c in val])))
        return cls(kind, data, reducer, models, cal, names, embedder, registry)

    def merged(self, others: Iterable["CalibratedRanker"]) -> "CalibratedRanker":
        """One ensemble from rankers of the same kind trained on the same cases with different seeds."""
        rs = [self, *others]
        if len({r.kind for r in rs}) != 1:
            raise ValueError("cannot merge rankers of different kinds")
        return replace(self, models=[m for r in rs for m in r.models], calibration=[c for r in rs for c in r.calibration])

    def probabilities(self, ex: ImpactExample) -> np.ndarray:
        """P(impacted) for every candidate of a live change."""
        if tuple(ex.pair_feature_names) != self.pair_feature_names:
            raise ValueError("pair features differ from the training export")
        c = prepare_cases(self.data, [ex], reducer=self.reducer, embedder=self.embedder, registry=self.registry)[0]
        return self.case_probabilities(c)

    def case_probabilities(self, c: Case) -> np.ndarray:
        z = np.mean([a * np.asarray(m.score(c), float) + b for m, (a, b) in zip(self.models, self.calibration)],
                    axis=0)
        return 1 / (1 + np.exp(-np.clip(z, -35, 35)))

    # ───────────────────────────── persistence (R-SAGE only) ─────────────────────────────
    def save(self, folder: Path) -> None:
        """Model weights only. The base graph is the export's graph/ folder, passed again to `load`."""
        if self.kind != "R-SAGE":
            raise ValueError("only R-SAGE rankers can be saved")
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        r = self.reducer
        arrays = {"red_mean": r.mean, "red_std": r.std, "red_emb": r.emb_cols, "red_other": r.other_cols,
                  "red_proj": r.proj, "red_mask": r.mask}
        for i, m in enumerate(self.models):
            arrays.update({f"m{i}_{k}": v for k, v in m.P.items()})
            arrays.update({f"m{i}_pf_mean": m.pf_mean, f"m{i}_pf_std": m.pf_std})
        np.savez(folder / "ranker.npz", **arrays)
        (folder / "ranker.json").write_text(json.dumps(
            {"kind": self.kind, "models": len(self.models), "calibration": self.calibration, "nodes": self.data.n,
             "act_threshold": self.act_threshold,
             "pair_feature_names": list(self.pair_feature_names)}, indent=2))

    @classmethod
    def load(cls, folder: Path, data: GraphData, *, registry=None, embedder=None) -> "CalibratedRanker":
        folder = Path(folder)
        meta = json.loads((folder / "ranker.json").read_text())
        if meta["nodes"] != data.n:
            raise ValueError(f"ranker was trained on a graph of {meta['nodes']} nodes, this one has {data.n}")
        with np.load(folder / "ranker.npz", allow_pickle=False) as z:
            reducer = Reducer(z["red_mean"], z["red_std"], z["red_emb"], z["red_other"], z["red_proj"], z["red_mask"])
            models = []
            for i in range(meta["models"]):
                P = {k: z[f"m{i}_{k}"] for k in ("W0", "W", "b1", "V0", "V", "b2", "w1", "w2", "w3", "wp", "b")}
                m = RelSAGE(P["W0"].shape[0], P["wp"].shape[0], hidden=P["W0"].shape[1], R=P["W"].shape[0])
                m.P, m.pf_mean, m.pf_std = P, z[f"m{i}_pf_mean"], z[f"m{i}_pf_std"]
                models.append(m)
        return cls(meta["kind"], data, reducer, models, [tuple(c) for c in meta["calibration"]],
                   tuple(meta["pair_feature_names"]), embedder, registry, meta["act_threshold"])


# ─────────────────────────────── evidence for one change ───────────────────────────────
@dataclass(frozen=True)
class LinkCandidate:
    artifact_id: str
    score: float                        # what the queue is sorted by: probability, or edit-focus without a ranker
    probability: Optional[float]        # None without a ranker
    containment: float
    edit_focus: float


@dataclass(frozen=True)
class LinkEvidence:
    event_id: str
    changed: str
    focus: str                          # the edited sentence (UPDATE) or the new text (CREATE)
    candidates: Tuple[LinkCandidate, ...]        # best first

    def probabilities(self) -> Dict[str, float]:
        return {c.artifact_id: c.probability for c in self.candidates if c.probability is not None}


class CrossSourceLinker:
    """Keeps the link indexes in step with the graph and scores what each change is linked to.

    bm25 is the serving index. It is read here and kept up to date by its owner (MaintenanceWorker does so)."""

    def __init__(self, graph, registry, titles: Mapping[str, str], bm25, *, thresholds=None, retrieval_log=(),
                 ranker: Optional[CalibratedRanker] = None, containment: Optional[ContainmentIndex] = None,
                 anchor: Optional[ContainmentIndex] = None, features: Optional[FeatureBuilder] = None,
                 defer_contested: bool = True):
        from p1_data.thresholds import Thresholds
        self.g, self.bm25, self.ranker = graph, bm25, ranker
        self.th = thresholds or Thresholds()
        self.log = list(retrieval_log)
        self.cidx = containment if containment is not None else ContainmentIndex.from_graph(graph)
        self.aidx = anchor if anchor is not None else ContainmentIndex.from_graph(
            graph, k=1, weighting="idf", max_df=500, min_shingles=3)
        self.fb = features or FeatureBuilder(registry, dict(titles))
        self.act_threshold = ranker.act_threshold if ranker is not None else 0.0
        self.defer_contested = defer_contested      # False only to measure what the rule prevents
        self._evidence: Dict[str, LinkEvidence] = {}

    # ───────────────────────────── index upkeep ─────────────────────────────
    def add_chunk(self, cid: str, at: Optional[datetime] = None) -> int:
        """A chunk that arrived after the batch pass: CONTAINS links to what it copies, then both indexes."""
        self.fb.forget(cid)
        self.aidx.add(cid, self.g.get_node(cid).content)
        return link_new_chunk(self.g, self.cidx, cid, threshold=self.th.containment_edge, at=at)

    def remove_chunk(self, cid: str) -> None:
        self.fb.forget(cid)
        self.cidx.remove(cid)
        self.aidx.remove(cid)

    def refresh(self, ids: Iterable[str]) -> None:
        """Re-index chunks whose text or retrievability changed (the change itself, or a repair)."""
        for cid in ids:
            if not self.g.has_node(cid) or self.g.get_node(cid).artifact_type != "CHUNK":
                continue
            self.remove_chunk(cid)
            n = self.g.get_node(cid)
            if n.retrievable:
                self.cidx.add(cid, n.content)
                self.aidx.add(cid, n.content)

    # ───────────────────────────── ranking ─────────────────────────────
    def observe(self, event: ChangeEvent, old_content: Optional[str], new_content: str) -> LinkEvidence:
        """Score the change. For an UPDATE, call this BEFORE the graph takes the new content."""
        aid = event.source_artifact_id
        focus = (changed_sentence(old_content, new_content) or old_content) if old_content else new_content
        ok = lambda c: self.g.has_node(c) and self.g.get_node(c).retrievable  # noqa: E731
        cont = {e.artifact_id: e.impact_score for e in
                ContainmentEstimator(self.cidx, self.g, threshold=self.th.containment_estimator)
                .estimate(event.event_id, aid)}
        foc = {e.artifact_id: e.impact_score for e in
               EditFocusEstimator(self.bm25, self.g, k=self.th.edit_focus_k).estimate(event.event_id, aid, focus=focus)}
        if self.ranker is None:
            cands = [LinkCandidate(c, foc.get(c, 0.0), None, cont.get(c, 0.0), foc.get(c, 0.0))
                     for c in set(cont) | set(foc) if ok(c)]
        else:
            ex = self._example(event, focus, cont, foc)
            p = self.ranker.probabilities(ex) if ex.candidates else []
            cands = [LinkCandidate(c, float(v), float(v), cont.get(c, 0.0), foc.get(c, 0.0))
                     for c, v in zip(ex.candidates, p) if ok(c)]
        return self.set_evidence(event.event_id, aid, focus, cands)

    def set_evidence(self, event_id: str, changed: str, focus: str, cands: Iterable[LinkCandidate]) -> LinkEvidence:
        ranked = sorted(cands, key=lambda c: (-c.score, -c.edit_focus, -c.containment, c.artifact_id))
        ev = self._evidence[event_id] = LinkEvidence(event_id, changed, focus, tuple(ranked))
        return ev

    def _example(self, event, focus, cont, foc) -> ImpactExample:
        """The training export's features (eval.cross_source_eval.case_candidates), for a live change."""
        aid = event.source_artifact_id
        anc = {e.artifact_id: e.impact_score for e in
               SentenceAnchorEstimator(self.aidx, self.g, threshold=self.th.anchor)
               .estimate(event.event_id, aid, focus=focus)}
        case = SimpleNamespace(case_id=event.event_id, artifact_id=aid, key=("", ""), gold_impacted=())
        cf = self.fb.build(self.g, case, bm25=self.bm25, retrieval_log=self.log,
                           extra_candidates=set(cont) | set(foc) | set(anc), ignore_link_edges=True)
        cols = [k for k, n in enumerate(cf.names) if n in CONTENT_FEATURES]
        feats = [[float(cf.X[r, k]) for k in cols] + [cont.get(c, 0.0), anc.get(c, 0.0), foc.get(c, 0.0)]
                 for r, c in enumerate(cf.candidates)]
        base = self.ranker.data.ids
        known = self.ranker.data.index
        new = [n.artifact_id for n in self.g.nodes("CHUNK", retrievable_only=True) if n.artifact_id not in known]
        if aid not in known and aid not in new:
            new.append(aid)
        rows = set(new)
        cands = [(c, f) for c, f in zip(cf.candidates, feats) if c in known or c in rows]
        nodes, edges = case_extension(self.g, base, new)
        return ImpactExample(event.event_id, "live", event.change_type, aid, [c for c, _ in cands], [0] * len(cands),
                             [f for _, f in cands], [cf.names[k] for k in cols] + ["containment", "anchor", "edit_focus"],
                             nodes, edges)

    def evidence(self, event_id: str) -> Optional[LinkEvidence]:
        return self._evidence.get(event_id)

    def forget(self, event_id: str) -> None:
        self._evidence.pop(event_id, None)

    # ───────────────────────────── link-conditioned facts ─────────────────────────────
    def stale_facts(self, event_id: str, replaced: Sequence[Fact], extractor) -> List[Fact]:
        """Facts of linked chunks that restate a value this change replaced (`replaced` = the old facts).
        With a ranker, only candidates with P(impacted) >= act_threshold are read."""
        ev = self._evidence.get(event_id)
        if ev is None:
            return []
        out: List[Fact] = []
        for c in ev.candidates:
            if c.artifact_id == ev.changed or (c.probability is not None and c.probability < self.act_threshold):
                continue
            node = self.g.get_node(c.artifact_id)
            known = {f.key for f in self.g.facts_for(c.artifact_id)}
            for old in replaced:
                if old.key in known or old.value_type == "TEXT":
                    continue                        # already comparable: the ordinary path handles it
                hit = next((f for f in extractor.extract(node.content, artifact_id=c.artifact_id,
                                                         source_id=node.source_id, domain=node.domain,
                                                         t_created=node.t_created, subject_hint=old.subject)
                            if f.key == old.key and same_value(f, old)), None)
                if hit is not None:
                    out.append(replace(hit, fact_id=f"{hit.fact_id}@link:{event_id}"))
        return out


def same_value(a: Fact, b: Fact) -> bool:
    if a.value_type != b.value_type:
        return False
    if a.value_type == "NUMERIC" and a.numeric_value is not None and b.numeric_value is not None:
        return a.unit == b.unit and abs(a.numeric_value - b.numeric_value) <= VALUE_TOL * max(
            abs(a.numeric_value), abs(b.numeric_value), 1.0)
    return a.value.strip().lower() == b.value.strip().lower()
