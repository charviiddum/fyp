"""
p2_estimation/lgbm_estimator.py — supervised impact estimator (handoff §7 L5 'LightGBM', baseline B9).

P(impacted | change, candidate chunk), trained on mutation-engine gold labels.

Backend: LightGBM (Ke et al., 2017, NeurIPS) when installed (`python -m pip install lightgbm`); otherwise
scikit-learn's HistGradientBoostingClassifier — the same histogram-based gradient-boosted-tree family.
Report which backend produced a number (`model.backend`).

Candidates per change are the UNION of what the unsupervised estimators propose (TRACE, PPR, BM25 top-k,
co-retrieval, semantic if available). Candidates are never generated from the fact index: FACT_LEVEL gold is
"chunks holding the same (subject, attribute, value)", so generating candidates — or features — from that
would restate the label.

Features (handoff §7 L5 list, adapted):
  trace, trace_hops, ppr, bm25, coret, cosine            estimator scores (cosine: dense if given, else hashing)
  same_source, same_doc, same_domain, cand_tier, tier_gap   provenance
  title_sim                                                 sibling-document evidence
  same_attr, same_key   (FACT features — reported WITH and WITHOUT; the label-defining same-VALUE test is
                         never a feature. Corpus E1: on a corpus with ~no natural conflicts, same (subject, attribute)
                         almost implies same value, so same_key restates the FACT_LEVEL label — report B9_nofact.)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from contracts.models import LINK_EDGES

BASE_FEATURES = ("trace", "trace_hops", "ppr", "bm25", "coret", "cosine", "same_source", "same_doc",
                 "same_domain", "cand_tier", "tier_gap", "title_sim")
# Content-only: estimator scores, no provenance and no fact features. INJECTED corpus run: after the same_doc fix the
# model leaned on cand_tier / title_sim / same_source — the mutation engine plants every copy in Slack/Gmail with no
# title, so provenance identifies planted copies by the PROTOCOL, not by content. B9_content isolates genuine learning.
CONTENT_FEATURES = ("trace", "trace_hops", "ppr", "bm25", "coret", "cosine")
FACT_FEATURES = ("same_attr", "same_key")


def _doc(cid: str) -> str:
    """SPLIT key only. A planted copy 'inj:<chunk>:n:i' is assigned to the document it was copied from, so the
    document-level split keeps it on the same side as its source. NEVER use this for features (see _real_doc)."""
    if cid.startswith(("inj:", "xs:")):            # planted copies (Phase 1 INJECTED, Phase 2 cross-source)
        cid = cid.split(":")[1]
    return cid.split("#c")[0]


def _real_doc(cid: str) -> str:
    """Document a chunk actually lives in (a planted copy lives in its own chat document). Corpus E1 run: using
    _doc for the same_doc / title_sim FEATURES made same_doc = 1 exactly for the planted copies of the changed chunk
    — the INJECTED gold — so the feature restated the label (importance 0.79)."""
    return cid.split("#c")[0]


@dataclass
class CaseFeatures:
    case_id: str
    candidates: List[str]
    X: np.ndarray
    y: np.ndarray
    names: Tuple[str, ...]


class FeatureBuilder:
    def __init__(self, registry, titles: Dict[str, str], *, embed=None, bm25_k: int = 50):
        from p2_estimation.erb_lexicon import title_similarity
        from serving.dense import HashEmbedder
        self.reg, self.titles, self.bm25_k = registry, titles, bm25_k
        self.embed = embed or HashEmbedder()
        self._title_sim = title_similarity
        self._vec: Dict[str, np.ndarray] = {}

    def forget(self, cid: str) -> None:
        """Drop a chunk's cached vector after its text changed."""
        self._vec.pop(cid, None)

    def _tier(self, graph, cid: str) -> int:
        src = self.reg.source(graph.get_node(cid).source_id) if graph.has_node(cid) else None
        return src.authority_tier if src else 9

    def _cos(self, a_text: str, b_id: str, b_text: str, a_vec: np.ndarray) -> float:
        v = self._vec.get(b_id)
        if v is None:
            v = self._vec[b_id] = self.embed.encode([b_text])[0]
        return float(np.dot(a_vec, v))

    def build(self, graph, case, *, bm25, retrieval_log, gold: Optional[set] = None, keep_docs: Optional[set] = None,
              semantic=None, extra_candidates=None, ignore_link_edges: bool = False) -> CaseFeatures:
        """extra_candidates: chunk ids proposed by other generators (Phase 2 linkers) to score as well; they get
        the same features as every other candidate. Default None = Phase 1 pool, unchanged.
        ignore_link_edges: TRACE / PPR do not walk Phase 2 link edges. The rankers were trained on features computed
        before a copy's links existed, so a live graph that already holds those links must hide them here."""
        from p3_optimization.impact import (DEFAULT_TYPE_WEIGHTS, CoRetrievalEstimator, PPREstimator,
                                            TraceEstimator)
        tw = {**DEFAULT_TYPE_WEIGHTS, **{t: 0.0 for t in LINK_EDGES}} if ignore_link_edges else None
        aid = case.artifact_id
        changed = graph.get_node(aid)
        trace = {e.artifact_id: e for e in TraceEstimator(graph, type_weights=tw).estimate(case.case_id, aid)}
        ppr = {e.artifact_id: e.impact_score for e in
               PPREstimator(graph, type_weights=tw).estimate(case.case_id, aid)}
        hits = [(d, sc) for d, sc in bm25.search(changed.content, self.bm25_k + 1) if d != aid]
        top = max((sc for _, sc in hits), default=0.0) or 1.0
        bm = {d: sc / top for d, sc in hits}
        co = {e.artifact_id: e.impact_score for e in CoRetrievalEstimator(retrieval_log, graph).estimate(case.case_id, aid)}
        sem = ({e.artifact_id: e.impact_score for e in semantic.estimate(case.case_id, aid)} if semantic else {})
        cands = set(trace) | set(ppr) | set(bm) | set(co) | set(sem) | set(extra_candidates or ())
        cands = sorted(c for c in cands if c != aid and graph.has_node(c) and graph.get_node(c).artifact_type == "CHUNK"
                       and (keep_docs is None or _doc(c) in keep_docs))
        self.last_candidate_count = len(cands)
        key_attr = case.key[1]
        a_vec = self.embed.encode([changed.content])[0]
        t_aid = self._tier(graph, aid)
        rows = []
        for c in cands:
            node = graph.get_node(c)
            facts = graph.facts_for(c)
            te = trace.get(c)
            t_c = self._tier(graph, c)
            rows.append([
                te.impact_score if te else 0.0, te.evidence.get("hops", 9.0) if te else 9.0, ppr.get(c, 0.0),
                bm.get(c, 0.0), co.get(c, 0.0),
                sem.get(c) if c in sem else self._cos(changed.content, c, node.content, a_vec),
                float(node.source_id == changed.source_id), float(_real_doc(c) == _real_doc(aid)),
                float(node.domain == changed.domain), float(t_c), float(t_c - t_aid),
                self._title_sim(self.titles.get(_real_doc(c), _real_doc(c)),
                                self.titles.get(_real_doc(aid), _real_doc(aid))),
                float(any(f.attribute == key_attr for f in facts)), float(any(f.key == case.key for f in facts)),
            ])
        X = np.array(rows, dtype=np.float32) if rows else np.zeros((0, len(BASE_FEATURES) + len(FACT_FEATURES)))
        gold = gold if gold is not None else set(case.gold_impacted)
        y = np.array([1 if c in gold else 0 for c in cands], dtype=np.int8)
        return CaseFeatures(case.case_id, cands, X, y, BASE_FEATURES + FACT_FEATURES)


@dataclass
class ImpactModel:
    use_fact_features: bool = True
    seed: int = 42
    content_only: bool = False
    backend: str = ""
    model: object = None
    feature_names: Tuple[str, ...] = field(default_factory=tuple)

    def _cols(self, names: Sequence[str]) -> List[int]:
        keep = CONTENT_FEATURES if self.content_only else BASE_FEATURES + (FACT_FEATURES if self.use_fact_features else ())
        return [i for i, n in enumerate(names) if n in keep]

    def fit(self, cases: Sequence[CaseFeatures]) -> "ImpactModel":
        X = np.vstack([c.X for c in cases if len(c.y)])
        y = np.concatenate([c.y for c in cases if len(c.y)])
        if y.sum() == 0 or y.sum() == len(y):
            raise ValueError("training labels are all one class — need more / different mutation cases")
        cols = self._cols(cases[0].names)
        self.feature_names = tuple(cases[0].names[i] for i in cols)
        X = X[:, cols]
        try:
            import lightgbm as lgb
            self.model = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                                            class_weight="balanced", random_state=self.seed, verbose=-1)
            self.backend = "lightgbm"
        except (ImportError, OSError):     # OSError: lightgbm installed but its native lib (e.g. macOS
                                           # libomp) is missing -> fall back instead of crashing
            from sklearn.ensemble import HistGradientBoostingClassifier
            self.model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced",
                                                        random_state=self.seed)
            self.backend = "sklearn-histgb"
        self.model.fit(X, y)
        self.n_train_rows, self.n_train_pos = int(len(y)), int(y.sum())
        return self

    def predict(self, case: CaseFeatures) -> Dict[str, float]:
        if not len(case.candidates):
            return {}
        p = self.model.predict_proba(case.X[:, self._cols(case.names)])[:, 1]
        return {c: float(v) for c, v in zip(case.candidates, p)}

    def importances(self, cases: Sequence[CaseFeatures], n_repeats: int = 5) -> Dict[str, float]:
        """Permutation importance on held-out cases (backend-independent): drop in average precision."""
        from sklearn.inspection import permutation_importance
        X = np.vstack([c.X for c in cases if len(c.y)])[:, self._cols(cases[0].names)]
        y = np.concatenate([c.y for c in cases if len(c.y)])
        if y.sum() == 0:
            return {}
        r = permutation_importance(self.model, X, y, scoring="average_precision", n_repeats=n_repeats,
                                   random_state=self.seed)
        return {n: round(float(m), 4) for n, m in sorted(zip(self.feature_names, r.importances_mean),
                                                         key=lambda t: -t[1])}
