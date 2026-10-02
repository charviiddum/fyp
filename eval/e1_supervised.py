"""
eval/e1_supervised.py — E1 with the supervised estimator (B9), document-level split (handoff §7 L5, §10.1).

Documents are split ONCE into disjoint train / test sets (deterministic hash). Training cases are mutations
of facts in train documents, with candidates restricted to train documents; test cases likewise on test
documents. No chunk seen in training appears in test.

All estimators are scored on the SAME test candidate pool (union of TRACE, PPR, BM25 top-k, co-retrieval,
cosine), so differences come from ranking, not from what each estimator happens to propose. Gold chunks
outside the pool count as misses for everyone.
"""
from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np

from p1_data.mutation_engine import MutationEngine
from p2_estimation.erb_lexicon import erb_extractor
from p2_estimation.lgbm_estimator import FeatureBuilder, ImpactModel, _doc
from p3_optimization.impact import compute_impact_metrics


def split_documents(doc_ids, train_share: float = 0.7, salt: str = "e1-doc-split"):
    train, test = set(), set()
    for d in sorted(doc_ids):
        h = int(hashlib.sha1(f"{salt}:{d}".encode()).hexdigest(), 16) % 10_000
        (train if h < train_share * 10_000 else test).add(d)
    return train, test


def _cases(s, facts, n, mode, at, seed, keep_docs, fb: FeatureBuilder):
    rng = random.Random(seed)
    out = []
    for i, f0 in enumerate(rng.sample(facts, min(n, len(facts)))):
        g = s.graph.fork()
        eng = MutationEngine(g, seed=seed * 1000 + i, extractor=erb_extractor(s.whitelist))
        case = eng.make_case(g.get_fact(f0.fact_id), mode=mode, at=at, effective=at)
        for inj in case.injected:                     # planted copies must be retrievable by BM25 for this case
            s.bm25.update(inj, g.get_node(inj).content)
        gold = {a for a in case.gold_impacted if g.has_node(a) and g.get_node(a).artifact_type == "CHUNK"
                and _doc(a) in keep_docs}
        cf = fb.build(g, case, bm25=s.bm25, retrieval_log=s.exposure_log, gold=gold, keep_docs=keep_docs)
        for inj in case.injected:
            s.bm25.remove(inj)
        out.append((cf, gold, tuple(i for i in case.injected if _doc(i) in keep_docs)))
    return out


def run_e1_supervised(s, n_train: int, n_test: int, *, mode: str, at: datetime, seed: int = 7,
                      train_share: float = 0.7, embed=None) -> Dict[str, object]:
    train_docs, test_docs = split_documents(s.titles, train_share)
    fb = FeatureBuilder(s.registry, s.titles, embed=embed)
    pool = MutationEngine(s.graph, seed=seed).candidates(require_copies=(mode == "FACT_LEVEL"))
    tr_pool = [f for f in pool if _doc(f.artifact_id) in train_docs]
    te_pool = [f for f in pool if _doc(f.artifact_id) in test_docs]
    train = _cases(s, tr_pool, n_train, mode, at, seed, train_docs, fb)
    test = _cases(s, te_pool, n_test, mode, at, seed + 1, test_docs, fb)
    train_cf = [cf for cf, _, _ in train if len(cf.y)]
    models = {}
    for name, use_fact, content in (("B9_LGBM", True, False), ("B9_LGBM_nofact", False, False),
                                    ("B9_LGBM_content", False, True)):
        try:
            models[name] = ImpactModel(use_fact_features=use_fact, content_only=content, seed=seed).fit(train_cf)
        except ValueError as e:
            models[name] = None
            models[f"{name}_error"] = str(e)
    idx = {n: i for i, n in enumerate(train_cf[0].names)} if train_cf else {}
    agg = defaultdict(list)
    test_chunks = sorted(n.artifact_id for n in s.graph.nodes("CHUNK") if _doc(n.artifact_id) in test_docs)
    for cf, gold, injected in test:
        if not gold:
            continue
        cols = {"B7_TRACE": "trace", "B8_PPR": "ppr", "B4_BM25": "bm25", "B5_CORET": "coret", "B6_COSINE": "cosine"}
        # B1 = every chunk of THIS case's graph in the test documents (incl. its planted copies)
        preds = {"B0_NONE": {}, "B1_ALL": {c: 1.0 for c in list(test_chunks) + list(injected)}}
        for name, col in cols.items():
            v = cf.X[:, idx[col]] if len(cf.candidates) else np.zeros(0)
            top = float(v.max()) if len(v) and v.max() > 0 else 1.0
            preds[name] = {c: float(x) / top for c, x in zip(cf.candidates, v) if x > 0}
        for name in ("B9_LGBM", "B9_LGBM_nofact", "B9_LGBM_content"):
            if models.get(name) is not None:
                preds[name] = models[name].predict(cf)
        for name, p in preds.items():
            agg[name].append(compute_impact_metrics(p, gold, threshold=0.5, budget=len(gold)))
    metrics = {name: {k: round(sum(m[k] for m in ms) / len(ms), 4) for k in ms[0]} | {"n_cases": len(ms)}
               for name, ms in agg.items() if ms}
    test_cf = [cf for cf, gold, _ in test if len(cf.y)]
    out = {"metrics": metrics, "split": {"train_docs": len(train_docs), "test_docs": len(test_docs)},
           "train_cases": len(train_cf), "test_cases_with_gold": sum(1 for _, g, _ in test if g),
           "candidate_recall": round(float(np.mean([len(set(cf.candidates) & g) / len(g) for cf, g, _ in test if g]))
                                     if any(g for _, g, _ in test) else 0.0, 4)}
    for name in ("B9_LGBM", "B9_LGBM_nofact", "B9_LGBM_content"):
        m = models.get(name)
        if m is not None:
            out[f"{name}_backend"] = m.backend
            out[f"{name}_train_rows"] = m.n_train_rows
            out[f"{name}_train_positives"] = m.n_train_pos
            out[f"{name}_importance"] = m.importances(test_cf) if test_cf else {}
        elif f"{name}_error" in models:
            out[f"{name}_error"] = models[f"{name}_error"]
    return out
