"""
eval/contradoc.py — calibrate the NLI contradiction threshold on ContraDoc (Li et al., NAACL 2024,
arXiv:2311.09182; data: github.com/ddhruvkr/CONTRADOC, ContraDoc.json, Apache-2.0).

ContraDoc: 449 self-contradictory and 442 clean documents (news, Wikipedia, stories). For each contradictory
document: `evidence` (the sentence that introduces the contradiction), optional `ref sentences` (the sentences
it contradicts), `contra_type` (list), `scope` (global / local / intra), `contra_plug` (Insert / Replace).

Sentence-pair task used here (the conflict detector compares claim pairs):
  positive   (evidence, ref sentence) for every ref sentence; documents without ref sentences are skipped
             and counted (they cannot be turned into pairs without guessing)
  negative   pairs of sentences from CLEAN documents, sampled within the same document (same shape as the
             positives). Other sentences of contradictory documents are NOT used as negatives: some may
             contradict the evidence implicitly.
Split by DOCUMENT (deterministic hash): calibration half picks the threshold by F1; test half reports P/R/F1,
AUC, and recall by contradiction type and scope.
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from p2_estimation.chunker import split_sentences


@dataclass(frozen=True)
class Pair:
    doc_id: str
    a: str
    b: str
    label: int                       # 1 = contradiction
    contra_type: Tuple[str, ...] = ()
    scope: Tuple[str, ...] = ()


def load_contradoc(path) -> Dict[str, Dict[str, dict]]:
    data = json.loads(Path(path).read_text())
    if not {"pos", "neg"} <= set(data):
        raise ValueError(f"{path}: expected top-level 'pos' and 'neg' (ContraDoc.json format)")
    return data


def _as_tuple(v) -> Tuple[str, ...]:
    """The README documents `scope` as a string, but the released ContraDoc.json stores it (and may store other
    fields) as a LIST — accept a string, a list, or nothing."""
    if v is None or v == "":
        return ()
    if isinstance(v, str):
        return (v,)
    return tuple(str(x) for x in v if x not in (None, ""))


def _refs(rec: dict) -> List[str]:
    r = rec.get("ref sentences") or rec.get("ref_sentences") or []
    return [r] if isinstance(r, str) else [x for x in r if isinstance(x, str) and x.strip()]


def build_pairs(data, *, neg_per_doc: int = 3, seed: int = 13, min_tokens: int = 5) -> Tuple[List[Pair], Dict]:
    rng = random.Random(seed)
    pairs, stats = [], defaultdict(int)
    for did, rec in sorted(data["pos"].items()):
        evs, refs = [e.strip() for e in _as_tuple(rec.get("evidence")) if e.strip()], _refs(rec)
        if not evs or not refs:
            stats["pos_docs_without_refs"] += 1
            continue
        ct, sc = _as_tuple(rec.get("contra_type")), _as_tuple(rec.get("scope"))
        for ev in evs:
            for r in refs:
                if r.strip() != ev:
                    pairs.append(Pair(f"pos:{did}", ev, r.strip(), 1, ct, sc))
                    stats["positives"] += 1
    for did, rec in sorted(data["neg"].items()):
        sents = [s for s in split_sentences(rec.get("text", "")) if len(s.split()) >= min_tokens]
        if len(sents) < 2:
            stats["neg_docs_too_short"] += 1
            continue
        seen = set()
        for _ in range(neg_per_doc * 4):
            if len(seen) >= neg_per_doc:
                break
            i, j = sorted(rng.sample(range(len(sents)), 2))
            if (i, j) in seen:
                continue
            seen.add((i, j))
            pairs.append(Pair(f"neg:{did}", sents[i], sents[j], 0))
            stats["negatives"] += 1
    return pairs, dict(stats)


def split_by_document(pairs: Sequence[Pair], share: float = 0.5, salt: str = "contradoc") -> Tuple[List[Pair], List[Pair]]:
    cal, test = [], []
    for p in pairs:
        h = int(hashlib.sha1(f"{salt}:{p.doc_id}".encode()).hexdigest(), 16) % 10_000
        (cal if h < share * 10_000 else test).append(p)
    return cal, test


def _prf(scores, labels, thr) -> Dict[str, float]:
    pred = scores >= thr
    tp = int((pred & (labels == 1)).sum())
    fp = int((pred & (labels == 0)).sum())
    fn = int((~pred & (labels == 1)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
            "tp": tp, "fp": fp, "fn": fn}


def calibrate(scores: np.ndarray, labels: np.ndarray, grid: Optional[Sequence[float]] = None) -> Dict[str, object]:
    # Corpus run: the F1-optimal threshold was 0.95, the TOP of the old 0.05-0.95 grid — under-tuned. The grid
    # now extends to 0.999 and adds score quantiles, and a boundary hit is flagged in the result.
    if grid is None:
        base = [round(x, 3) for x in np.linspace(0.05, 0.95, 37)] + [0.96, 0.97, 0.98, 0.985, 0.99, 0.995, 0.998, 0.999]
        qs = [round(float(q), 4) for q in np.quantile(scores, np.linspace(0.5, 0.995, 25))] if len(scores) else []
        grid = sorted(set(base) | set(qs))
    grid = list(grid)
    rows = [{"threshold": t, **_prf(scores, labels, t)} for t in grid]
    best = max(rows, key=lambda r: (r["f1"], r["precision"], -r["threshold"]))
    at_edge = best["threshold"] in (min(grid), max(grid))
    return {"threshold": best["threshold"], "calibration": best, "curve": rows, "threshold_at_grid_edge": at_edge}


def evaluate(pairs: Sequence[Pair], scores: np.ndarray, threshold: float) -> Dict[str, object]:
    from p3_optimization.calibration import auc
    labels = np.array([p.label for p in pairs])
    out = {"n": len(pairs), "positives": int(labels.sum()), **_prf(scores, labels, threshold),
           "auc": round(auc(scores, labels), 4)}
    by_type, by_scope = defaultdict(list), defaultdict(list)
    for p, s in zip(pairs, scores):
        if p.label == 1:
            for t in p.contra_type or ("unknown",):
                by_type[t].append(s >= threshold)
            for sc in p.scope or ("unknown",):
                by_scope[sc].append(s >= threshold)
    out["recall_by_type"] = {t: {"n": len(v), "recall": round(sum(v) / len(v), 4)} for t, v in sorted(by_type.items())}
    out["recall_by_scope"] = {t: {"n": len(v), "recall": round(sum(v) / len(v), 4)} for t, v in sorted(by_scope.items())}
    return out


def run_contradoc(path, scorer, *, neg_per_doc: int = 3, seed: int = 13) -> Dict[str, object]:
    data = load_contradoc(path)
    pairs, stats = build_pairs(data, neg_per_doc=neg_per_doc, seed=seed)
    cal, test = split_by_document(pairs)
    s_cal = scorer.score_pairs([(p.a, p.b) for p in cal])
    s_test = scorer.score_pairs([(p.a, p.b) for p in test])
    c = calibrate(s_cal, np.array([p.label for p in cal]))
    return {"scorer": getattr(scorer, "name", type(scorer).__name__), "pair_stats": stats,
            "calibration_pairs": len(cal), "test_pairs": len(test), "threshold": c["threshold"],
            "threshold_at_grid_edge": c["threshold_at_grid_edge"],
            "calibration": c["calibration"], "curve": c["curve"], "test": evaluate(test, s_test, c["threshold"])}
