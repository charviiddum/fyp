"""
p3_optimization/calibration.py — fit the decision parameters from labelled resolutions (roadmap step 5).

Inputs are the resolution records the policy logs (`ChangeOutcome.decisions`), labelled with the truth the
mutation engine knows: in FACT_LEVEL / INJECTED the truth is the NEW value of the change; in the adversarial
modes it is the OLD value (the planted edit is wrong). Only conflicts on the mutated key with exactly one side
holding the truth are labelable.

  priority weights  RankNet on (truth side, other side) feature pairs (Burges et al., 2005)
  trust beta        logistic regression of "the chosen winner holds the truth" on the four trust components
  evaluation        resolution accuracy (does w·x rank the truth side first?) and trust Brier / ECE —
                    BEFORE (defaults) and AFTER (fitted), on HELD-OUT decisions

Caveat to state in the report: labels come from the mutation design. Training only on legitimate updates teaches
"the newest edit wins", which is exactly what the attacks exploit — so mix modes, and report the mix.
"""
from __future__ import annotations

from collections import Counter
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from p3_optimization.priority_resolver import FEATURES, PriorityWeights, fit_priority_weights
from p3_optimization.trust_scorer import TrustModel, brier, ece


def label_decisions(decisions: Sequence[dict], *, key: Sequence[str], truth: str,
                    same: Callable[[str, str], bool], meta: Optional[dict] = None) -> List[dict]:
    out = []
    for d in decisions:
        if tuple(d["key"]) != tuple(key):
            continue
        a_true, b_true = same(d["a"]["value"], truth), same(d["b"]["value"], truth)
        if a_true == b_true:                     # neither or both hold the truth: not labelable
            continue
        winner_is_a = d["winner"] == d["a"]["artifact"]
        out.append({**d, "a_true": a_true, "b_true": b_true,
                    "winner_correct": bool(a_true if winner_is_a else b_true), **(meta or {})})
    return out


def _pairs(labelled: Sequence[dict]):
    return [((d["a"] if d["a_true"] else d["b"])["features"], (d["b"] if d["a_true"] else d["a"])["features"])
            for d in labelled]


def resolution_accuracy(labelled: Sequence[dict], weights: PriorityWeights) -> float:
    if not labelled:
        return float("nan")
    w = weights.as_array()
    hits = 0
    for d in labelled:
        sa, sb = float(np.dot(w, d["a"]["features"])), float(np.dot(w, d["b"]["features"]))
        a_wins = sa > sb or (sa == sb and d["winner"] == d["a"]["artifact"])     # ties: keep the logged choice
        hits += int(a_wins == d["a_true"])
    return hits / len(labelled)


def trust_probs(labelled: Sequence[dict], model: TrustModel) -> List[float]:
    return [model.score("x", **dict(zip(("reliability", "agreement", "history", "evidence_density"),
                                        d["trust_components"]))).value for d in labelled]


def mode_balanced_weights(rows: Sequence[dict]) -> List[float]:
    """Each mode contributes equally in total, whatever its sample count."""
    n = Counter(d.get("mode", "?") for d in rows)
    return [1.0 / n[d.get("mode", "?")] for d in rows]


def auc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """ROC AUC by ranks (ties averaged): P(score of a correct decision > score of an incorrect one).
    0.5 = trust carries no information about whether the resolution is right."""
    s, y = np.asarray(scores, float), np.asarray(labels, int)
    pos, neg = int(y.sum()), int(len(y) - y.sum())
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[order[j + 1]] == s[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def fit(train: Sequence[dict], *, balance_modes: bool = True) -> Dict[str, object]:
    """balance_modes: without it, the abundant legitimate-update decisions teach 'the newest edit wins' (recency
    weight 0.69 on the synthetic smoke) and the rare attack decisions — where authority must outrank recency —
    are drowned out. Both regimes are satisfiable by one linear rule when authority > recency."""
    if len(train) < 10:
        raise ValueError(f"only {len(train)} labelled decisions — collect more (more cases / seeds / modes)")
    sw = mode_balanced_weights(train) if balance_modes else None
    weights = fit_priority_weights(_pairs(train), sample_weight=sw)
    y = np.array([int(d["winner_correct"]) for d in train])
    X = np.array([d["trust_components"] for d in train], float)
    trust = TrustModel().fit(X, y) if 0 < y.sum() < len(y) else TrustModel()
    return {"priority_weights": weights, "trust": trust, "n_train": len(train),
            "train_modes": dict(Counter(d.get("mode", "?") for d in train)),
            "trust_fitted": bool(0 < y.sum() < len(y)), "balance_modes": balance_modes}


def evaluate(test: Sequence[dict], *, weights: PriorityWeights, trust: TrustModel) -> Dict[str, object]:
    y = [int(d["winner_correct"]) for d in test]
    p = trust_probs(test, trust)
    by_mode = {}
    for m in sorted({d.get("mode", "?") for d in test}):
        sub = [d for d in test if d.get("mode", "?") == m]
        tp = trust_probs(sub, trust)
        by_mode[m] = {"n": len(sub), "resolution_accuracy": round(resolution_accuracy(sub, weights), 4),
                      "winner_correct_rate": round(sum(d["winner_correct"] for d in sub) / len(sub), 4),
                      "trust_mean": round(float(np.mean(tp)), 4),
                      "trust_quartiles": [round(float(q), 3) for q in np.percentile(tp, [25, 50, 75])],
                      "share_below_0.4": round(float(np.mean(np.asarray(tp) < 0.4)), 4)}
    from p3_optimization.trust_scorer import reliability_diagram
    return {"n": len(test), "resolution_accuracy": round(resolution_accuracy(test, weights), 4),
            "trust_brier": round(brier(p, y), 4), "trust_ece": round(ece(p, y), 4),
            "trust_auc": round(auc(p, y), 4), "trust_distinct_values": len({round(v, 4) for v in p}),
            "reliability_diagram": reliability_diagram(p, y, bins=5),
            "winner_correct_rate": round(sum(y) / len(y), 4) if y else float("nan"), "by_mode": by_mode}


def weights_dict(w: PriorityWeights) -> Dict[str, float]:
    return dict(zip(FEATURES, (round(float(v), 4) for v in w.as_array())))
