"""
eval/gnn_eval.py — does the typed graph help rank impacted chunks? (Phase 2, P2-5)

Train on the DEV split of the cross-source benchmark (train documents, VERBATIM + REWORDED copies), test on HELDOUT
(test documents, all four copy styles, two of them unseen). Every model ranks the same candidate pool per case.

Rankers:
  single pair scores      edit_focus, bm25, trace, containment, ppr (no training)
  pair-LR / pair-GBM      logistic regression / gradient boosting on the pair features (LightGBM-style baseline)
  SGC (graph only)        SGC pair features without the pair scores
  SGC                     SGC pair features + pair scores
  R-SAGE                  relational GraphSAGE + pair scores, mean over training seeds
  planted-probe           1 if the candidate is a planted benchmark node. A SHORTCUT CHECK, not a model: if it
                          scores high, "is new" alone separates positives and the benchmark needs harder negatives.

Metrics per case: AP, nDCG@10, R-precision, and AP on NATURAL candidates only (planted nodes removed), which no
benchmark shortcut can inflate. 95% CIs: paired bootstrap over held-out cases.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from p2_estimation.gnn import (Case, Reducer, RelSAGE, SGCRanker, average_precision, ndcg_at, prepare_cases,
                               r_precision)
from p2_estimation.graph_dataset import RELATIONS, GraphData, load_examples

SINGLE_SCORES = ("edit_focus", "bm25", "trace", "containment", "ppr")


def pick_embedder(data: GraphData):
    from serving.dense import HashEmbedder, STEmbedder
    dim = sum(1 for n in data.feature_names if n.startswith("emb_"))
    return HashEmbedder(dim) if dim != 384 else STEmbedder()


def case_metrics(s: np.ndarray, c: Case) -> Dict[str, float]:
    nat = ~c.planted
    return {"AP": average_precision(s, c.y), "nDCG@10": ndcg_at(s, c.y), "R-prec": r_precision(s, c.y),
            "AP_natural": average_precision(s[nat], c.y[nat]) if nat.any() and (c.y[nat] < 1).any() else np.nan}


def _summ(rows: List[Dict[str, float]]) -> Dict[str, Optional[float]]:
    out = {}
    for k in ("AP", "nDCG@10", "R-prec", "AP_natural"):
        v = np.array([r[k] for r in rows], dtype=np.float64)
        v = v[~np.isnan(v)]
        out[k] = round(float(v.mean()), 4) if len(v) else None
    out["cases"] = len(rows)
    return out


def paired_ci(a: Sequence[float], b: Sequence[float], seed: int = 0, n: int = 2000) -> List[float]:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    ok = ~(np.isnan(a) | np.isnan(b))
    d = a[ok] - b[ok]
    if len(d) == 0:
        return [float("nan")] * 3
    bs = np.random.default_rng(seed).choice(d, size=(n, len(d)), replace=True).mean(axis=1)
    return [round(float(d.mean()), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]


def _fit_pair(kind: str, train: Sequence[Case], seed: int):
    X = np.vstack([c.pf for c in train])
    y = np.concatenate([c.y for c in train])
    if kind == "lr":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        m = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)).fit(X, y)
        return lambda c: m.decision_function(c.pf)
    from sklearn.ensemble import HistGradientBoostingClassifier
    m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, class_weight="balanced",
                                       random_state=seed).fit(X, y)
    return lambda c: m.predict_proba(c.pf)[:, 1]


def _split_dev(dev: Sequence[Case], val_frac: float, seed: int):
    idx = np.random.default_rng(seed).permutation(len(dev))
    k = max(1, int(round(val_frac * len(dev)))) if len(dev) > 4 else 0
    return [dev[i] for i in idx[k:]], [dev[i] for i in idx[:k]]


def train_rankers(dev: Sequence[Case], *, names: Sequence[str], hidden: int, epochs: int, seeds: Sequence[int],
                  val_frac: float = 0.2, verbose: bool = False, lr: float = 1e-2,
                  weight_decay: float = 1e-2) -> Dict[str, Callable[[Case], np.ndarray]]:
    """Returns {ranker name: score function}. R-SAGE averages the per-case score over seeds."""
    rankers: Dict[str, Callable[[Case], np.ndarray]] = {}
    for nm in SINGLE_SCORES:
        if nm in names:
            j = list(names).index(nm)
            rankers[nm] = (lambda j: (lambda c: c.pf[:, j]))(j)
    rankers["planted-probe"] = lambda c: c.planted.astype(np.float64)
    rankers["pair-LR"] = _fit_pair("lr", dev, 0)
    rankers["pair-GBM"] = _fit_pair("gbm", dev, 0)
    rankers["SGC (graph only)"] = SGCRanker(use_pair_features=False).fit(dev).score
    rankers["SGC"] = SGCRanker().fit(dev).score
    models = []
    for sd in seeds:
        tr, va = _split_dev(dev, val_frac, sd)
        m = RelSAGE(dev[0].X1.shape[1], dev[0].pf.shape[1], hidden=hidden, seed=sd, lr=lr,
                    weight_decay=weight_decay)
        m.fit(tr, va, epochs=epochs, seed=sd, verbose=verbose)
        models.append(m)

    def sage(c: Case) -> np.ndarray:
        z = [m.score(c) for m in models]
        return np.mean([(x - x.mean()) / (x.std() + 1e-8) for x in z], axis=0)
    rankers["R-SAGE"] = sage
    rankers["_sage_models"] = models          # type: ignore[assignment]
    return rankers


def evaluate(rankers: Dict[str, Callable], test: Sequence[Case]) -> Dict[str, object]:
    per: Dict[str, List[Dict[str, float]]] = {}
    for nm, f in rankers.items():
        if nm.startswith("_"):
            continue
        per[nm] = [case_metrics(np.asarray(f(c), np.float64), c) for c in test]
    attacks = sorted({c.attack for c in test})
    table = {nm: {"all": _summ(rows), **{a: _summ([r for r, c in zip(rows, test) if c.attack == a])
                                         for a in attacks}} for nm, rows in per.items()}
    ci = {}
    for model in ("SGC", "R-SAGE"):
        for base in ("pair-GBM", "pair-LR", "edit_focus"):
            if model in per and base in per:
                for k in ("AP", "AP_natural"):
                    ci[f"{model} - {base} ({k})"] = paired_ci([r[k] for r in per[model]], [r[k] for r in per[base]])
    return {"table": table, "paired_diff_mean_ci95": ci}


def run_gnn_eval(folder: Path, *, hidden: int = 64, epochs: int = 40, seeds: Sequence[int] = (0, 1, 2),
                 dim: int = 64, k_sample: int = 10, drop_degree: bool = False, ablate: bool = False,
                 val_frac: float = 0.2, registry=None, verbose: bool = False, lr: float = 1e-2,
                 weight_decay: float = 1e-2, log=print) -> Dict[str, object]:
    t0 = time.time()
    folder = Path(folder)
    data = GraphData.load(folder / "graph")
    examples = load_examples(folder / "examples.jsonl")
    if registry is None:
        from p1_data.source_registry import Registry
        registry = Registry.load()
    emb = pick_embedder(data)
    names = examples[0].pair_feature_names if examples else []
    edges = {r: int(A.nnz // 2) for r, A in data.adj.items()}
    log(f"[{time.time() - t0:6.1f}s] {data.n} nodes, {len(examples)} cases, edges {edges}")

    def prep(relations):
        # a removed relation also loses its degree feature, so an ablation can't read it back from x
        drop = [f"logdeg_{r}" for r in RELATIONS if drop_degree or r not in relations]
        reducer = Reducer.fit(data, dim, drop=drop)
        prep.dim = reducer.dim
        cs = prepare_cases(data, examples, reducer=reducer, embedder=emb, registry=registry, relations=relations,
                           k_sample=k_sample)
        cs = [c for c in cs if c.y.sum() > 0 and (c.y < 1).any()]
        return [c for c in cs if c.split == "dev"], [c for c in cs if c.split != "dev"]

    dev, test = prep(RELATIONS)
    pos = float(np.mean([c.y.mean() for c in test])) if test else float("nan")
    log(f"[{time.time() - t0:6.1f}s] prepared: {len(dev)} dev / {len(test)} held-out cases "
        f"(mean pool {np.mean([len(c.y) for c in test]):.1f}, positive rate {pos:.3f})")
    rankers = train_rankers(dev, names=names, hidden=hidden, epochs=epochs, seeds=seeds, val_frac=val_frac,
                            verbose=verbose, lr=lr, weight_decay=weight_decay)
    log(f"[{time.time() - t0:6.1f}s] trained (R-SAGE stopped at epochs "
        f"{[len(m.history) for m in rankers['_sage_models']]})")
    res = {"setup": {"nodes": data.n, "edges": edges, "dev_cases": len(dev), "heldout_cases": len(test),
                     "hidden": hidden, "epochs": epochs, "seeds": list(seeds), "reduced_dim": prep.dim,
                     "k_sample": k_sample, "lr": lr, "weight_decay": weight_decay, "drop_degree": drop_degree,
                     "pair_features": list(names),
                     "embedder": type(emb).__name__}}
    res["heldout"] = evaluate(rankers, test)
    seed_ap = [float(np.nanmean([average_precision(m.score(c), c.y) for c in test])) for m in rankers["_sage_models"]]
    res["rsage_seed_AP"] = {"per_seed": [round(x, 4) for x in seed_ap], "sd": round(float(np.std(seed_ap)), 4)}
    log(f"[{time.time() - t0:6.1f}s] R-SAGE AP per seed {res['rsage_seed_AP']['per_seed']} "
        f"(sd {res['rsage_seed_AP']['sd']}); the reported R-SAGE averages the seeds' scores")
    if ablate:
        # every condition is retrained with the same seeds as the main model (a single seed is too noisy:
        # compare each delta with the per-seed spread reported under "rsage_seed_AP")
        def cond(relations):
            d2, t2 = prep(relations)
            rk = train_rankers(d2, names=names, hidden=hidden, epochs=epochs, seeds=seeds, val_frac=val_frac,
                               lr=lr, weight_decay=weight_decay)
            ev = evaluate({k: rk[k] for k in ("SGC", "R-SAGE")}, t2)["table"]
            return {m: {k: ev[m]["all"][k] for k in ("AP", "AP_natural")} for m in ("SGC", "R-SAGE")}

        ref = {m: {k: res["heldout"]["table"][m]["all"][k] for k in ("AP", "AP_natural")} for m in ("SGC", "R-SAGE")}
        abl = {}
        conditions = [(f"-{r}", [x for x in RELATIONS if x != r]) for r in RELATIONS if edges.get(r, 0) > 0]
        conditions.append(("-ALL (no edges: node + pair features only)", []))
        for name, rels in conditions:
            ev = cond(rels)
            abl[name] = {m: {**ev[m], **{f"delta_{k}": round(ev[m][k] - ref[m][k], 4) for k in ("AP", "AP_natural")
                                         if ev[m][k] is not None and ref[m][k] is not None}}
                         for m in ("SGC", "R-SAGE")}
            log(f"[{time.time() - t0:6.1f}s] ablation {name}: {abl[name]}")
        res["relation_ablation"] = abl
    res["seconds"] = round(time.time() - t0, 1)
    return res


def print_table(res: Dict[str, object], log=print) -> None:
    tab = res["heldout"]["table"]
    attacks = [a for a in next(iter(tab.values())) if a != "all"]
    log(f"  {'ranker':<18} {'AP':>7} {'nDCG@10':>8} {'R-prec':>7} {'AP_nat':>7}   " +
        "  ".join(f"{a[:11]:>11}" for a in attacks))
    for nm, row in tab.items():
        a = row["all"]
        f = lambda x: f"{x:7.4f}" if x is not None else "    n/a"  # noqa: E731
        log(f"  {nm:<18} {f(a['AP'])} {f(a['nDCG@10']):>8} {f(a['R-prec'])} {f(a['AP_natural'])}   " +
            "  ".join(f"{row[t]['AP']:11.4f}" if row[t]["AP"] is not None else f"{'n/a':>11}" for t in attacks))
    for k, v in res["heldout"]["paired_diff_mean_ci95"].items():
        log(f"  {k:<40} {v[0]:+.4f}  CI95 [{v[1]:+.4f}, {v[2]:+.4f}]")


def save(res: Dict[str, object], path: Path) -> None:
    Path(path).write_text(json.dumps(res, indent=2, default=float))
