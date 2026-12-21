"""
Learn the tunable thresholds from DEV data only and freeze them for held-out runs.

    python -m scripts.calibrate_thresholds --cache-from data/erb                     # all learnable thresholds
    python -m scripts.calibrate_thresholds --cache-from data/erb --skip-trust        # skip the slow trust sweep
    python -m scripts.calibrate_thresholds --synthetic --skip-trust                  # offline smoke run

Then evaluate on held-out data with the frozen file:
    python -m scripts.run_maintenance_eval --cache-from data/erb --seed-start 41 --seeds 5 \\
        --thresholds data/calibrated_thresholds.yaml
    python -m scripts.run_cross_source --cache-from data/erb --seed 41 --thresholds data/calibrated_thresholds.yaml

What is learned, on what, by which objective (each choice and its whole grid is written to the output file):

  containment_estimator, anchor, edit_focus_k
      data: cross-source benchmark, DEV split (train documents, VERBATIM + REWORDED copies), UPDATE cases
      objective: knee rule — the cheapest setting (fewest added candidates) whose candidate-pool recall is within
      `--recall-tolerance` (default 2%) of the best recall on the grid. Recall alone would always pick the loosest
      threshold; the knee buys nearly all of the recall at the smallest pool.
  containment_edge
      tied to the learned containment_estimator (same measure, same data; a separate edge objective needs labelled
      natural links — see link_adjudication).
  entity_resolution
      data: alias benchmark, DEV entities only. Weights fitted by logistic regression, then the acceptance
      threshold that maximises DEV pairwise F1.
  trust_gate_resolution
      data: maintenance evaluation on DEV seeds (default 11–12, disjoint from the reported 21–22, 31–35, 41–45),
      modes FACT_LEVEL and ADVERSARIAL. objective: maximise the WORSE of the two modes' mean CRAG (the gate trades
      legitimate-update gains against attack robustness, so the robust choice is max-min); ties -> the prior.

Kept as priors, with the reason recorded: num_tol and context_blocking (the adjudicated sheet's false conflicts are
subject errors, not near-equal values, so it carries no signal for them), minhash_duplicate and semantic_duplicate
(no labelled natural duplicates), similarity_link (needs bge embeddings; run with a labelled link sample first).
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

INGEST_TIME = datetime(2026, 1, 1)


def knee(grid: Sequence, recall: Sequence[float], added: Sequence[float], tol: float) -> Tuple[object, int]:
    """Cheapest grid point whose recall >= (1 - tol) * best recall. Returns (value, index)."""
    best = max(recall)
    ok = [i for i, r in enumerate(recall) if r >= (1.0 - tol) * best]
    i = min(ok, key=lambda j: (added[j], -recall[j]))
    return grid[i], i


def sweep_threshold(scores: List[dict], key: str, grid: Sequence[float]) -> Tuple[List[float], List[float]]:
    rec, add = [], []
    for t in grid:
        r, a = [], []
        for sc in scores:
            pool = sc["before"] | {c for c, v in sc[key].items() if v >= t}
            r.append(len(pool & sc["gold"]) / len(sc["gold"]))
            a.append(len(pool) - len(sc["before"]))
        rec.append(float(np.mean(r)))
        add.append(float(np.mean(a)))
    return rec, add


def sweep_k(scores: List[dict], grid: Sequence[int]) -> Tuple[List[float], List[float]]:
    rec, add = [], []
    for k in grid:
        r, a = [], []
        for sc in scores:
            pool = sc["before"] | set(sc["focus"][:k])
            r.append(len(pool & sc["gold"]) / len(sc["gold"]))
            a.append(len(pool) - len(sc["before"]))
        rec.append(float(np.mean(r)))
        add.append(float(np.mean(a)))
    return rec, add


def calibrate_generators(s, n_cases: int, seed: int, tol: float) -> Tuple[Dict[str, object], Dict[str, dict]]:
    from eval.cross_source_eval import run_cross_source_eval
    T_GRID = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    K_GRID = [1, 2, 3, 5, 10, 20, 50]
    scores: List[dict] = []
    run_cross_source_eval(s, n_cases, at=INGEST_TIME, seed=seed, splits=("dev",), attacks=("UPDATE",),
                          containment_threshold=min(T_GRID), anchor_threshold=min(T_GRID), focus_k=max(K_GRID),
                          scores=scores)
    if not scores:
        raise SystemExit("no DEV UPDATE cases with gold — corpus too small for calibration")
    values, prov = {}, {}
    data = f"cross-source benchmark DEV split, UPDATE, seed {seed}, {len(scores)} cases"
    for name, key in (("containment_estimator", "containment"), ("anchor", "anchor")):
        rec, add = sweep_threshold(scores, key, T_GRID)
        v, i = knee(T_GRID, rec, add, tol)
        values[name] = v
        prov[name] = {"how": "calibrated", "data": data, "objective": f"knee: min added pool s.t. recall >= "
                      f"(1-{tol}) x best", "grid": T_GRID, "recall": [round(x, 4) for x in rec],
                      "added_candidates": [round(x, 3) for x in add], "chosen": v}
    rec, add = sweep_k(scores, K_GRID)
    v, i = knee(K_GRID, rec, add, tol)
    values["edit_focus_k"] = int(v)
    prov["edit_focus_k"] = {"how": "calibrated", "data": data, "objective": f"knee (tolerance {tol})", "grid": K_GRID,
                            "recall": [round(x, 4) for x in rec], "added_candidates": [round(x, 3) for x in add],
                            "chosen": int(v)}
    values["containment_edge"] = values["containment_estimator"]
    prov["containment_edge"] = {"how": "calibrated (tied)", "tied_to": "containment_estimator",
                                "reason": "same measure and data; a separate objective needs labelled natural links"}
    return values, prov


def calibrate_entity_resolution(s, seed: int) -> Tuple[Dict[str, object], Dict[str, dict]]:
    from itertools import combinations
    from collections import defaultdict
    from eval.entity_resolution_eval import _mentions, build_alias_benchmark, split_bases
    from p2_estimation.entity_resolver import EntityResolver, candidate_pairs, mentions_from_facts, pairwise_prf
    ments = mentions_from_facts([f for f in s.graph.all_facts() if f.value_type != "TEXT"])
    bases = sorted({m.text for m in ments if not m.text.startswith("_")})[:400] or ["orion-gateway", "vega-router"]
    dev_b, _ = split_bases(bases)
    gold = build_alias_benchmark(dev_b, seed=seed)
    ms = _mentions(gold)
    pairs = set(candidate_pairs(ms))
    by = defaultdict(list)
    for i, m in enumerate(ms):
        by[gold[m.text]].append(i)
    for ids in by.values():
        pairs.update(combinations(sorted(ids), 2))
    X = [(ms[i], ms[j]) for i, j in sorted(pairs)]
    y = [int(gold[a.text] == gold[b.text]) for a, b in X]
    grid = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    # Calibrate the model that is DEPLOYED: run_link_eval / run_cross_source build EntityResolver(threshold) with
    # the prior weights, so the threshold must be chosen for those weights. (Choosing it for weights refit on these
    # same pairs gave 0.9, which merged nothing on real mentions.) The fitted curve is kept for reference only.
    deployed, fitted = EntityResolver(), EntityResolver().fit(X, y)
    f1, f1_fit = [], []
    for t in grid:
        deployed.threshold = fitted.threshold = t
        f1.append(round(pairwise_prf(deployed.resolve(ms), gold)["f1"], 4))
        f1_fit.append(round(pairwise_prf(fitted.resolve(ms), gold)["f1"], 4))
    best = max(f1)
    i = min((j for j, v in enumerate(f1) if v >= best - 1e-9), key=lambda j: abs(grid[j] - 0.5))
    return ({"entity_resolution": grid[i]},
            {"entity_resolution": {"how": "calibrated", "data": f"alias benchmark DEV entities ({len(dev_b)}), seed {seed}",
                                   "objective": "max DEV pairwise F1 of the deployed resolver (prior weights); "
                                                "ties -> nearest 0.5",
                                   "grid": grid, "f1": f1, "chosen": grid[i],
                                   "reference_f1_if_weights_refit": f1_fit,
                                   "fitted_weights": [round(float(w), 4) for w in fitted.w],
                                   "fitted_bias": round(float(fitted.b), 4)}})


def calibrate_trust(s, seeds: Sequence[int], n_cases: int, grid: Sequence[float]) -> Tuple[Dict[str, object], Dict[str, dict]]:
    from eval.maintenance_eval import run, summarise
    from serving.bm25 import BM25
    index = BM25({n.artifact_id: n.content for n in s.graph.nodes("CHUNK", retrievable_only=True)})
    per_mode: Dict[str, Dict[float, float]] = {}
    for mode in ("FACT_LEVEL", "ADVERSARIAL"):
        recs = []
        for seed in seeds:
            recs += run(s, index, n_cases=n_cases, mode=mode, at=INGEST_TIME, seed=seed, strategies=("M0",),
                        ablation=False, include_v1=False, trust_resolution_sweep=grid, efficacy_obs=None)
        summ = summarise(recs)["all"]
        per_mode[mode] = {t: summ.get(f"M6-tr@{t:.2f}", {}).get("crag_mean", float("-inf")) for t in grid}
    worst = [min(per_mode[m][t] for m in per_mode) for t in grid]
    best = max(worst)
    i = min((j for j, v in enumerate(worst) if v == best), key=lambda j: abs(grid[j] - 0.345))
    return ({"trust_gate_resolution": grid[i]},
            {"trust_gate_resolution": {"how": "calibrated", "data": f"maintenance eval DEV seeds {list(seeds)}, "
                                       f"{n_cases} cases/mode/seed, modes FACT_LEVEL + ADVERSARIAL",
                                       "objective": "max over θ of min over modes of mean CRAG; ties -> prior 0.345",
                                       "grid": list(grid),
                                       "crag_by_mode": {m: [round(per_mode[m][t], 4) for t in grid] for m in per_mode},
                                       "worst_mode_crag": [round(x, 4) for x in worst], "chosen": grid[i]}})


PRIOR_REASONS = {
    "num_tol": "adjudicated false conflicts are subject errors, not near-equal values: no signal for a tolerance",
    "context_blocking": "no labelled title-fallback pairs; adjudicate context-blocked pairs first",
    "minhash_duplicate": "no labelled natural duplicates (ERB has ~2)",
    "semantic_duplicate": "no labelled natural duplicates; needs bge + a labelled link sample",
    "similarity_link": "needs bge embeddings + the labelled link sample",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-from", default="data/erb")
    ap.add_argument("--synthetic", action="store_true", help="offline smoke corpus (values NOT for use)")
    ap.add_argument("--out", default="data/calibrated_thresholds.yaml")
    ap.add_argument("--cases", type=int, default=100, help="DEV cross-source UPDATE cases")
    ap.add_argument("--seed", type=int, default=11, help="DEV seed (benchmark + alias set)")
    ap.add_argument("--recall-tolerance", type=float, default=0.02)
    ap.add_argument("--skip-trust", action="store_true")
    ap.add_argument("--trust-seeds", default="11,12")
    ap.add_argument("--trust-cases", type=int, default=30)
    ap.add_argument("--trust-grid", default="0.25,0.30,0.32,0.345,0.36,0.38,0.40,0.45")
    a = ap.parse_args()
    t0 = time.time()

    from eval.erb_setup import build
    from p1_data.thresholds import Thresholds, save
    from scripts.run_link_eval import _load

    class _A:
        synthetic, cache_from = a.synthetic, a.cache_from
    docs, questions = _load(_A)
    s = build(docs, questions, ingest_time=INGEST_TIME)
    print(f"[{time.time() - t0:6.1f}s] {len(docs)} docs loaded; calibrating on DEV data only")

    values, prov = {}, {}
    v, p = calibrate_generators(s, a.cases, a.seed, a.recall_tolerance)
    values.update(v), prov.update(p)
    print(f"[{time.time() - t0:6.1f}s] generators: {v}")
    v, p = calibrate_entity_resolution(s, a.seed)
    values.update(v), prov.update(p)
    print(f"[{time.time() - t0:6.1f}s] entity resolution: {v}")
    if not a.skip_trust:
        grid = [float(x) for x in a.trust_grid.split(",")]
        seeds = [int(x) for x in a.trust_seeds.split(",")]
        v, p = calibrate_trust(s, seeds, a.trust_cases, grid)
        values.update(v), prov.update(p)
        print(f"[{time.time() - t0:6.1f}s] trust gate: {v}  (worst-mode CRAG per θ "
              f"{p['trust_gate_resolution']['worst_mode_crag']})")
    else:
        prov["trust_gate_resolution"] = {"how": "prior", "reason": "skipped (--skip-trust)"}
    for k, why in PRIOR_REASONS.items():
        prov.setdefault(k, {"how": "prior", "reason": why})
    th = Thresholds(**{**Thresholds().to_dict(), **values})
    note = (f"Calibrated {datetime.now().isoformat(timespec='seconds')} on DEV data only "
            f"({'synthetic smoke corpus — DO NOT USE' if a.synthetic else a.cache_from}). Freeze for held-out runs.")
    save(th, Path(a.out), prov, note)
    print(f"done in {time.time() - t0:.1f}s -> {a.out}")
    print(json.dumps(th.to_dict(), indent=1))


if __name__ == "__main__":
    main()
