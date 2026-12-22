"""
Phase 2 P2-7 — the claim ledger: counting independent sources, and holding edits they contradict (eval/claim_ledger_eval.py).

Needs the exported cross-source dataset (the R-SAGE ranker trains on its DEV examples only):
    python -m scripts.run_cross_source --cache-from data/erb --cases 100                     # -> data/erb_xs/
    python -m scripts.run_claim_ledger --cache-from data/erb --data data/erb_xs --jobs 4 --dev-only   # design on DEV
    python -m scripts.run_claim_ledger --cache-from data/erb --data data/erb_xs --jobs 4              # + held-out, once
    python -m scripts.run_claim_ledger --synthetic --data /tmp/xs --cases 4 --count-cases 4  # smoke, NOT reportable

The wording threshold is learned on DEV. The ranker's action threshold is the one scripts.run_linked_loop learned
(--act-threshold, 0.35). Writes to --out:
    claim_ledger_summary.json   setup, DEV curve, counting tables, loop tables
    claim_ledger_records.csv    one row per case and arm of the loop
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from datetime import datetime
from pathlib import Path

INGEST_TIME = datetime(2026, 1, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-from", default="data/erb")
    ap.add_argument("--synthetic", action="store_true", help="offline smoke corpus (numbers NOT reportable)")
    ap.add_argument("--data", default="data/erb_xs", help="exported GNN dataset (graph/ + examples.jsonl)")
    ap.add_argument("--out", default="data/erb_ledger")
    ap.add_argument("--dev-seeds", default="12,13")
    ap.add_argument("--dev-cases", type=int, default=50, help="DEV loop cases per seed and level")
    ap.add_argument("--dev-only", action="store_true", help="stop before any held-out case is generated")
    ap.add_argument("--seeds", default="41,42,43", help="held-out seeds")
    ap.add_argument("--cases", type=int, default=100, help="held-out loop cases per seed and level")
    ap.add_argument("--count-cases", type=int, default=100, help="counting cases per seed and level")
    ap.add_argument("--act-threshold", type=float, default=0.35)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--rsage-seeds", default="0,1,2")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--thresholds", default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    a = ap.parse_args()
    t0 = time.time()
    if a.jobs > 1:                       # before numpy loads: forked workers need single-threaded maths libraries
        for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[v] = "1"

    from eval.claim_ledger_eval import (LEVELS, counting_cases, learn_threshold, print_counting, print_loop, run_loop,
                                        score_counting, summarise_loop)
    from eval.erb_setup import build
    from eval.gnn_eval import pick_embedder
    from eval.linked_loop_eval import LoopHarness, _pmap, train_rankers
    from p1_data.thresholds import from_args
    from p2_estimation.gnn import Reducer, prepare_cases
    from p2_estimation.graph_dataset import GraphData, load_examples
    from p3_optimization.claim_ledger import ClaimLedger
    from scripts.run_link_eval import _load
    from scripts.run_linked_loop import _origins

    ints = lambda x: [int(v) for v in x.split(",") if v]  # noqa: E731
    dev_seeds, seeds = ints(a.dev_seeds), ints(a.seeds)
    if set(dev_seeds) & set(seeds):
        raise SystemExit("--dev-seeds and --seeds must differ")
    th = from_args(a.thresholds, a.set)
    data = GraphData.load(Path(a.data) / "graph")
    examples = load_examples(Path(a.data) / "examples.jsonl")

    class _A:
        synthetic, cache_from = a.synthetic, a.cache_from
    docs, questions = _load(_A)
    print(f"[{time.time() - t0:6.1f}s] {len(docs)} docs; building graph …", flush=True)
    s = build(docs, questions, ingest_time=INGEST_TIME, thresholds=th if (a.thresholds or a.set) else None)
    res = {}

    # A. counting: threshold on DEV, then held-out
    emb = pick_embedder(data)
    reducer = Reducer.fit(data, 64)
    dev = prepare_cases(data, [e for e in examples if e.split == "dev"], reducer=reducer, embedder=emb,
                        registry=s.registry)
    rankers = train_rankers(("R-SAGE",), ints(a.rsage_seeds), a.jobs, data=data, examples=examples, registry=s.registry,
                            embedder=emb, cases=dev, reducer=reducer, epochs=a.epochs)
    print(f"[{time.time() - t0:6.1f}s] R-SAGE trained on {len(dev)} DEV cases", flush=True)
    h = LoopHarness(s, rankers, th, at=INGEST_TIME, k=a.k)

    def count(t):
        return counting_cases(s, h.cidx, t[0], t[1], a.count_cases, t[2], at=INGEST_TIME,
                              containment_edge=th.containment_edge)

    def loop(t):
        return run_loop(h, t[0], t[1], t[2], t[3], act=a.act_threshold, wording=wording,
                        exclude=seen if t[0] == "dev" else frozenset())

    def gather(fn, tasks):
        global _FN                       # inherited by the forked workers
        _FN = fn
        return [x for r in _pmap(_call, tasks, a.jobs) for x in r]

    rows = gather(count, [("dev", sd, lv) for sd in dev_seeds for lv in LEVELS])
    wording, curve = learn_threshold(rows)
    print(f"[{time.time() - t0:6.1f}s] wording threshold learned on {len(rows)} DEV cases: {wording}", flush=True)
    res["dev_curve"] = curve
    by_level = lambda rs: {str(lv): score_counting([r for r in rs if r["n_independent"] == lv], wording)  # noqa: E731
                           for lv in LEVELS}
    res["counting"] = {"dev": by_level(rows)}
    if not a.dev_only:
        rows = gather(count, [("heldout", sd, lv) for sd in seeds for lv in LEVELS])
        res["counting"]["heldout"] = by_level(rows)
    for split, r in res["counting"].items():
        for lv, table in r.items():
            print_counting(f"COUNTING, {split}, {lv} independent statement(s)", table)

    # the table itself, on the untouched corpus
    s.graph._claims.clear()
    ledger = ClaimLedger(s.graph, registry=s.registry)
    ledger.lineage.threshold = wording
    ledger.build(INGEST_TIME)
    cl = s.graph.claims()
    res["corpus"] = {"rows": len(cl), "several_holders": sum(len(c.holders) > 1 for c in cl),
                     "several_origins": sum(c.support > 1 for c in cl)}
    print(f"\n[{time.time() - t0:6.1f}s] ledger of the unchanged corpus: {res['corpus']}", flush=True)

    # B. the loop
    seen = frozenset(o for e in examples if e.split == "dev" for o in _origins(e))
    tasks = {"dev": [("dev", sd, a.dev_cases, lv) for lv in LEVELS for sd in dev_seeds]}
    if not a.dev_only:
        tasks["heldout"] = [("heldout", sd, a.cases, lv) for lv in LEVELS for sd in seeds]
    records, res["loop"] = [], {}
    for split, ts in tasks.items():
        rows = gather(loop, ts)
        if not rows:
            print(f"\n[{time.time() - t0:6.1f}s] LOOP, {split}: no usable cases")
            continue
        records += rows
        res["loop"][split] = summarise_loop(rows)
        print(f"\n[{time.time() - t0:6.1f}s] LOOP, {split}")
        print_loop(res["loop"][split])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if records:
        with open(out / "claim_ledger_records.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)
    (out / "claim_ledger_summary.json").write_text(json.dumps(
        {"setup": {**{k: v for k, v in vars(a).items() if k not in ("jobs", "out")}, "wording_threshold": wording,
                   "thresholds": th.to_dict()}, **res}, indent=2, default=float))
    if a.synthetic:
        print("NOTE: synthetic corpus — smoke run only, do not report these numbers.")
    print(f"done in {time.time() - t0:.1f}s -> {out}/")


def _call(t):
    return _FN(t)


if __name__ == "__main__":
    main()
