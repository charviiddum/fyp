"""
Phase 2 integration — linking and learned ranking inside the automatic maintenance loop (eval/linked_loop_eval.py).

Needs the exported cross-source dataset (rankers train on its DEV examples only):
    python -m scripts.run_cross_source --cache-from data/erb --cases 100                    # -> data/erb_xs/
Then thresholds on fresh DEV cases, and one frozen run on held-out cases:
    python -m scripts.run_linked_loop --cache-from data/erb --data data/erb_xs --jobs 4
    python -m scripts.run_linked_loop --synthetic --data /tmp/xs --cases 6 --dev-cases 6    # smoke, NOT reportable

Use the export's --thresholds file. Writes to --out:
    ranker/                     the trained R-SAGE ranker with its threshold (CalibratedRanker.load)
    linked_loop_records.csv     one row per case and arm
    linked_loop_summary.json    setup, DEV threshold curves, tables, paired differences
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


def _origins(e) -> set:
    """The page an exported case was built from: the changed chunk, or the one its planted ids 'xs:<origin>:n' name."""
    return {c.split(":")[1] if c.startswith("xs:") else c for c in [e.changed, *e.new_nodes]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-from", default="data/erb")
    ap.add_argument("--synthetic", action="store_true", help="offline smoke corpus (numbers NOT reportable)")
    ap.add_argument("--data", default="data/erb_xs", help="exported GNN dataset (graph/ + examples.jsonl)")
    ap.add_argument("--out", default="data/erb_loop")
    ap.add_argument("--dev-seeds", default="12,13", help="DEV case seeds for the action thresholds")
    ap.add_argument("--dev-cases", type=int, default=100, help="DEV cases per seed")
    ap.add_argument("--seeds", default="41,42,43", help="held-out case seeds")
    ap.add_argument("--cases", type=int, default=100, help="held-out cases per seed and mode")
    ap.add_argument("--modes", default="UPDATE,POISON")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--rsage-seeds", default="0,1,2")
    ap.add_argument("--k", type=int, default=5, help="retrieved chunks the reader sees")
    ap.add_argument("--jobs", type=int, default=1, help="parallel worker processes (Linux / macOS)")
    ap.add_argument("--thresholds", default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    a = ap.parse_args()
    t0 = time.time()
    if a.jobs > 1:                       # before numpy loads: forked workers need single-threaded maths libraries
        for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[v] = "1"

    from eval.erb_setup import build
    from eval.gnn_eval import pick_embedder
    from eval.linked_loop_eval import (GATES, LoopHarness, choose_thresholds, print_summary, run_tasks,
                                       summarise, train_rankers)
    from p1_data.thresholds import from_args
    from p2_estimation.gnn import Reducer, prepare_cases
    from p2_estimation.graph_dataset import GraphData, load_examples
    from p2_estimation.link_impact import RANKER_KINDS
    from scripts.run_link_eval import _load

    ints = lambda x: [int(v) for v in x.split(",") if v]  # noqa: E731
    dev_seeds, seeds = ints(a.dev_seeds), ints(a.seeds)
    th = from_args(a.thresholds, a.set)
    data = GraphData.load(Path(a.data) / "graph")
    examples = load_examples(Path(a.data) / "examples.jsonl")
    meta_path = Path(a.data) / "export_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if meta.get("thresholds") and meta["thresholds"] != th.to_dict():
        print("WARNING: thresholds differ from the export's; live pair features will not match training")
    if {meta.get("seed", 11)} & set(dev_seeds + seeds) or set(dev_seeds) & set(seeds):
        raise SystemExit("the export, --dev-seeds and --seeds must all use different seeds")

    class _A:
        synthetic, cache_from = a.synthetic, a.cache_from
    docs, questions = _load(_A)
    print(f"[{time.time() - t0:6.1f}s] {len(docs)} docs; building graph …", flush=True)
    s = build(docs, questions, ingest_time=INGEST_TIME, thresholds=th if (a.thresholds or a.set) else None)
    if any(n.artifact_id not in data.index for n in s.graph.nodes("CHUNK", retrievable_only=True)):
        raise SystemExit(f"{a.data}/graph was exported from a different corpus")

    emb = pick_embedder(data)
    reducer = Reducer.fit(data, 64)
    dev = prepare_cases(data, [e for e in examples if e.split == "dev"], reducer=reducer, embedder=emb,
                        registry=s.registry)
    rankers = train_rankers(RANKER_KINDS, ints(a.rsage_seeds), a.jobs, data=data, examples=examples,
                            registry=s.registry, embedder=emb, cases=dev, reducer=reducer, epochs=a.epochs)
    print(f"[{time.time() - t0:6.1f}s] rankers trained on {len(dev)} DEV cases: {list(rankers)}", flush=True)

    h = LoopHarness(s, rankers, th, at=INGEST_TIME, k=a.k)
    seen = frozenset(o for e in examples if e.split == "dev" for o in _origins(e))
    hits = [x for r in run_tasks(h, [("dev", (sd, a.dev_cases, seen)) for sd in dev_seeds], a.jobs) for x in r]
    if any(x["gold"] for x in hits):
        thresholds, curves = choose_thresholds(hits)
    else:
        print("WARNING: no DEV case restates a replaced value; every ranker keeps the default threshold 0.5")
        thresholds, curves = {g: 0.5 for g in GATES}, {}
    print(f"[{time.time() - t0:6.1f}s] DEV: {len(hits)} linked restatements ({len({x['origin'] for x in hits})} pages), "
          f"{sum(x['gold'] for x in hits)} gold; "
          f"thresholds {thresholds}", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rankers["R-SAGE"].act_threshold = thresholds["R-SAGE"]
    rankers["R-SAGE"].save(out / "ranker")

    tasks = [("run", (m, sd, a.cases, thresholds)) for m in a.modes.split(",") for sd in seeds]
    rows = [x for r in run_tasks(h, tasks, a.jobs) for x in r]
    if not rows:
        raise SystemExit("no usable cases")
    with open(out / "linked_loop_records.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    res = summarise(rows)
    (out / "linked_loop_summary.json").write_text(json.dumps(
        {"setup": {"dev_seeds": dev_seeds, "dev_cases": a.dev_cases, "seeds": seeds, "cases_per_seed": a.cases,
                   "k": a.k, "thresholds": th.to_dict(), "synthetic": a.synthetic,
                   "trained_on": f"{a.data}/examples.jsonl (DEV split only)"},
         "act_thresholds": thresholds, "dev_hits": len(hits), "dev_curves": curves, "results": res},
        indent=2, default=float))
    print_summary(res)
    if a.synthetic:
        print("NOTE: synthetic corpus — smoke run only, do not report these numbers.")
    print(f"done in {time.time() - t0:.1f}s -> {out}/")


if __name__ == "__main__":
    main()
