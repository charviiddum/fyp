"""
Phase 2 P2-5 end to end — does GNN impact ranking give better answers under a reviewer budget?

Needs the exported cross-source dataset (rankers train on its DEV examples only):
    python -m scripts.run_cross_source --cache-from data/erb --cases 100                # -> data/erb_xs/
Then, on fresh held-out cases (TEST documents, new seeds):
    python -m scripts.run_e2e_maintenance --cache-from data/erb --data data/erb_xs --seeds 41,42,43 --cases 100
    python -m scripts.run_e2e_maintenance --synthetic --data /tmp/xs --seeds 41 --cases 10  # smoke, NOT reportable

Use the same --thresholds as the export (default: config/thresholds.yaml), so test-time pair features match the
training features. Writes <out>/e2e_records.csv and <out>/e2e_summary.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

INGEST_TIME = datetime(2026, 1, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-from", default="data/erb")
    ap.add_argument("--synthetic", action="store_true", help="offline smoke corpus (numbers NOT reportable)")
    ap.add_argument("--data", default="data/erb_xs", help="exported GNN dataset (graph/ + examples.jsonl)")
    ap.add_argument("--out", default="data/erb_e2e")
    ap.add_argument("--seeds", default="41,42,43", help="held-out case seeds (never the export's seed)")
    ap.add_argument("--cases", type=int, default=100, help="UPDATE cases per seed")
    ap.add_argument("--budgets", default="1,2,3,5", help="reviews per change")
    ap.add_argument("--k", type=int, default=5, help="retrieved chunks the reader sees")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--rsage-seeds", default="0,1,2")
    ap.add_argument("--thresholds", default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    a = ap.parse_args()
    t0 = time.time()

    from eval.e2e_maintenance_eval import print_summary, run_e2e, summarise
    from eval.erb_setup import build
    from p1_data.thresholds import from_args
    from p2_estimation.graph_dataset import GraphData, load_examples
    from scripts.run_link_eval import _load

    th = from_args(a.thresholds, a.set)
    data = GraphData.load(Path(a.data) / "graph")
    examples = load_examples(Path(a.data) / "examples.jsonl")
    meta_path = Path(a.data) / "export_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta_seed = meta.get("seed", 11)                   # exports made before export_meta.json used the default 11
    if meta.get("thresholds") and meta["thresholds"] != th.to_dict():
        print("WARNING: thresholds differ from the export's; test-time pair features will not match training")
    seeds = [int(x) for x in a.seeds.split(",")]
    if meta_seed is not None and meta_seed in seeds:
        raise SystemExit(f"held-out seed {meta_seed} is the export's seed — choose other --seeds")

    class _A:
        synthetic, cache_from = a.synthetic, a.cache_from
    docs, questions = _load(_A)
    print(f"[{time.time() - t0:6.1f}s] {len(docs)} docs; building graph (Phase 1 pipeline) …")
    s = build(docs, questions, ingest_time=INGEST_TIME, thresholds=th if (a.thresholds or a.set) else None)
    missing = [c for c in sorted(n.artifact_id for n in s.graph.nodes("CHUNK", retrievable_only=True))
               if c not in data.index]
    if missing:
        raise SystemExit(f"{len(missing)} chunks are not in {a.data}/graph — export and evaluation must use the same "
                         f"corpus (e.g. {missing[:3]})")

    def prog(i, n):
        print(f"    case {i}/{n}      ", end="\r", flush=True)
    rows = run_e2e(s, data, examples, seeds=seeds, n_cases=a.cases, at=INGEST_TIME, th=th,
                   budgets=[int(x) for x in a.budgets.split(",")], k=a.k, epochs=a.epochs,
                   rsage_seeds=[int(x) for x in a.rsage_seeds.split(",")], progress=prog)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if rows:
        with open(out / "e2e_records.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    res = {"setup": {"seeds": seeds, "cases_per_seed": a.cases, "budgets": a.budgets, "k": a.k,
                     "trained_on": f"{a.data}/examples.jsonl (DEV split only)", "thresholds": th.to_dict()},
           "exposed": summarise(rows, subset="exposed"), "all": summarise(rows, subset="all")}
    (out / "e2e_summary.json").write_text(json.dumps(res, indent=2, default=float))
    print()
    print_summary(res["exposed"])
    if a.synthetic:
        print("NOTE: synthetic corpus — smoke run only, do not report these numbers.")
    print(f"done in {time.time() - t0:.1f}s -> {out}/")


if __name__ == "__main__":
    main()
