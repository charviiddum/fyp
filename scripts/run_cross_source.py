"""
Phase 2 P2-1 / P2-2 — build the cross-source benchmark, evaluate linking on it, and export the GNN dataset.

Run from the repo root:
    python -m scripts.run_cross_source --cache-from data/erb --cases 100            # 100 cases per attack per split
    python -m scripts.run_cross_source --cache-from data/erb --cases 100 --seed 41  # held-out seed
    python -m scripts.run_cross_source --synthetic --cases 15                       # offline smoke run, NOT reportable

Writes to --out (default data/erb_xs/):
    cross_source_cases.jsonl        one benchmark case per line: attack, split, styles, lineage, gold sets
    cross_source_provenance.jsonl   every simulated edit (author, role, channel, parent) — P2-1 records
    cross_source_summary.json       candidate-pool recall per split / attack / copy style / generator,
                                    naive vs lineage-aware majority on the attacks
    graph/                          GraphData for the GNN: X.npy, adj_<RELATION>.npz, meta.json
    examples.jsonl                  per-case (changed, candidates, labels, pair features, planted nodes + edges)

DEV = VERBATIM + REWORDED copies on train documents; HELDOUT adds REFORMATTED + EMBEDDED on test documents.
Tune on DEV only.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

INGEST_TIME = datetime(2026, 1, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-from", default="data/erb")
    ap.add_argument("--synthetic", action="store_true", help="offline smoke corpus (numbers NOT reportable)")
    ap.add_argument("--out", default="data/erb_xs")
    ap.add_argument("--cases", type=int, default=100, help="cases per attack per split")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--embed", choices=["hash", "bge"], default="hash",
                    help="node-feature embedder for the GNN dataset (bge needs sentence-transformers)")
    ap.add_argument("--no-graph", action="store_true", help="skip the GNN dataset export")
    ap.add_argument("--thresholds", default=None, help="threshold file (default config/thresholds.yaml)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override one threshold")
    a = ap.parse_args()
    from p1_data.thresholds import from_args
    th = from_args(a.thresholds, a.set)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    from eval.cross_source_eval import run_cross_source_eval
    from eval.erb_setup import build
    from scripts.run_link_eval import _load

    class _A:                                    # reuse run_link_eval's loader
        synthetic, cache_from = a.synthetic, a.cache_from
    docs, questions = _load(_A)
    print(f"[{time.time() - t0:6.1f}s] {len(docs)} docs; building graph (Phase 1 pipeline) …")
    s = build(docs, questions, ingest_time=INGEST_TIME, thresholds=th if (a.thresholds or a.set) else None)

    examples = [] if not a.no_graph else None
    print(f"[{time.time() - t0:6.1f}s] cross-source benchmark: {a.cases} cases × 3 attacks × 2 splits …")
    res = run_cross_source_eval(s, a.cases, at=INGEST_TIME, seed=a.seed, out=out, collect=examples,
                                containment_threshold=th.containment_estimator, anchor_threshold=th.anchor,
                                focus_k=th.edit_focus_k, containment_edge=th.containment_edge)
    (out / "cross_source_summary.json").write_text(json.dumps(res, indent=2))
    (out / "export_meta.json").write_text(json.dumps({"seed": a.seed, "cases": a.cases, "embed": a.embed,
                                                      "synthetic": a.synthetic, "thresholds": th.to_dict()}, indent=2))
    for split, r in res.items():
        print(f"  {split}: {r['cases']} cases")
        for attack, m in r["by_attack"].items():
            print(f"    {attack:<12} recall {m['recall_before']} -> {m['recall_after']}  CI95 {m['recall_gain_ci95']}"
                  f"  naive-majority-wrong {m['naive_majority_wrong']}  lineage-majority-wrong "
                  f"{m['lineage_majority_wrong']}")
        print(f"    by generator/style: {r['planted_recall_by_generator_and_style']}")

    if examples is not None:
        from p2_estimation.edge_builder import build_link_edges
        from p2_estimation.entity_resolver import EntityResolver, mentions_from_facts
        from p2_estimation.graph_dataset import build_graph_data, save_examples
        from serving.dense import HashEmbedder, STEmbedder
        print(f"[{time.time() - t0:6.1f}s] linking the base graph and exporting the GNN dataset …")
        facts = [f for f in s.graph.all_facts() if f.value_type != "TEXT"]
        res_er = EntityResolver(th.entity_resolution).resolve(mentions_from_facts(facts))
        build_link_edges(s.graph, s.registry, containment=True, containment_threshold=th.containment_edge,
                         resolution=res_er, at=INGEST_TIME)
        emb = HashEmbedder() if a.embed == "hash" else STEmbedder()
        data = build_graph_data(s.graph, embedder=emb, registry=s.registry)
        data.save(out / "graph")
        save_examples(examples, out / "examples.jsonl")
        print(f"    nodes {data.n}, features {data.X.shape[1]}, edges "
              f"{ {r: int(A.nnz // 2) for r, A in data.adj.items()} }, examples {len(examples)}")
    if a.synthetic:
        print("NOTE: synthetic corpus — smoke run only, do not report these numbers.")
    print(f"done in {time.time() - t0:.1f}s -> {out}/")


if __name__ == "__main__":
    main()
