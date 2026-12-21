"""
Phase 2 P2-5 — train SGC and relational GraphSAGE impact rankers on the exported cross-source dataset and compare
them with the pair-feature baselines on held-out cases.

First export the dataset (once):
    python -m scripts.run_cross_source --cache-from data/erb --cases 100            # -> data/erb_xs/
Then:
    python -m scripts.run_gnn_eval --data data/erb_xs                               # main table, 3 seeds
    python -m scripts.run_gnn_eval --data data/erb_xs --ablate                      # + drop-one-relation ablation
    python -m scripts.run_gnn_eval --data data/erb_xs --drop-degree                 # without log-degree features

Writes <data>/gnn_results.json. DEV cases train (20% of them for early stopping); HELDOUT cases only test.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/erb_xs")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seeds", default="0,1,2", help="R-SAGE training seeds; scores are averaged")
    ap.add_argument("--dim", type=int, default=64, help="SVD size of the text-embedding block")
    ap.add_argument("--k-sample", type=int, default=10, help="second-hop neighbours sampled per relation")
    ap.add_argument("--drop-degree", action="store_true", help="remove log-degree node features")
    ap.add_argument("--ablate", action="store_true", help="retrain without each relation in turn")
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    from eval.gnn_eval import print_table, run_gnn_eval, save
    res = run_gnn_eval(Path(a.data), hidden=a.hidden, epochs=a.epochs, seeds=[int(x) for x in a.seeds.split(",")],
                       dim=a.dim, k_sample=a.k_sample, drop_degree=a.drop_degree, ablate=a.ablate,
                       verbose=a.verbose, lr=a.lr, weight_decay=a.weight_decay)
    print("HELDOUT ranking of the candidate pool (train = DEV):")
    print_table(res)
    out = Path(a.out) if a.out else Path(a.data) / "gnn_results.json"
    save(res, out)
    print(f"done in {res['seconds']}s -> {out}")


if __name__ == "__main__":
    main()
