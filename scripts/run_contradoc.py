"""
Calibrate the NLI contradiction threshold on ContraDoc (roadmap step 7).

    python -m pip install sentence-transformers
    mkdir -p data/contradoc
    curl -L -o data/contradoc/ContraDoc.json https://raw.githubusercontent.com/ddhruvkr/CONTRADOC/main/ContraDoc.json
    python -m scripts.run_contradoc --data data/contradoc/ContraDoc.json

Writes data/contradoc/nli_calibration.json (threshold + test metrics), read by scripts.run_nli_audit.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from p2_estimation.nli import DEFAULT_MODEL, CrossEncoderNLI, LexicalNLI
from eval.contradoc import run_contradoc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/contradoc/ContraDoc.json")
    ap.add_argument("--out", default="data/contradoc/nli_calibration.json")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--stand-in", action="store_true", help="lexical stand-in instead of the NLI model (smoke only)")
    ap.add_argument("--neg-per-doc", type=int, default=3)
    a = ap.parse_args()
    if not Path(a.data).exists():
        raise SystemExit(f"{a.data} not found — download it with the curl command in this script's docstring")
    t0 = time.time()
    scorer = LexicalNLI() if a.stand_in else CrossEncoderNLI(a.model)
    r = run_contradoc(a.data, scorer, neg_per_doc=a.neg_per_doc)
    print(f"[{time.time() - t0:5.1f}s] scorer {r['scorer']}")
    print(f"  pairs: {r['pair_stats']}  -> calibration {r['calibration_pairs']} / test {r['test_pairs']} (split by document)")
    c, t = r["calibration"], r["test"]
    print(f"  threshold chosen on calibration half (max F1): {r['threshold']}  "
          f"(calibration P {c['precision']:.3f} R {c['recall']:.3f} F1 {c['f1']:.3f})")
    if r.get("threshold_at_grid_edge"):
        print("  WARNING: the chosen threshold is at the edge of the search grid — the optimum may lie beyond it")
    print(f"  TEST half: P {t['precision']:.3f}  R {t['recall']:.3f}  F1 {t['f1']:.3f}  AUC {t['auc']:.3f}  "
          f"(n {t['n']}, positives {t['positives']})")
    print("  recall by contradiction type:  " + "  ".join(f"{k} {v['recall']:.2f} (n={v['n']})"
                                                     for k, v in t["recall_by_type"].items()))
    print("  recall by scope:               " + "  ".join(f"{k} {v['recall']:.2f} (n={v['n']})"
                                                     for k, v in t["recall_by_scope"].items()))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(r, indent=2))
    print(f"wrote {a.out}  ({time.time() - t0:.1f}s)")
    if a.stand_in:
        print("  NOTE: lexical stand-in — not an NLI result; do not report.")


if __name__ == "__main__":
    main()
