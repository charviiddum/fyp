"""
End-to-end streaming run (roadmap step 6): change detector -> event queue -> maintenance worker.

    python -m scripts.run_stream --cache-from data/erb --updates 30 --creates 10 --deletes 10
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from p1_data.loaders.enterprise_rag_bench import load_documents_jsonl, load_questions_jsonl
from eval.erb_setup import build
from eval.stream_eval import run_stream


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-from", default="data/erb")
    ap.add_argument("--out", default="data/erb_stream")
    ap.add_argument("--updates", type=int, default=30)
    ap.add_argument("--creates", type=int, default=10)
    ap.add_argument("--deletes", type=int, default=10)
    ap.add_argument("--seed", type=int, default=41)
    a = ap.parse_args()
    src, out = Path(a.cache_from), Path(a.out)
    if not (src / "subset_docs.jsonl").exists():
        raise SystemExit(f"No cached subset in {src}/ — run `python -m scripts.run_erb_audit --n-docs 5000` first.")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    s = build(load_documents_jsonl(src / "subset_docs.jsonl"), load_questions_jsonl(src / "questions.jsonl"),
              ingest_time=datetime(2026, 1, 1))
    r = run_stream(s, n_updates=a.updates, n_creates=a.creates, n_deletes=a.deletes, at=datetime(2026, 3, 1), seed=a.seed)
    print(f"[{time.time() - t0:5.1f}s] change detection (vs the edits actually made):")
    for t, d in r["detection"].items():
        print(f"    {t:7s} gold {d['gold']:3d}  detected {d['detected']:3d}  correct {d['true_positive']:3d}")
    print(f"    fact diff named the mutated (subject, attribute): {r['fact_diff_named_mutated_key']}")
    print(f"  queue: {r['queue']['published']} events published; re-detecting the same snapshots added "
          f"{r['queue']['added_on_redetect']} and dropped {r['queue']['duplicates_dropped_on_redetect']} duplicates")
    for name in ("M0", "M6"):
        w, p = r["workers"][name], r["probes"][name]
        print(f"  worker {name}: processed {w['processed']} {w['by_type']}  actions {w['actions']}  "
              f"lag {w['lag']}  {w['seconds']}s" + (f"  ERRORS {w['errors']}" if w["errors"] else ""))
        print(f"      probes on the final state: {p['labels']}  CRAG {p['crag_mean']}  | deletes not retrievable: "
              f"{p['deleted_not_retrievable']}  creates retrievable: {p['created_retrievable']}")
    (out / "stream.json").write_text(json.dumps(r, indent=2, default=str))
    print(f"wrote {out / 'stream.json'}  ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
