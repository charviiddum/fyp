"""
E4 — the consistency (debt) audit on a REAL enterprise-style corpus: RAGBench TechQA (roadmap step 8).

    python -m scripts.run_ragbench_audit --subset techqa --split test --max-docs 3000

Runs the typed audit and the NLI free-text audit (threshold from scripts.run_contradoc) and writes adjudication
sheets for precision labelling. RAGBench has no 'Conflicting Info' questions, so precision (from the sheets) is
the measure here, not recall.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

from p1_data.loaders.ragbench import load_ragbench_documents
from p2_estimation.nli import DEFAULT_MODEL, CrossEncoderNLI, LexicalNLI
from eval.erb_setup import build, conflict_clusters, typed_only_audit
from eval.nli_audit import run_nli_audit

AT = datetime(2026, 1, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="techqa")
    ap.add_argument("--split", default="test")
    ap.add_argument("--max-docs", type=int, default=3000)
    ap.add_argument("--source", default="confluence", help="source each document is mapped to (stated assumption)")
    ap.add_argument("--out", default="data/ragbench_audit")
    ap.add_argument("--calibration", default="data/contradoc/nli_calibration.json")
    ap.add_argument("--no-nli", action="store_true")
    ap.add_argument("--stand-in", action="store_true")
    ap.add_argument("--max-pairs", type=int, default=5000)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    docs = load_ragbench_documents(a.subset, a.split, source=a.source, max_docs=a.max_docs)
    print(f"[{time.time() - t0:5.1f}s] RAGBench {a.subset}/{a.split}: {len(docs)} unique documents (source := {a.source})")
    s = build(docs, [], ingest_time=AT)
    typed = typed_only_audit(s, AT).conflicts
    clusters = conflict_clusters(typed)
    print(f"[{time.time() - t0:5.1f}s] typed audit: {len(typed)} conflicts in {len(clusters)} clusters "
          f"({len(s.graph.all_facts())} typed facts)")
    with (out / "typed_adjudication.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["conflict_id", "kind", "score", "chunk_a", "value_a", "chunk_b", "value_b",
                    "label (1 = real conflict, 0 = not)"])
        for c in sorted(typed, key=lambda c: -c.score)[:50]:
            fa, fb = s.graph.get_fact(c.fact_a), s.graph.get_fact(c.fact_b)
            w.writerow([c.conflict_id, c.kind, c.score, c.artifact_a, f"{fa.subject} / {fa.attribute} = {fa.value}",
                        c.artifact_b, f"{fb.subject} / {fb.attribute} = {fb.value}", ""])
    res = {"subset": a.subset, "split": a.split, "documents": len(docs), "typed_conflicts": len(typed),
           "typed_clusters": len(clusters)}
    if not a.no_nli:
        thr = json.loads(Path(a.calibration).read_text())["threshold"] if Path(a.calibration).exists() else None
        if thr is None:
            raise SystemExit(f"{a.calibration} not found — run scripts.run_contradoc first, or pass --no-nli")
        scorer = LexicalNLI() if a.stand_in else CrossEncoderNLI(DEFAULT_MODEL)
        r = run_nli_audit(s, scorer, threshold=thr, at=AT, max_pairs=a.max_pairs,
                          sheet_path=out / "nli_adjudication.csv")
        print(f"[{time.time() - t0:5.1f}s] NLI audit (threshold {thr}): sibling document pairs {r['sibling_doc_pairs']}, "
              f"candidate sentence pairs {r['candidate_sentence_pairs']} (scored {r['scored_pairs']}), "
              f"flagged {r['flagged']} across {r['documents_in_flagged_pairs']} documents")
        res.update({k: v for k, v in r.items() if k not in ("conflicts", "lift", "conflict_question_recall",
                                                             "hit_question_ids")})
    (out / "ragbench_audit.json").write_text(json.dumps(res, indent=2, default=str))
    print(f"wrote {out}/ragbench_audit.json, typed_adjudication.csv" + ("" if a.no_nli else ", nli_adjudication.csv")
          + f" — label the last column for precision  ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
