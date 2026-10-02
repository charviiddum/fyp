"""
eval/adjudication_benchmark.py — replay adjudicated real-corpus conflicts offline.

Each labelled row of an adjudication sheet holds two REAL EnterpriseRAG-Bench sentences
with their titles and sources. We rebuild a two-document mini-corpus per row (one
document when both sentences came from the same doc), run the audit, and ask whether
the pair is still flagged. This measures detector changes against human labels without
re-downloading the corpus.

Limits (state them when reporting): sentences are truncated to ≤400 chars; the entity
whitelist is built from the 200 sheet sentences, not the full corpus; and the sheet was
drawn from the OLD detector's top clusters, so it measures false-positive removal and
true-positive retention, not recall on conflicts the old detector never found.
"""
from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from p1_data.loaders.enterprise_rag_bench import ErbDocument, parse_questions
from p2_estimation.erb_lexicon import build_codename_whitelist
from eval.erb_setup import build, typed_only_audit

T = datetime(2026, 1, 1)
LABEL_COL = "LABEL_is_conflict(y/n/unsure)"


@dataclass
class BenchResult:
    mode: str
    n: int
    tp_kept: int
    tp_total: int
    fp_flagged: int
    fp_total: int
    flagged_by_category: Dict[str, int]

    @property
    def precision(self) -> float:
        flagged = self.tp_kept + self.fp_flagged
        return self.tp_kept / flagged if flagged else float("nan")


def _row_docs(r: Dict[str, str]) -> List[ErbDocument]:
    if r["doc_a"] == r["doc_b"]:
        return [ErbDocument(r["doc_a"], r["source_a"], r["title_a"], f"{r['sentence_a']}\n\n{r['sentence_b']}")]
    return [ErbDocument(r["doc_a"], r["source_a"], r["title_a"], r["sentence_a"]),
            ErbDocument(r["doc_b"], r["source_b"], r["title_b"], r["sentence_b"])]


def load_rows(path: Path) -> List[Dict[str, str]]:
    with Path(path).open() as fh:
        return [r for r in csv.DictReader(fh) if (r.get(LABEL_COL) or "").strip().lower() in ("y", "n")]


def run(path: Path, precision_mode: bool, whitelist: Optional[set] = None) -> BenchResult:
    rows = load_rows(path)
    wl = whitelist if whitelist is not None else build_codename_whitelist(
        [r["sentence_a"] for r in rows] + [r["sentence_b"] for r in rows])
    qs = parse_questions([])
    tp_kept = fp_flagged = 0
    by_cat: Counter = Counter()
    for r in rows:
        s = build(_row_docs(r), qs, ingest_time=T, precision_mode=precision_mode, whitelist=wl)
        flagged = bool(typed_only_audit(s, T, include_intra_document=not precision_mode,
                                        context_threshold=0.4 if precision_mode else 0.3).conflicts)
        is_true = r[LABEL_COL].strip().lower() == "y"
        if flagged:
            by_cat[r.get("failure_category", "?")] += 1
            tp_kept += is_true
            fp_flagged += not is_true
    tp_total = sum(r[LABEL_COL].strip().lower() == "y" for r in rows)
    return BenchResult("precision" if precision_mode else "legacy", len(rows), tp_kept, tp_total, fp_flagged,
                       len(rows) - tp_total, dict(by_cat))


if __name__ == "__main__":
    import sys
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "tests/fixtures/erb_adjudication_v1.csv")
    for mode in (False, True):
        b = run(path, mode)
        print(f"{b.mode:10s} flagged TP {b.tp_kept}/{b.tp_total}  FP {b.fp_flagged}/{b.fp_total}  "
              f"precision={b.precision:.3f}  by_category={b.flagged_by_category}")
