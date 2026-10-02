"""
Run from kgevo/:
    python -m scripts.run_erb_audit --n-docs 5000               # first run: downloads + caches subset
    python -m scripts.run_erb_audit --from-cache                # later runs: no HF access needed
    python -m scripts.run_erb_audit --from-cache --e1-cases 200 # add the E1 estimator smoke test

Outputs in data/erb/:
    subset_docs.jsonl, questions.jsonl, subset_plan.json   (cache + reproducibility record)
    audit_summary.json                                      (the numbers to bring to review)
    adjudication_top100.csv                                 (manual labelling sheet)
    e1_fact_level.json, e1_injected.json                    (if --e1-cases)

Decision rule for the week-4 gate (handoff §13.4, risk row 1):
    conflicts >= 50  -> natural setting is viable
    conflicts  < 50  -> use mutation-engine injection; report natural and injected separately
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from p1_data.loaders.enterprise_rag_bench import (fetch_documents, load_documents_jsonl, load_hf,
                                                  load_questions_jsonl, parse_questions, save_jsonl,
                                                  select_subset)
from eval.erb_setup import (build, conflict_question_recall, export_adjudication, run_e1, stale_copies_from_updates,
                            summarise, typed_only_audit)

INGEST_TIME = datetime(2026, 1, 1)       # system time of ingestion (corpus has no timestamps)
AUDIT_TIME = datetime(2026, 1, 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-docs", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/erb")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--from-cache", action="store_true")
    ap.add_argument("--e1-cases", type=int, default=0)
    ap.add_argument("--e1-train", type=int, default=0, help="supervised E1 (B9 LightGBM): training mutation cases")
    ap.add_argument("--e1-test", type=int, default=150, help="supervised E1: test cases (disjoint documents)")
    ap.add_argument("--legacy", action="store_true", help="increment-2 extractor (for before/after comparison)")
    ap.add_argument("--cache-from", default=None, help="read the cached subset from this folder (default: --out)")
    a = ap.parse_args()
    out = Path(a.out)
    t0 = time.time()

    if a.from_cache:
        src = Path(a.cache_from) if a.cache_from else out
        if not (src / "subset_docs.jsonl").exists():
            raise SystemExit(f"No cached subset in {src}/. Run once without --from-cache, "
                             f"or point --cache-from at the folder that has subset_docs.jsonl.")
        docs = load_documents_jsonl(src / "subset_docs.jsonl")
        questions = load_questions_jsonl(src / "questions.jsonl")
        out.mkdir(parents=True, exist_ok=True)
        print(f"loaded cache: {len(docs)} docs, {len(questions)} questions")
    else:
        questions = parse_questions(load_hf("questions", a.cache_dir))
        ds = load_hf("documents", a.cache_dir)
        print(f"corpus: {len(ds)} docs; selecting subset …")
        meta = zip(ds["doc_id"], ds["source_type"], ds["title"])
        plan = select_subset(meta, questions, n_docs=a.n_docs, seed=a.seed)
        docs = fetch_documents(ds, plan.doc_ids)
        save_jsonl(out / "subset_docs.jsonl", docs)
        save_jsonl(out / "questions.jsonl", questions)
        (out / "subset_plan.json").write_text(json.dumps(
            {"n_docs": len(plan.doc_ids), "seed": plan.seed, "quotas": plan.quotas,
             "by_source": plan.counts_by_source, "by_reason": plan.counts_by_reason}, indent=2))
        print(f"subset: {len(docs)} docs  by reason={plan.counts_by_reason}")
    print(f"[{time.time() - t0:5.1f}s] building graph, edges, facts, BM25 …")

    s = build(docs, questions, ingest_time=INGEST_TIME, precision_mode=not a.legacy)
    print(f"[{time.time() - t0:5.1f}s] auditing (typed path) …")
    audit = typed_only_audit(s, AUDIT_TIME)
    summary = summarise(s, audit)
    summary["conflict_question_recall"] = conflict_question_recall(audit.conflicts, questions)
    summary["seconds"] = round(time.time() - t0, 1)
    (out / "audit_summary.json").write_text(json.dumps(summary, indent=2))
    n = export_adjudication(s, audit, out / "adjudication_top100.csv")
    stale = stale_copies_from_updates(s)
    summary["stale_copies_via_in_text_updates"] = len(stale)
    (out / "audit_summary.json").write_text(json.dumps(summary, indent=2))
    if stale:
        import csv
        with (out / "stale_copies.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(stale[0]) + ["LABEL_is_stale(y/n)"])
            w.writeheader()
            for row in stale:
                w.writerow({**row, "LABEL_is_stale(y/n)": ""})
    print(f"stale copies via in-text updates: {len(stale)}  (-> stale_copies.csv)")
    print("extraction funnel:", summary.get("extraction_funnel"))
    print(json.dumps({k: v for k, v in summary.items() if not isinstance(v, dict)}, indent=2))
    cqr = summary["conflict_question_recall"]
    print(f"conflict-question recall: {cqr['hit']}/{cqr['n_conflicting_questions']}")
    print(f"adjudication sheet: {n} rows -> {out / 'adjudication_top100.csv'}")
    gate = "VIABLE (natural)" if summary["conflicts"] >= 50 else "USE INJECTION (report natural + injected)"
    print(f"week-4 gate: {summary['conflicts']} conflicts -> {gate}")

    if a.e1_cases:
        for mode in ("FACT_LEVEL", "INJECTED"):
            print(f"[{time.time() - t0:5.1f}s] E1 smoke, {mode}, {a.e1_cases} cases …")
            res = run_e1(s, a.e1_cases, mode=mode, at=AUDIT_TIME, effective=AUDIT_TIME)
            (out / f"e1_{mode.lower()}.json").write_text(json.dumps(res, indent=2))
            print(f"  {'estimator':16s} {'P':>6s} {'R':>6s} {'F1':>6s} {'PR-AUC':>7s} {'R@|gold|':>9s} {'n':>5s}")
            for name, m in sorted(res.items()):
                print(f"  {name:16s} {m['precision']:6.3f} {m['recall']:6.3f} {m['f1']:6.3f} {m['pr_auc']:7.3f}"
                      f" {m['recall_at_budget']:9.3f} {m['n_cases']:5d}")
    if a.e1_train:
        from eval.e1_supervised import run_e1_supervised
        for mode in ("FACT_LEVEL", "INJECTED"):
            print(f"[{time.time() - t0:5.1f}s] supervised E1, {mode}: train {a.e1_train} / test {a.e1_test} cases …")
            r = run_e1_supervised(s, a.e1_train, a.e1_test, mode=mode, at=AUDIT_TIME)
            (out / f"e1_supervised_{mode.lower()}.json").write_text(json.dumps(r, indent=2, default=str))
            print(f"  split: {r['split']}  train cases {r['train_cases']}  test cases with gold "
                  f"{r['test_cases_with_gold']}  candidate-pool recall {r['candidate_recall']}")
            for name in ("B9_LGBM", "B9_LGBM_nofact", "B9_LGBM_content"):
                if f"{name}_error" in r:
                    print(f"  {name}: {r[name + '_error']}")
                elif f"{name}_backend" in r:
                    top = list(r[f"{name}_importance"].items())[:5]
                    print(f"  {name}: backend {r[name + '_backend']}, {r[name + '_train_rows']} rows "
                          f"({r[name + '_train_positives']} positive); top features {top}")
            print(f"  {'estimator':16s} {'P':>6s} {'R':>6s} {'F1':>6s} {'PR-AUC':>7s} {'R@|gold|':>9s} {'n':>5s}")
            for name, m in sorted(r["metrics"].items()):
                print(f"  {name:16s} {m['precision']:6.3f} {m['recall']:6.3f} {m['f1']:6.3f} {m['pr_auc']:7.3f}"
                      f" {m['recall_at_budget']:9.3f} {m['n_cases']:5d}")
    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
