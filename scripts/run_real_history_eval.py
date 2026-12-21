"""
REAL_HISTORY maintenance evaluation on the GitLab Handbook (needs the cache from build_handbook_cache).

Run from kgevo/:
    python -m scripts.run_real_history_eval --cache-from data/ghb --out data/ghb_eval
    python -m scripts.run_real_history_eval --cache-from data/ghb --strategies M0,M1,M6,M7,M8 --all-changes

Every real value replacement that can be located in the T0 snapshot (and, by default, has at least one copy)
is one case; all strategies are run on it exactly as in run_maintenance_eval (fork of the T0 graph, BM25
top-k, extractive reader, CRAG). On top, the history says what happened to each copy (propagated by the
author in the same commit, fixed later, or still stale at T1).

Outputs in --out:
    cases.csv          one row per case: the commit, old/new line, value, number of copies
    copy_labels.csv    one row per (case, copy): real outcome of the copy + lag; still_old_at_T1 rows are the
                       manual adjudication sheet (LABEL column)
    records.csv        one row per (case, strategy)
    summary.json       per-strategy rates and CRAG (all / exposed / confirmed-stale cases), paired tests vs M6,
                       skip reasons, copy-label summary
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path


def _write_csv(path: Path, rows, extra=()):
    rows = list(rows)
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) + list(extra))
        w.writeheader()
        for r in rows:
            w.writerow({**r, **{e: "" for e in extra}})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-from", default="data/ghb")
    ap.add_argument("--out", default="data/ghb_eval")
    ap.add_argument("--strategies", default="M0,M1,M2,M3,M4,M5,M6,M7,M8")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--all-changes", action="store_true", help="also cases with no copy (maintenance cannot help)")
    ap.add_argument("--max-cases", type=int, default=0)
    a = ap.parse_args()

    from p1_data.loaders.enterprise_rag_bench import load_documents_jsonl, load_questions_jsonl
    from p1_data.loaders.gitlab_handbook import RealChange
    from p2_estimation.erb_lexicon import erb_extractor, normalise_title
    from serving.bm25 import BM25
    from eval.erb_setup import build
    from eval.maintenance_eval import paired_vs, run, summarise
    from eval.real_history_eval import (MODE, as_dicts, case_rows, cases_from_changes, label_summary,
                                        staleness_labels)

    root, out = Path(a.cache_from), Path(a.out)
    windows = sorted((d for d in root.glob("w*") if (d / "real_changes.jsonl").exists()),
                     key=lambda d: int(d.name[1:]) if d.name[1:].isdigit() else 0)
    if (root / "real_changes.jsonl").exists():
        windows = [root]
    if not windows:
        raise SystemExit(f"No handbook cache in {root}/ — run `python -m scripts.build_handbook_cache` first.")
    plans = [json.loads((w / "subset_plan.json").read_text()) for w in windows]
    profiles = {p.get("profile", "handbook") for p in plans}
    if len(profiles) != 1:
        raise SystemExit(f"windows were built with different profiles: {profiles}")
    profile = profiles.pop()
    if os.environ.setdefault("KGEVO_CORPUS", profile) != profile:
        raise SystemExit(f"KGEVO_CORPUS={os.environ['KGEVO_CORPUS']!r} but the cache was built with {profile!r}")
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    strategies = tuple(x.strip() for x in a.strategies.split(",") if x.strip())
    cases, records, labels, origin, skipped = [], [], [], {}, Counter()

    for w, plan in zip(windows, plans):
        t0, t1 = datetime.fromisoformat(plan["t0"]), datetime.fromisoformat(plan["t1"])
        docs = load_documents_jsonl(w / "subset_docs.jsonl")
        t1_docs = {d.doc_id: d for d in load_documents_jsonl(w / "t1_docs.jsonl")}
        changes = [RealChange(**json.loads(l)) for l in (w / "real_changes.jsonl").read_text().splitlines()
                   if l.strip()]
        print(f"\n[{w.name}] {len(docs)} pages at T0, {len(changes)} real value replacements in "
              f"({plan['t0']}, {plan['t1']}]  (profile {profile})")
        s = build(docs, load_questions_jsonl(w / "questions.jsonl"), ingest_time=t0)
        print(f"[{time.time() - started:5.1f}s] graph: {s.ingest_stats.chunks} chunks, {s.n_facts} facts")
        at = t1 + timedelta(days=1)
        wc, wsk, worig = cases_from_changes(s, changes, at=at, require_copies=not a.all_changes)
        wc.sort(key=lambda c: c.effective)
        if a.max_cases:
            wc = wc[:a.max_cases]
        skipped.update(wsk)
        print(f"cases: {len(wc)}; skipped: {dict(wsk)}")
        if not wc:
            continue
        ex = erb_extractor(s.whitelist)
        titles = {d.doc_id: d.title for d in docs}

        def still_old(doc, key, old, t1_docs=t1_docs, ex=ex, titles=titles):
            d = t1_docs.get(doc)
            if d is None:
                return None
            fs = ex.extract(d.content, artifact_id="t1", source_id="confluence", domain="general",
                            subject_hint=normalise_title(titles.get(doc, "")))
            return any((f.subject, f.attribute) == key and f.value.strip().lower() == old.strip().lower()
                       for f in fs)

        labels += staleness_labels(s, wc, changes, worig, still_old)
        chunks = {n.artifact_id: n.content for n in s.graph.nodes("CHUNK", retrievable_only=True)}

        def prog(i, n):
            print(f"    case {i + 1}/{n}      ", end="\r", flush=True)
        records += run(s, BM25(chunks), n_cases=len(wc), mode=MODE, at=at, k=a.k, strategies=strategies,
                       cases=wc, include_v1=False, ablation=False, progress=prog)
        print()
        cases += wc
        origin.update(worig)
    if not cases:
        raise SystemExit("no usable real changes — widen the windows or use --all-changes")
    lsum = label_summary(labels)
    print(f"\ncases: {len(cases)}; skipped: {dict(skipped)}\ncopies: {lsum}")
    confirmed = {l.case_id for l in labels if l.label in ("propagated_same_commit", "fixed_later")}
    plan = {"windows": [{k: p[k] for k in ("t0", "t1", "n_docs", "history")} for p in plans], "profile": profile}
    _write_csv(out / "cases.csv", case_rows(cases, origin))
    _write_csv(out / "copy_labels.csv", as_dicts(labels), extra=("LABEL_is_real_copy(y/n)",))
    _write_csv(out / "records.csv", as_dicts(records))
    summary = {"plan": plan, "cases": len(cases), "skipped": dict(skipped), "copy_labels": lsum,
               "cases_with_confirmed_stale_copy": len(confirmed), "by_subset": {}}
    subsets = {"all": records, "exposed": [r for r in records if r.exposed],
               "confirmed_stale": [r for r in records if r.case_id in confirmed]}
    for name, rs in subsets.items():
        if rs:
            summary["by_subset"][name] = {"n_cases": len({r.case_id for r in rs}), **summarise(rs).get("all", {}),
                                          "paired_vs_M6": paired_vs(rs, "M6", "all")}
    summary["seconds"] = round(time.time() - started, 1)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    for name, b in summary["by_subset"].items():
        print(f"\n[{name}] {b['n_cases']} cases")
        print("  strategy      correct  stale wrong refused  CRAG (95% CI)        cost")
        for strat in strategies:
            v = b.get(strat)
            if not v:
                continue
            ci = v["crag_ci95"]
            print(f"  {strat:12s} {v['correct']:7d} {v['stale']:6d} {v['wrong'] + v['mixed']:5d} {v['refused']:7d}"
                  f"  {v['crag_mean']:+.2f} ({ci[0]:+.2f},{ci[1]:+.2f})  {v['cost_mean']:9.2f}")
        for strat, v in b["paired_vs_M6"].items():
            print(f"  M6 - {strat:8s} {v['mean_diff']:+.2f} ({v['ci95'][0]:+.2f},{v['ci95'][1]:+.2f})"
                  f"  p={v['p_ref_not_better']:.3f}  n={v['n']}")
    print(f"\nwrote cases.csv, copy_labels.csv, records.csv, summary.json to {out}/  ({summary['seconds']}s)")


if __name__ == "__main__":
    main()
