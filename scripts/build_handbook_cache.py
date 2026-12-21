"""
Build the GitLab Handbook cache: a snapshot at T0 plus the REAL value replacements made in (T0, T1].

One-off download (~400 MB; images above 512 KB skipped):
    git clone --shallow-since=2025-01-01 --filter=blob:limit=512k --no-checkout --single-branch \\
        https://gitlab.com/gitlab-com/content-sites/handbook.git data/gitlab-handbook

Run from kgevo/:
    python -m scripts.build_handbook_cache --repo data/gitlab-handbook --t0 2025-07-01 --t1 2026-07-01
    python -m scripts.build_handbook_cache --repo data/gitlab-handbook --sections support,people-group,total-rewards

Writes --out (default data/ghb/):
    subset_docs.jsonl   pages at T0 (same layout as run_erb_audit, so --cache-from scripts work too)
    questions.jsonl     empty (the handbook has no QA set; probes come from the fact oracle)
    t1_docs.jsonl       the same pages at T1 (to tell which copies were still stale at the end)
    real_changes.jsonl  one row per typed value replaced by a commit (old/new line, commit, date)
    subset_plan.json    revisions, dates, page counts by section, change stats, licence

The extraction profile `handbook` (p2_estimation/corpus_profiles.py) is switched on here and must be on for
every later run on this cache (run_real_history_eval sets it; for other scripts: KGEVO_CORPUS=handbook).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="data/gitlab-handbook")
    ap.add_argument("--t0", default="2025-07-01", help="snapshot date (the corpus)")
    ap.add_argument("--t1", default="2026-07-01", help="end of the change window")
    ap.add_argument("--sections", default="", help="comma list of handbook sections (default: all)")
    ap.add_argument("--out", default="data/ghb")
    a = ap.parse_args()
    prof = os.environ.setdefault("KGEVO_CORPUS", "handbook")
    if prof != "handbook":
        raise SystemExit(f"KGEVO_CORPUS={prof!r}; the handbook cache must be built with the 'handbook' profile")

    from p1_data.loaders.enterprise_rag_bench import save_jsonl
    from p1_data.loaders.gitlab_handbook import (LICENCE, REPO_URL, read_pages, real_changes, rev_at, section_of,
                                                 snapshot)
    from p2_estimation.erb_lexicon import build_codename_whitelist, erb_extractor, normalise_title

    repo, out = Path(a.repo), Path(a.out)
    if not (repo / ".git").exists() and not (repo / "HEAD").exists():
        raise SystemExit(f"{repo} is not a git clone; see this script's docstring for the clone command")
    sections = [s.strip() for s in a.sections.split(",") if s.strip()] or None
    t = time.time()
    r0, r1 = rev_at(repo, a.t0), rev_at(repo, a.t1)
    docs, paths = snapshot(repo, r0, sections=sections)
    print(f"[{time.time() - t:5.1f}s] T0 {a.t0} ({r0[:10]}): {len(docs)} pages")

    # Same subject resolution as eval.erb_setup.build: corpus whitelist + the page's normalised title.
    ex = erb_extractor(build_codename_whitelist([d.content for d in docs]))
    hint = {d.doc_id: normalise_title(d.title) for d in docs}

    def extract_for(did):
        return lambda line: ex.extract(line, artifact_id="line", source_id="confluence", domain="general",
                                       subject_hint=hint[did])

    def prog(i, n):
        if i % 200 == 0:
            print(f"    commit {i}/{n}      ", end="\r", flush=True)
    changes, stats, paths_t1 = real_changes(repo, r0, r1, paths, extract_for, progress=prog)
    print()
    t1_docs = read_pages(repo, r1, paths_t1)              # T0 pages at T1, renames followed
    print(f"T1 {a.t1} ({r1[:10]}): {len(t1_docs)} of the T0 pages still exist")
    out.mkdir(parents=True, exist_ok=True)
    save_jsonl(out / "subset_docs.jsonl", docs)
    save_jsonl(out / "questions.jsonl", [])
    save_jsonl(out / "t1_docs.jsonl", t1_docs)
    save_jsonl(out / "real_changes.jsonl", changes)
    info = {"corpus": "gitlab_handbook", "repo": REPO_URL, "licence": LICENCE, "profile": "handbook",
            "t0": a.t0, "t1": a.t1, "rev_t0": r0, "rev_t1": r1, "sections": sections or "all",
            "n_docs": len(docs), "n_docs_at_t1": len(t1_docs),
            "by_section": dict(Counter(section_of(paths[d.doc_id]) for d in docs).most_common()),
            "history": stats, "changes_by_attribute": dict(Counter(c.attribute for c in changes).most_common()),
            "pages_with_changes": len({c.doc_id for c in changes}), "seconds": round(time.time() - t, 1)}
    (out / "subset_plan.json").write_text(json.dumps(info, indent=2))
    print(json.dumps({k: v for k, v in info.items() if k != "by_section"}, indent=2))


if __name__ == "__main__":
    main()
