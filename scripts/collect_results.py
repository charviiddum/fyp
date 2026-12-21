"""Copy the small summary outputs of experiment runs from data/ into results/<date>/ so they can be committed.

data/ is git-ignored (it holds the corpora, caches and large per-case outputs). The numbers the report cites live in
small summary files (summary.json, gnn_results.json, e2e_summary.json, efficacy.json, ...). This script copies those
to results/<date>/outputs/<their data/ sub-path> (not ".../data/", which .gitignore excludes at any depth) and writes
MANIFEST.json with the code version (git commit, dirty flag), a checksum and the size of every copied file.
Inputs (corpora, question sets, case dumps) and anything over --max-mb are skipped.

    python -m scripts.collect_results                      # data/ -> results/<today>/
    python -m scripts.collect_results --date 2026-12-21 --only erb_e2e erb_xs
    python -m scripts.collect_results --dry-run

Save the console output of a run next to it with tee, for example:

    python -m scripts.run_e2e_maintenance ... 2>&1 | tee results/$(date +%F)/e2e_maintenance.log
"""
from __future__ import annotations

import argparse
import datetime as _dt
import fnmatch
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Sequence

KEEP_SUFFIXES = (".json", ".csv", ".yaml", ".yml", ".md", ".txt", ".log")
# Inputs and bulky intermediates: never results.
SKIP_PATTERNS = (
    "*.jsonl", "*.graphml", "*.npy", "*.npz", "*.pkl", "*.parquet", "*.sqlite",
    "subset_plan.json", "domains.yaml", "domain_keywords.yaml", "sources.yaml", "acl.yaml", "costs.yaml",
)
SKIP_DIRS = {"__pycache__", ".git", "gitlab-handbook", "hf_cache", ".cache"}


def _git(args: Sequence[str], cwd: Path) -> Optional[str]:
    try:
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def code_version(repo: Path) -> Dict[str, object]:
    status = _git(["status", "--porcelain", "--untracked-files=no"], repo)
    return {"commit": _git(["rev-parse", "HEAD"], repo), "branch": _git(["rev-parse", "--abbrev-ref", "HEAD"], repo),
            "dirty": bool(status) if status is not None else None}


def select(data: Path, *, max_bytes: int, only: Optional[Sequence[str]] = None):
    """Yield (path, reason) pairs: reason None = copy, otherwise why it is skipped."""
    for p in sorted(data.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(data)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if only and rel.parts[0] not in only:
            continue
        if p.suffix.lower() not in KEEP_SUFFIXES:
            continue
        if any(fnmatch.fnmatch(p.name, pat) for pat in SKIP_PATTERNS):
            yield p, "input or bulky format"
            continue
        if p.stat().st_size > max_bytes:
            yield p, f"larger than {max_bytes // (1024 * 1024)} MB"
            continue
        yield p, None


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def collect(data: Path, out: Path, *, repo: Path, max_bytes: int, only: Optional[Sequence[str]] = None,
            dry_run: bool = False) -> Dict[str, object]:
    copied: List[Dict[str, object]] = []
    skipped: List[Dict[str, str]] = []
    for p, reason in select(data, max_bytes=max_bytes, only=only):
        rel = p.relative_to(data)
        if reason:
            skipped.append({"file": str(rel), "reason": reason})
            continue
        dest = out / "outputs" / rel
        if not dry_run:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
        copied.append({"file": str(rel), "bytes": p.stat().st_size, "sha256": sha256(p),
                       "modified": _dt.datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds")})
    manifest = {"collected_at": _dt.datetime.now().isoformat(timespec="seconds"), "source": str(data),
                "code": code_version(repo), "copied": copied, "skipped": skipped}
    if not dry_run:
        out.mkdir(parents=True, exist_ok=True)
        mpath = out / "MANIFEST.json"
        if mpath.exists():  # keep earlier collections of the same day
            old = json.loads(mpath.read_text())
            manifest["earlier"] = ([old] if "earlier" not in old else [*old.pop("earlier"), old])
        mpath.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data", help="run-output root (default data/)")
    ap.add_argument("--results", default="results", help="results root (default results/)")
    ap.add_argument("--date", default=_dt.date.today().isoformat(), help="results/<date>/ (default today)")
    ap.add_argument("--only", nargs="*", help="only these data/ sub-directories, e.g. erb_e2e erb_xs")
    ap.add_argument("--max-mb", type=float, default=5.0, help="skip files larger than this (default 5 MB)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    repo = Path(__file__).resolve().parents[1]
    data = Path(a.data)
    if not data.is_dir():
        raise SystemExit(f"{data}/ not found: run from the repository root after an experiment")
    out = Path(a.results) / a.date
    m = collect(data, out, repo=repo, max_bytes=int(a.max_mb * 1024 * 1024), only=a.only, dry_run=a.dry_run)
    for c in m["copied"]:
        print(f"  copy  data/{c['file']}  ({c['bytes']:,} B)")
    for s in m["skipped"]:
        print(f"  skip  data/{s['file']}  ({s['reason']})")
    code = m["code"]
    print(f"{len(m['copied'])} files {'would be ' if a.dry_run else ''}copied to {out}/outputs/; "
          f"code {code['commit'] or 'unknown'}{' (uncommitted changes!)' if code['dirty'] else ''}")
    if not a.dry_run:
        print(f"next: git add {out} && git commit -m 'Results {a.date}'")


if __name__ == "__main__":
    main()
