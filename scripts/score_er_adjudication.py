"""
Precision of entity resolution on REAL corpus mentions, from your hand labels.

    python -m scripts.run_link_eval ...            # writes data/erb_links/er_adjudication.csv
    # fill the "same_entity (y/n)" column: y = same real-world entity, n = different, ? = can't tell
    python -m scripts.score_er_adjudication data/erb_links/er_adjudication_labelled.csv

Reports precision of the accepted merges with a Wilson 95% interval, precision by score band, and, if the sheet
has a "suggested" column (pre-filled labels), how many of your labels differ from the suggestions.
If the sheet has a "weight" column (stratified sample of scored pairs, the default export), it also reports, for
each threshold, the estimated number of merges, their precision (stratified bootstrap 95% CI) and the share of the
true pairs (score >= 0.2) that the threshold keeps. Report that
count with the precision, so a reader can see the labels are yours.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

YES, NO = {"y", "yes", "1", "true", "same"}, {"n", "no", "0", "false", "different", "diff"}
BANDS = ((0.9, 1.01), (0.7, 0.9), (0.5, 0.7), (0.3, 0.5), (0.0, 0.3))


def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def _label(v: Optional[str]) -> Optional[bool]:
    v = (v or "").strip().lower()
    return True if v in YES else False if v in NO else None


def score_sheet(path: Path) -> Dict[str, object]:
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit(f"{path} is empty")
    cols = list(rows[0])
    lab_col = next((c for c in cols if c.lower().startswith("same_entity") or c.lower() == "label"), None)
    if lab_col is None:
        raise SystemExit(f"no label column (expected 'same_entity (y/n)' or 'label') in {cols}")
    sug_col = next((c for c in cols if c.lower().startswith("suggested")), None)
    labelled: List[Tuple[float, bool]] = []
    weighted: List[Tuple[float, bool, float]] = []
    has_w = "weight" in cols
    unsure = changed = compared = 0
    for r in rows:
        y = _label(r.get(lab_col))
        if y is None:
            unsure += 1
            continue
        labelled.append((float(r.get("score") or "nan"), y))
        if has_w:
            weighted.append((labelled[-1][0], y, float(r["weight"])))
        if sug_col:
            s = _label(r.get(sug_col))
            if s is not None:
                compared += 1
                changed += int(s != y)
    if "merged" in cols:     # stratified sheet: the headline is precision of the pairs merged at the run's threshold
        merged = [(float(r.get("score") or "nan"), _label(r.get(lab_col))) for r in rows if r.get("merged") == "1"]
        merged = [(sc, y) for sc, y in merged if y is not None]
        k, n = sum(y for _, y in merged), len(merged)
    else:
        k, n = sum(y for _, y in labelled), len(labelled)
    lo, hi = wilson(k, n)
    bands = {}
    for a, b in BANDS:
        xs = [y for s, y in labelled if a <= s < b]
        if xs:
            bl, bh = wilson(sum(xs), len(xs))
            bands[f"[{a:.1f}, {min(b, 1.0):.1f})"] = {"n": len(xs), "precision": round(sum(xs) / len(xs), 4),
                                                     "wilson95": [round(bl, 4), round(bh, 4)]}
    return {"sheet": str(path), "rows": len(rows), "labelled": len(labelled), "merged_labelled": n,
            "unsure_or_blank": unsure,
            "precision": round(k / n, 4) if n else None, "wilson95": [round(lo, 4), round(hi, 4)],
            "by_score_band": bands,
            "by_threshold": by_threshold(weighted) if has_w else None,
            "labels_changed_from_suggestions": {"changed": changed, "compared": compared} if sug_col else None}


THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def _wprec(rows, t):
    num = sum(w for s, y, w in rows if s >= t and y)
    den = sum(w for s, y, w in rows if s >= t)
    return num / den if den else float("nan")


def by_threshold(rows: List[Tuple[float, bool, float]], reps: int = 2000, seed: int = 0) -> Dict[str, dict]:
    """Rows are a stratified sample (weight = band size / rows sampled from the band). Estimates per threshold."""
    import random
    strata: Dict[float, list] = {}
    for r in rows:
        strata.setdefault(r[2], []).append(r)
    rng = random.Random(seed)
    boots = {t: [] for t in THRESHOLDS}
    for _ in range(reps):
        sample = [rng.choice(g) for g in strata.values() for _ in g]
        for t in THRESHOLDS:
            v = _wprec(sample, t)
            if v == v:
                boots[t].append(v)
    true_all = sum(w for s, y, w in rows if y)
    out = {}
    for t in THRESHOLDS:
        p = _wprec(rows, t)
        b = sorted(boots[t])
        ci = [round(b[int(0.025 * (len(b) - 1))], 4), round(b[int(0.975 * (len(b) - 1))], 4)] if b else [None, None]
        kept = sum(w for s, y, w in rows if s >= t and y)
        above = [(s, y, w) for s, y, w in rows if s >= t]
        census = bool(above) and all(abs(w - 1.0) < 1e-9 for _, _, w in above)
        if census:   # every pair above t was labelled: no sampling error, report a Wilson interval instead
            lo, hi = wilson(sum(y for _, y, _ in above), len(above))
            ci = [round(lo, 4), round(hi, 4)]
        out[f"{t:.1f}"] = {"labelled": sum(1 for s, _, _ in rows if s >= t),
                           "est_merges": round(sum(w for s, _, w in rows if s >= t), 1),
                           "precision": round(p, 4) if p == p else None, "ci95": ci,
                           "ci_kind": "wilson (all pairs labelled)" if census else "stratified bootstrap",
                           "share_of_true_pairs_kept": round(kept / true_all, 4) if true_all else None}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sheet", nargs="?", default="data/erb_links/er_adjudication.csv")
    ap.add_argument("--out", default=None, help="write the result as JSON here")
    a = ap.parse_args()
    res = score_sheet(Path(a.sheet))
    print(f"labelled {res['labelled']} of {res['rows']} pairs ({res['unsure_or_blank']} unsure/blank)")
    print(f"precision of accepted merges (n={res['merged_labelled']}): {res['precision']}  Wilson 95% [{res['wilson95'][0]}, {res['wilson95'][1]}]")
    for band, m in res["by_score_band"].items():
        print(f"  score {band}: n={m['n']:3d}  precision {m['precision']:.3f}  [{m['wilson95'][0]:.3f}, {m['wilson95'][1]:.3f}]")
    if res.get("by_threshold"):
        print("if the threshold were t (estimated from the stratified sample):")
        for t, m in res["by_threshold"].items():
            print(f"  t={t}: ~{m['est_merges']:7.1f} merges  precision {m['precision']}  95% {m['ci95']} ({m['ci_kind']})  "
                  f"true pairs kept {m['share_of_true_pairs_kept']}  (labelled {m['labelled']})")
    if res["labels_changed_from_suggestions"]:
        c = res["labels_changed_from_suggestions"]
        print(f"your labels differ from the pre-filled suggestions on {c['changed']} of {c['compared']} pairs")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
