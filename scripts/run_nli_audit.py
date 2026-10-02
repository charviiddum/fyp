"""
Free-text conflict audit on the corpus subset with the calibrated NLI model (roadmap step 7).

    python -m scripts.run_nli_audit --cache-from data/erb --calibration data/contradoc/nli_calibration.json

Reports conflict-question recall for the typed audit, the NLI audit, and their UNION, and writes an
adjudication sheet of the top flagged sentence pairs for precision labelling.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from p1_data.loaders.enterprise_rag_bench import load_documents_jsonl, load_questions_jsonl
from p2_estimation.nli import DEFAULT_MODEL, CrossEncoderNLI, LexicalNLI
from eval.erb_setup import build, conflict_question_recall, typed_only_audit
from eval.nli_audit import run_nli_audit

AT = datetime(2026, 1, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-from", default="data/erb")
    ap.add_argument("--out", default="data/erb_nli")
    ap.add_argument("--calibration", default="data/contradoc/nli_calibration.json")
    ap.add_argument("--threshold", type=float, default=None, help="override the calibrated threshold")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--stand-in", action="store_true")
    ap.add_argument("--max-pairs", type=int, default=5000)
    ap.add_argument("--min-title-sim", type=float, default=0.5)
    a = ap.parse_args()
    src, out = Path(a.cache_from), Path(a.out)
    if not (src / "subset_docs.jsonl").exists():
        raise SystemExit(f"No cached subset in {src}/ — run `python -m scripts.run_erb_audit --n-docs 5000` first.")
    thr = a.threshold
    if thr is None:
        if not Path(a.calibration).exists():
            raise SystemExit(f"{a.calibration} not found — run `python -m scripts.run_contradoc` first, or pass --threshold")
        thr = json.loads(Path(a.calibration).read_text())["threshold"]
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    s = build(load_documents_jsonl(src / "subset_docs.jsonl"), load_questions_jsonl(src / "questions.jsonl"), ingest_time=AT)
    typed = typed_only_audit(s, AT).conflicts
    scorer = LexicalNLI() if a.stand_in else CrossEncoderNLI(a.model)
    print(f"[{time.time() - t0:5.1f}s] NLI audit with {scorer.name}, threshold {thr} …")
    r = run_nli_audit(s, scorer, threshold=thr, at=AT, min_title_sim=a.min_title_sim, max_pairs=a.max_pairs,
                      sheet_path=out / "nli_adjudication.csv")
    rec_t = conflict_question_recall(typed, s.questions)
    rec_u = conflict_question_recall(list(typed) + list(r["conflicts"]), s.questions)
    print(f"  sibling document pairs {r['sibling_doc_pairs']}; candidate sentence pairs {r['candidate_sentence_pairs']}"
          f" (scored {r['scored_pairs']}); flagged {r['flagged']} across {r['documents_in_flagged_pairs']} documents")
    print(f"  conflict-question recall:  typed {rec_t['hit']}/{rec_t['n_conflicting_questions']}   "
          f"NLI {r['conflict_question_recall']['hit']}/{r['conflict_question_recall']['n_conflicting_questions']}   "
          f"union {rec_u['hit']}/{rec_u['n_conflicting_questions']}")
    lf = r["lift"]
    print(f"  lift check: flagged {lf['flag_rate_all_doc_pairs']:.1%} of all {lf['doc_pairs_with_candidates']} candidate "
          f"document pairs vs {lf['flag_rate_conflicting_question_doc_pairs']:.1%} of the "
          f"{lf['conflicting_question_doc_pairs_with_candidates']} conflicting-question document pairs  ->  lift {lf['lift']}")
    if lf["lift"] is not None and lf["lift"] < 1.5:
        print("  NOTE: lift < 1.5 — recall on the conflicting questions is largely what flagging at this rate would give by chance")
    new = sorted(set(rec_u["hit_ids"]) - set(rec_t["hit_ids"]))
    print(f"  questions found ONLY by NLI: {new or 'none'}")
    res = {k: v for k, v in r.items() if k != "conflicts"}
    res.update({"typed_recall": {k: v for k, v in rec_t.items()}, "union_recall": {k: v for k, v in rec_u.items()},
                "nli_only_questions": new, "seconds": round(time.time() - t0, 1)})
    (out / "nli_audit.json").write_text(json.dumps(res, indent=2, default=str))
    print(f"wrote {out / 'nli_audit.json'} and {out / 'nli_adjudication.csv'} (label the last column)  ({res['seconds']}s)")
    if a.stand_in:
        print("  NOTE: lexical stand-in — not an NLI result; do not report.")


if __name__ == "__main__":
    main()
