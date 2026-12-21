"""
Build the WixQA cache folder (second corpus; real Wix Help Center articles, MIT licence).

Run from kgevo/:
    python -m scripts.build_wixqa_cache                      # all 6,221 articles, expert + simulated questions
    python -m scripts.build_wixqa_cache --n-docs 3000        # gold articles + a random fill
    python -m scripts.build_wixqa_cache --synthetic          # also the 6,221 LLM-generated questions

Writes data/wixqa/{subset_docs.jsonl, questions.jsonl, subset_plan.json}: the same layout as
run_erb_audit, so every existing `--cache-from` script runs on WixQA unchanged, e.g.
    python -m scripts.run_erb_audit --from-cache --cache-from data/wixqa --out data/wixqa --e1-cases 200
    python -m scripts.run_native_qa --cache-from data/wixqa --out data/wixqa_qa --collateral 60
    python -m scripts.run_maintenance_eval --cache-from data/wixqa --out data/wixqa_eval --seeds 5
Download: ~60 MB from Hugging Face (Wix/WixQA) on the first run.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from p1_data.loaders.enterprise_rag_bench import save_jsonl
from p1_data.loaders.wixqa import ALL_QA_CONFIGS, QA_CONFIGS, load_wixqa, summary


def subsample(docs, questions, n_docs: int, seed: int):
    """Keep every gold article (so questions stay answerable), fill the rest at random."""
    if not n_docs or n_docs >= len(docs):
        return list(docs), {"gold": 0, "fill": len(docs)}
    gold = {g for q in questions for g in q.expected_doc_ids}
    keep = [d for d in docs if d.doc_id in gold]
    rest = sorted((d for d in docs if d.doc_id not in gold), key=lambda d: d.doc_id)
    fill = random.Random(seed).sample(rest, max(0, min(len(rest), n_docs - len(keep))))
    return sorted(keep + fill, key=lambda d: d.doc_id), {"gold": len(keep), "fill": len(fill)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/wixqa")
    ap.add_argument("--n-docs", type=int, default=0, help="0 = the whole KB (6,221 articles)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--synthetic", action="store_true", help="include the LLM-generated wixqa_synthetic set")
    ap.add_argument("--cache-dir", default=None)
    a = ap.parse_args()
    docs, questions = load_wixqa(ALL_QA_CONFIGS if a.synthetic else QA_CONFIGS, cache_dir=a.cache_dir)
    docs, reasons = subsample(docs, questions, a.n_docs, a.seed)
    kept = {d.doc_id for d in docs}
    out = Path(a.out)
    save_jsonl(out / "subset_docs.jsonl", docs)
    save_jsonl(out / "questions.jsonl", questions)
    info = {**summary(docs, questions), "profile": "wixqa", "seed": a.seed, "by_reason": reasons,
            "questions_with_all_gold_kept": sum(1 for q in questions if q.expected_doc_ids
                                                and all(g in kept for g in q.expected_doc_ids))}
    (out / "subset_plan.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
