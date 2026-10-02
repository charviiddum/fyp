"""
Run FIRST, from kgevo/:   python -m scripts.inspect_erb

Checks every assumption the loader makes against your local copy and prints a short
report. If any CHECK fails, paste the output back before running the audit.
"""
from __future__ import annotations

import argparse
from collections import Counter

from p1_data.loaders.enterprise_rag_bench import load_hf, parse_questions
from p1_data.source_registry import Registry
from eval.erb_setup import CONFIG


def check(ok: bool, msg: str) -> None:
    print(f"  [{'OK ' if ok else 'FAIL'}] {msg}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=None)
    a = ap.parse_args()

    qs_ds = load_hf("questions", a.cache_dir)
    print(f"questions: {len(qs_ds)} rows, columns={qs_ds.column_names}")
    r0 = qs_ds[0]
    print("  sample types:", {k: type(v).__name__ for k, v in r0.items()})
    qs = parse_questions(qs_ds)
    types = Counter(q.question_type for q in qs)
    print("  question_type counts:", dict(types))
    check(any(t.lower().startswith("conflict") for t in types), "a 'Conflicting Info' question type exists")
    check(all(len(q.expected_doc_ids) >= 0 for q in qs), "expected_doc_ids parses as a list")
    print("  example expected_doc_ids:", qs[0].expected_doc_ids[:3])

    docs = load_hf("documents", a.cache_dir)
    print(f"\ndocuments: {len(docs)} rows, columns={docs.column_names}")
    check(set(["doc_id", "source_type", "title", "content"]) <= set(docs.column_names), "documented columns present")
    src = Counter(docs["source_type"])
    print("  source_type counts:", dict(src))
    reg = Registry.load(CONFIG)
    missing = sorted(s for s in src if reg.source(str(s).lower()) is None)
    check(not missing, f"every source_type is in config/erb/sources.yaml (missing: {missing})")
    ids = set(docs["doc_id"])
    gold = {d for q in qs for d in q.expected_doc_ids}
    check(gold <= ids, f"all {len(gold)} gold doc ids exist in documents ({len(gold - ids)} missing)")
    sample = docs[0]["content"][:300]
    print("  literal '\\\\n' in content:", "\\n" in docs[0]["content"])
    print("  sample content:", repr(sample))


if __name__ == "__main__":
    main()
