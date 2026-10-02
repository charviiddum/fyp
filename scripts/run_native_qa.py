"""
Score EnterpriseRAG-Bench's own questions and run the collateral-damage experiment (roadmap step 4).

    python -m scripts.run_native_qa --cache-from data/erb                        # retrieval + context metrics
    python -m scripts.run_native_qa --cache-from data/erb --collateral 60        # + cumulative M0 vs M6
    python -m scripts.run_native_qa --cache-from data/erb --reader ollama        # + EM/F1 (ollama serve)

Writes native_qa.json to --out.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from p1_data.loaders.enterprise_rag_bench import load_documents_jsonl, load_questions_jsonl
from eval.erb_setup import build
from eval.native_qa import collateral, expects_refusal, score_questions, summarise_qa
from serving.view import EvalView

INGEST_TIME, CHANGE_TIME = datetime(2026, 1, 1), datetime(2026, 3, 1)
KEYS = ("n", "doc_hit", "doc_recall", "ctx_fact_recall", "em", "f1", "ans_fact_recall", "refusal_rate")


W = {k: max(7, len(k)) for k in KEYS}


def _header():
    print(f"  {'':26s} " + "  ".join(f"{k:>{W[k]}s}" for k in KEYS))


def _row(label, m):
    cells = "  ".join(f"{m[k]:{W[k]}.3f}" if isinstance(m.get(k), float) else f"{str(m.get(k, '-')):>{W[k]}s}"
                      for k in KEYS)
    print(f"  {label:26s} {cells}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-from", default="data/erb")
    ap.add_argument("--out", default="data/erb_qa")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--reader", choices=("none", "ollama"), default="none")
    ap.add_argument("--ollama-model", default="qwen2.5:3b-instruct")
    ap.add_argument("--collateral", type=int, default=0, help="number of cumulative changes (0 = skip)")
    ap.add_argument("--mode", default="FACT_LEVEL")
    ap.add_argument("--access", action="store_true", help="access control: pre- vs post-filter per role (step 6)")
    ap.add_argument("--router", action="store_true", help="soft domain routing on vs off (step 6)")
    ap.add_argument("--roles", default="engineering,sales,support")
    a = ap.parse_args()
    src, out = Path(a.cache_from), Path(a.out)
    if not (src / "subset_docs.jsonl").exists():
        raise SystemExit(f"No cached subset in {src}/ — run `python -m scripts.run_erb_audit --n-docs 5000` first.")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    s = build(load_documents_jsonl(src / "subset_docs.jsonl"), load_questions_jsonl(src / "questions.jsonl"),
              ingest_time=INGEST_TIME)
    reader = None
    if a.reader == "ollama":
        from serving.readers import OllamaReader
        reader = OllamaReader(a.ollama_model)
    qs = [q for q in s.questions if q.question_id in s.eval_question_ids]
    types = Counter(q.question_type for q in qs)
    print(f"[{time.time() - t0:5.1f}s] {len(qs)} evaluation-split questions; types {dict(types)}")
    print(f"          types scored as 'refusal is correct': {sorted(t for t in types if expects_refusal(t)) or 'none'}")
    base = s.graph
    view = EvalView(base, s.bm25, base_text=lambda c: base.get_node(c).content if base.has_node(c) else None)
    res = {"baseline": summarise_qa(score_questions(qs, view.search, k=a.k, reader=reader))}
    print(f"\nbaseline RAG (BM25 top-{a.k}, reader={a.reader})")
    _header()
    for t, m in res["baseline"].items():
        _row(t, m)
    if a.collateral:
        print(f"\n[{time.time() - t0:5.1f}s] collateral damage: {a.collateral} cumulative {a.mode} changes …")
        res["collateral"] = c = collateral(s, s.bm25, n_changes=a.collateral, mode=a.mode, at=CHANGE_TIME,
                                           k=a.k, reader=reader)
        _header()
        for st in ("M0", "M6"):
            tot = c["totals"][st]
            print(f"  {st}: {tot['changes']} changes, actions {tot['actions']}, "
                  f"{tot['questions_touched']} questions touched")
            _row(f"{st} untouched: before", c[st]["untouched_before"]["all"])
            _row(f"{st} untouched: after", c[st]["untouched_after"]["all"])
            if c[st]["touched_after"]["all"]["n"]:
                _row(f"{st} touched: before", c[st]["touched_before"]["all"])
                _row(f"{st} touched: after", c[st]["touched_after"]["all"])
    if a.access:
        from serving.router import AccessPolicy
        from eval.native_qa import access_eval
        policy = AccessPolicy.load(Path(__file__).resolve().parent.parent / "config" / "erb" / "acl.yaml")
        res["access"] = acc = access_eval(s, policy, [r.strip() for r in a.roles.split(",")], k=a.k)
        print(f"\naccess control (roles from config/erb/acl.yaml — a declared assumption)")
        print(f"  {'role':12s} {'filter':6s} {'answerable':>10s} {'returned':>8s} {'leak':>6s} {'doc_hit':>8s} {'ctx_facts':>9s}")
        for role, by in acc.items():
            for mode, m in by.items():
                na = lambda v, w: f"{v:{w}.3f}" if v is not None else f"{'-':>{w}s}"  # noqa: E731
                print(f"  {role:12s} {mode:6s} {m['answerable']:10d} {m['returned']:8.2f} {m['leak_rate']:6.1%} "
                      f"{na(m['doc_hit'], 8)} {na(m['ctx_fact_recall'], 9)}")
    if a.router:
        from p2_estimation.erb_lexicon import DomainClassifier
        from serving.router import QueryRouter
        from eval.native_qa import router_eval
        clf = DomainClassifier.load(Path(__file__).resolve().parent.parent / "config" / "erb" / "domain_keywords.yaml")
        res["router"] = ro = router_eval(s, QueryRouter(clf), k=a.k)
        print("\nsoft domain routing (in-domain boost when the query has a confident domain)")
        _header()
        for name in ("off", "on"):
            for t_, m in ro[name].items():
                if t_ in ("all", "semantic", "basic", "constrained"):
                    _row(f"router {name}: {t_}", m)
    (out / "native_qa.json").write_text(json.dumps(res, indent=2, default=str))
    print(f"\nwrote {out / 'native_qa.json'}  ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
