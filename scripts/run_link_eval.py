"""
Phase 2 Review 1 — cross-source linking (M3) and entity resolution (M4) evidence.

Run from the repo root:
    python -m scripts.run_link_eval --cache-from data/erb --cases 150            # real corpus (cached subset)
    python -m scripts.run_link_eval --cache-from data/erb --cases 150 --embed bge  # + SIMILAR_TO (needs sentence-transformers)
    python -m scripts.run_link_eval --synthetic --cases 60                       # offline smoke run, NOT reportable

Writes to --out (default data/erb_links/):
    link_eval_verbatim.json      candidate-pool recall before/after on the Phase 1 E1 INJECTED test cases
    link_eval_paraphrased.json   same cases, reworded copies (the number to defend)
    link_report.json             edges by type, cross-document edges, edges per chunk, build seconds
    entity_resolution.json       alias benchmark (dev/test split) + resolution of the corpus's own subjects
    conflict_audit.json          typed audit before/after adding linked + resolved candidate pairs,
                                 with conflict-question recall (independent ERB gold)
    er_adjudication.csv          ~100 scored pairs, stratified by score band, to label by hand (precision vs threshold)

Freeze thresholds on DEV seeds (default --seed 7) before running held-out seeds (e.g. --seed 41).
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

INGEST_TIME = datetime(2026, 1, 1)
AUDIT_TIME = datetime(2026, 1, 2)


def _load(a):
    from p1_data.loaders.enterprise_rag_bench import load_documents_jsonl, load_questions_jsonl
    if a.synthetic:
        from eval.synthetic_corpus import make_corpus
        return make_corpus(n_docs_per_service=3, n_filler_docs=60), []
    src = Path(a.cache_from)
    if not (src / "subset_docs.jsonl").exists():
        raise SystemExit(f"No cached subset in {src}/ — run `python -m scripts.run_erb_audit --n-docs 5000` first.")
    return load_documents_jsonl(src / "subset_docs.jsonl"), load_questions_jsonl(src / "questions.jsonl")


def linked_audit(s, now, extra_pairs, link_ok, context_threshold: float = 0.4):
    """typed_only_audit with extra context pairs; the precision filter also accepts link evidence."""
    from eval.erb_setup import doc_of, same_object
    from p2_estimation.conflict_detector import block, context_blocking
    facts = [f for f in s.graph.all_facts() if f.value_type != "TEXT"]
    pairs = block(facts)
    ctx = context_blocking(facts, lambda f: s.graph.get_node(f.artifact_id).content, threshold=context_threshold) | set(extra_pairs)
    conflicts, _ = s.pipeline.detector.detect(facts, now, pairs=pairs, context_pairs=ctx)
    kept = []
    for c in conflicts:
        if doc_of(c.artifact_a) == doc_of(c.artifact_b):
            continue
        fa, fb = s.graph.get_fact(c.fact_a), s.graph.get_fact(c.fact_b)
        if same_object(s, fa, fb)[0] or link_ok(fa, fb):
            kept.append(c)
    return kept


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-from", default="data/erb")
    ap.add_argument("--synthetic", action="store_true", help="offline smoke corpus (numbers NOT reportable)")
    ap.add_argument("--out", default="data/erb_links")
    ap.add_argument("--cases", type=int, default=150)
    ap.add_argument("--seed", type=int, default=7, help="7 = the Phase 1 E1 seed (same test cases)")
    ap.add_argument("--thresholds", default=None, help="threshold file (default config/thresholds.yaml)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override one threshold")
    ap.add_argument("--containment-threshold", type=float, default=None, help="default: thresholds file")
    ap.add_argument("--anchor-threshold", type=float, default=None, help="default: thresholds file")
    ap.add_argument("--embed", choices=["none", "hash", "bge"], default="none")
    ap.add_argument("--sim-threshold", type=float, default=None, help="default: thresholds file")
    ap.add_argument("--er-threshold", type=float, default=None, help="default: thresholds file")
    a = ap.parse_args()
    from p1_data.thresholds import from_args
    th = from_args(a.thresholds, a.set)
    a.containment_threshold = th.containment_estimator if a.containment_threshold is None else a.containment_threshold
    a.anchor_threshold = th.anchor if a.anchor_threshold is None else a.anchor_threshold
    a.sim_threshold = th.similarity_link if a.sim_threshold is None else a.sim_threshold
    a.er_threshold = th.entity_resolution if a.er_threshold is None else a.er_threshold
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    from eval.erb_setup import build, conflict_question_recall, typed_only_audit
    from eval.entity_resolution_eval import export_adjudication_sample, run_entity_resolution_eval
    from eval.link_eval import run_link_eval
    from p2_estimation.conflict_detector import linked_fact_pairs
    from p2_estimation.edge_builder import build_link_edges
    from p2_estimation.entity_resolver import EntityResolver, mentions_from_facts, resolved_fact_pairs

    docs, questions = _load(a)
    print(f"[{time.time() - t0:6.1f}s] {len(docs)} docs; building graph (Phase 1 pipeline) …")
    s = build(docs, questions, ingest_time=INGEST_TIME, thresholds=th if (a.thresholds or a.set) else None)
    dense = None
    if a.embed != "none":
        from serving.dense import DenseIndex, HashEmbedder, STEmbedder
        emb = HashEmbedder() if a.embed == "hash" else STEmbedder()
        dense = DenseIndex.build({n.artifact_id: n.content for n in s.graph.nodes("CHUNK")}, emb,
                                 cache_dir=out / "dense_cache")

    # 1. candidate-pool recall on the Phase 1 E1 INJECTED test cases (linking runs on the fly per case)
    for style in ("verbatim", "paraphrased"):
        print(f"[{time.time() - t0:6.1f}s] link eval ({style}, {a.cases} cases) …")
        r = run_link_eval(s, a.cases, at=INGEST_TIME, seed=a.seed, copy_style=style, dense=dense,
                          containment_threshold=a.containment_threshold, anchor_threshold=a.anchor_threshold,
                          sim_threshold=a.sim_threshold)
        (out / f"link_eval_{style}.json").write_text(json.dumps(r, indent=2))
        m = r["metrics"]
        print(f"    recall {m.get('recall_before')} -> {m.get('recall_after')}  (gain CI95 {r['recall_gain_ci95']}), "
              f"planted {m.get('planted_recall_before')} -> {m.get('planted_recall_after')}, "
              f"pool {m.get('pool_before')} -> {m.get('pool_after')}")

    # 2. baseline audit BEFORE any Phase 2 edge is added
    base = typed_only_audit(s, AUDIT_TIME)
    base_cqr = conflict_question_recall(base.conflicts, questions) if questions else None

    # 3. entity resolution on the corpus's own subjects + alias benchmark built from them
    facts = [f for f in s.graph.all_facts() if f.value_type != "TEXT"]
    ments = mentions_from_facts(facts)
    res = EntityResolver(a.er_threshold).resolve(ments)
    bases = sorted({m.text for m in ments if not m.text.startswith("_")})[:400]
    er = run_entity_resolution_eval(bases or ["orion-gateway", "vega-router"], seed=a.seed, threshold=a.er_threshold)
    er["corpus"] = {"mentions": len(ments), "entities": len(res.members),
                    "multi_mention_entities": len(res.multi_mention_entities()),
                    "examples": dict(list(res.multi_mention_entities().items())[:20]),
                    "blocking": asdict(res.blocking)}
    (out / "entity_resolution.json").write_text(json.dumps(er, indent=2))
    n_adj = export_adjudication_sample(res, out / "er_adjudication.csv", threshold=a.er_threshold)
    print(f"[{time.time() - t0:6.1f}s] entity resolution: {len(ments)} mentions -> {len(res.members)} entities "
          f"({len(res.multi_mention_entities())} merged); alias-benchmark F1 "
          f"{ {k: v['f1'] for k, v in er['systems'].items()} }; {n_adj} pairs exported for adjudication")

    # 4. link edges on the corpus + report
    rep = build_link_edges(s.graph, s.registry, containment=True, containment_threshold=th.containment_edge,
                           dense_index=dense, similarity_threshold=a.sim_threshold, resolution=res, at=INGEST_TIME)
    (out / "link_report.json").write_text(json.dumps(asdict(rep), indent=2))
    print(f"[{time.time() - t0:6.1f}s] edges: {rep.cross_document}  per chunk: {rep.edges_per_chunk}")

    # 5. conflict candidates from links + resolution, audited with the same precision filter
    contained = {tuple(sorted((e.src, e.dst))) for e in s.graph.edges("CONTAINS")}
    lp = linked_fact_pairs(facts, s.graph, edge_types=("CONTAINS",))
    rp = resolved_fact_pairs(facts, res)

    def link_ok(fa, fb):
        return tuple(sorted((fa.artifact_id, fb.artifact_id))) in contained
    ext = linked_audit(s, AUDIT_TIME, lp | rp, link_ok, th.context_blocking)
    audit = {"baseline_conflicts": len(base.conflicts), "with_links_conflicts": len(ext),
             "linked_pairs": len(lp), "resolved_pairs": len(rp),
             "conflict_question_recall_baseline": base_cqr,
             "conflict_question_recall_with_links": conflict_question_recall(ext, questions) if questions else None,
             "note": "new conflicts are candidates for adjudication, not confirmed errors"}
    (out / "conflict_audit.json").write_text(json.dumps(audit, indent=2, default=str))
    print(f"[{time.time() - t0:6.1f}s] audit conflicts {audit['baseline_conflicts']} -> {audit['with_links_conflicts']}"
          f" (linked pairs {len(lp)}, resolved pairs {len(rp)})")
    if a.synthetic:
        print("NOTE: synthetic corpus — smoke run only, do not report these numbers.")
    print(f"done in {time.time() - t0:.1f}s -> {out}/")


if __name__ == "__main__":
    main()
