"""
eval/erb_setup.py — build the EnterpriseRAG-Bench graph, run the audit, run E1 (smoke).

Owner: P3 (integration). Used by scripts/run_erb_audit.py and tests.

Two real-data validity signals are produced here:
  * conflict_question_recall — the corpus has 20 "Conflicting Info" questions whose gold
    documents contradict each other. The share of those questions for which the audit
    finds ≥1 conflict between chunks of two different gold documents is a recall proxy on
    REAL conflicts, independent of the mutation engine.
  * adjudication export — top-exposure conflicts with their sentences, for the fixed
    100-conflict manual labelling task (handoff §12).
"""
from __future__ import annotations

import csv
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from contracts.models import Conflict
from p1_data.graph_store import BiTemporalGraph
from p1_data.loaders.enterprise_rag_bench import ErbDocument, ErbQuestion, IngestStats, ingest
from p1_data.memory import EpisodicLog
from p1_data.mutation_engine import MutationCase, MutationEngine
from p1_data.source_registry import Registry
from p2_estimation.edge_builder import (EdgeStats, build_cite_edges, build_duplicate_edges,
                                        build_semantic_duplicate_edges)
from p2_estimation.erb_lexicon import (CONVERSATIONAL_SOURCES, DomainClassifier, build_codename_whitelist,
                                       erb_extractor, normalise_title, title_similarity)
from p2_estimation.fact_extractor import typed_coverage
from p3_optimization.conflict_graph import RetrievalRecord, split_queries
from p3_optimization.impact import PPREstimator, TraceEstimator, compute_impact_metrics
from p3_optimization.pipeline import AuditReport, MaintenancePipeline
from serving.bm25 import BM25, retrieval_log

CONFIG = Path(__file__).resolve().parent.parent / "config" / "erb"


@dataclass
class ErbSetup:
    graph: BiTemporalGraph
    registry: Registry
    pipeline: MaintenancePipeline
    ingest_stats: IngestStats
    edge_stats: EdgeStats
    titles: Dict[str, str]
    n_facts: int
    typed_share: float
    exposure_log: List[RetrievalRecord]
    eval_question_ids: Set[str]
    bm25: BM25
    whitelist: Set[str] = field(default_factory=set)
    precision_mode: bool = True
    marked: Set[str] = field(default_factory=set)
    dense: Optional[object] = None            # serving.dense.DenseIndex when an embedder was given
    questions: List[ErbQuestion] = field(default_factory=list)
    thresholds: Optional[object] = None       # p1_data.thresholds.Thresholds, None = Phase 1 literals


def build(docs: Sequence[ErbDocument], questions: Sequence[ErbQuestion], *, ingest_time: datetime,
          embed=None, dup_threshold: float = 0.5, k: int = 5, backend: Optional[str] = None,
          precision_mode: bool = True, whitelist: Optional[Set[str]] = None,
          embedder=None, semantic_links: bool = False, semantic_threshold: float = 0.90,
          cache_dir: Optional[Path] = None, thresholds=None) -> ErbSetup:
    """thresholds: p1_data.thresholds.Thresholds — when given, overrides dup_threshold, semantic_threshold, the
    detector's numeric tolerance and the audit's context-blocking threshold (None = Phase 1 behaviour).
    embedder: serving.dense embedder. Builds one DenseIndex over all chunks (cached), reused for
    dense retrieval, the semantic estimator, M4 bucketing and (semantic_links=True) DUPLICATES."""
    if thresholds is not None:
        dup_threshold, semantic_threshold = thresholds.minhash_duplicate, thresholds.semantic_duplicate
    reg = Registry.load(CONFIG)
    g = BiTemporalGraph()
    clf = DomainClassifier.load(CONFIG / "domain_keywords.yaml")
    stats, t_valid, titles = ingest(docs, g, reg, clf, ingest_time=ingest_time, embed=embed)
    es = build_duplicate_edges(g, reg, threshold=dup_threshold, at=ingest_time)
    build_cite_edges(g, titles, at=ingest_time, stats=es)
    dense = None
    if embedder is not None:
        from serving.dense import DenseIndex
        dense = DenseIndex.build({n.artifact_id: n.content for n in g.nodes("CHUNK")}, embedder, cache_dir=cache_dir)
        if semantic_links:
            build_semantic_duplicate_edges(g, reg, dense.ids, dense.M, threshold=semantic_threshold,
                                           at=ingest_time, stats=es)
    if whitelist is not None:
        wl, marked = set(whitelist), set()
    else:
        wl, marked = build_codename_whitelist([d.content for d in docs], return_marked=True)
    hints = {}
    for n in g.nodes("CHUNK"):
        if precision_mode and n.source_id in CONVERSATIONAL_SOURCES:
            continue                       # a Slack channel / email thread title is not an entity
        doc = n.artifact_id.split("#c")[0]
        hints[n.artifact_id] = normalise_title(titles.get(doc, ""))
    detector = None
    if thresholds is not None:
        from p2_estimation.conflict_detector import ConflictDetector
        detector = ConflictDetector(num_tol=thresholds.num_tol)
    pipe = MaintenancePipeline(g, reg, extractor=erb_extractor(wl, precision_mode), log=EpisodicLog(),
                               backend=backend, detector=detector)
    n_facts = pipe.extract_all(t_valid, subject_hints=hints, default_t_valid_to_created=False)
    chunks = {n.artifact_id: n.content for n in g.nodes("CHUNK", retrievable_only=True)}
    bm25 = BM25(chunks)
    exp_ids, eval_ids = split_queries([q.question_id for q in questions])
    log = retrieval_log(bm25, [(q.question_id, q.question) for q in questions if q.question_id in exp_ids], k=k)
    return ErbSetup(g, reg, pipe, stats, es, titles, n_facts, typed_coverage(g.all_facts()), log, eval_ids, bm25,
                    set(wl), precision_mode, set(marked), dense, list(questions), thresholds)


def typed_only_audit(s: ErbSetup, now: datetime, use_context_blocking: bool = True,
                     include_intra_document: bool = False, context_threshold: Optional[float] = None) -> AuditReport:
    """Typed path only: TEXT/NLI stays off until a real MNLI model replaces the lexical stand-in.
    Same-document pairs are excluded by default (rollout ladders, thread timelines, tier tables);
    their count is kept in `s.intra_document_conflicts` for reporting."""
    from p2_estimation.conflict_detector import block, context_blocking
    from p3_optimization.conflict_graph import debt_backlog, exposure, kii
    if context_threshold is None:
        th = getattr(s, "thresholds", None)
        context_threshold = th.context_blocking if th is not None else 0.4
    facts = [f for f in s.graph.all_facts() if f.value_type != "TEXT"]
    pairs = block(facts)
    ctx = (context_blocking(facts, lambda f: s.graph.get_node(f.artifact_id).content, threshold=context_threshold)
           if use_context_blocking else set())
    conflicts, sups = s.pipeline.detector.detect(facts, now, pairs=pairs, context_pairs=ctx)
    intra = [c for c in conflicts if doc_of(c.artifact_a) == doc_of(c.artifact_b)]
    s.intra_document_conflicts = len(intra)
    if not include_intra_document:
        conflicts = [c for c in conflicts if doc_of(c.artifact_a) != doc_of(c.artifact_b)]
    s.dropped_not_same_object = 0
    if s.precision_mode:
        kept = []
        for c in conflicts:
            if doc_of(c.artifact_a) == doc_of(c.artifact_b) or \
                    same_object(s, s.graph.get_fact(c.fact_a), s.graph.get_fact(c.fact_b))[0]:
                kept.append(c)
            else:
                s.dropped_not_same_object += 1
        conflicts = kept
    for sp in sups:
        s.graph.invalidate_fact(sp.older_fact, sp.t_boundary)
    exp = exposure(conflicts, s.exposure_log, retrievable=lambda a: s.graph.get_node(a).retrievable)
    tot = sum(r.weight for r in s.exposure_log)
    crit = lambda c: s.registry.profile_for([c.domain_a, c.domain_b]).criticality  # noqa: E731
    return AuditReport(conflicts, sups, exp, kii(conflicts, exp, crit, tot), debt_backlog(conflicts, exp))


SIBLING_TITLE_SIM = 0.5


def same_object(s: ErbSetup, fact_a, fact_b) -> Tuple[bool, str]:
    """Cross-document facts are only comparable with evidence that they describe the same
    thing: sibling documents (near-identical titles — the corpus's injected near-duplicates)
    or a shared entity the corpus explicitly marks (**bold** / `code`). Increment-3 sheet:
    all 5 true/likely-true pairs were siblings; all 12 false pairs were neither."""
    da, db = doc_of(fact_a.artifact_id), doc_of(fact_b.artifact_id)
    sim = title_similarity(s.titles.get(da, da), s.titles.get(db, db))
    if sim >= SIBLING_TITLE_SIM:
        return True, f"sibling:{sim:.2f}"
    if fact_a.subject == fact_b.subject and fact_a.subject in s.marked:
        return True, "marked_entity"
    return False, f"unrelated:{sim:.2f}"


def stale_copies_from_updates(s: ErbSetup) -> List[Dict[str, str]]:
    """Facts elsewhere that still state a value another document explicitly marks as OLD
    ('450ms (was 500ms)'). Strongest staleness evidence available on an undated corpus:
    the winner is given by the text, not inferred."""
    pol = s.pipeline.extractor.policy
    if pol is None:
        return []
    by_val: Dict[Tuple[str, str], List] = defaultdict(list)
    for f in s.graph.all_facts():
        if f.value_type != "TEXT":
            by_val[(f.attribute, f.value.strip().lower())].append(f)
    from types import SimpleNamespace
    rows, seen = [], set()
    for u in pol.updates:
        probe = SimpleNamespace(artifact_id=u.artifact_id, subject=u.subject)
        for f in by_val.get((u.attribute, u.old_value.strip().lower()), []):
            if doc_of(f.artifact_id) == doc_of(u.artifact_id):
                continue
            ok, why = same_object(s, probe, f)
            if not ok:
                continue
            key = (doc_of(u.artifact_id), doc_of(f.artifact_id), u.attribute, u.old_value)
            if key in seen:
                continue                                  # one row per (updater, stale doc, fact)
            seen.add(key)
            rows.append({"updating_doc": key[0], "stale_doc": key[1], "attribute": u.attribute,
                         "old_value": u.old_value, "new_value": u.new_value or "", "evidence": why,
                         "updating_title": s.titles.get(key[0], ""), "stale_title": s.titles.get(key[1], ""),
                         "update_sentence": u.sentence[:300],
                         "stale_sentence": clause_around(s.graph.get_node(f.artifact_id).content, f.span)})
    return rows


def clause_around(text: str, span: Tuple[int, int], limit: int = 400) -> str:
    """The clause containing a fact. Clause ends are '. ' or a newline — chunks keep line
    breaks since increment 3, so cutting only at '. ' returned the chunk start (bug)."""
    import re
    lo, hi = span
    starts = [m.end() for m in re.finditer(r"\.\s|\n", text[:lo])]
    a = starts[-1] if starts else 0
    m = re.search(r"\.\s|\n", text[hi:])
    b = hi + m.start() + 1 if m else len(text)
    return text[a:b].strip()[:limit]


def doc_of(chunk_id: str) -> str:
    return chunk_id.split("#c")[0]


def conflict_question_recall(conflicts: Sequence[Conflict], questions: Sequence[ErbQuestion]) -> Dict[str, object]:
    cq = [q for q in questions if q.question_type.lower().startswith("conflict")]
    pairs = {frozenset((doc_of(c.artifact_a), doc_of(c.artifact_b))) for c in conflicts}
    hit = [q.question_id for q in cq
           if any(frozenset((a, b)) in pairs for i, a in enumerate(q.expected_doc_ids)
                  for b in q.expected_doc_ids[i + 1:] if a != b)]
    return {"n_conflicting_questions": len(cq), "hit": len(hit),
            "recall": (len(hit) / len(cq)) if cq else float("nan"), "hit_ids": hit}


def conflict_clusters(conflicts: Sequence[Conflict]) -> List[List[Conflict]]:
    """Connected components over facts linked by conflicts. Pairwise conflicts grow
    quadratically with the number of restatements of one fact; a cluster is one
    real-world disagreement. Report clusters, adjudicate clusters, not pairs."""
    parent: Dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for c in conflicts:
        ra, rb = find(c.fact_a), find(c.fact_b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    groups: Dict[str, List[Conflict]] = defaultdict(list)
    for c in conflicts:
        groups[find(c.fact_a)].append(c)
    return sorted(groups.values(), key=lambda g: (-len(g), g[0].conflict_id))


def summarise(s: ErbSetup, audit: AuditReport) -> Dict[str, object]:
    by_kind = Counter(c.kind for c in audit.conflicts)
    by_pair = Counter(tuple(sorted((s.graph.get_node(c.artifact_a).source_id,
                                    s.graph.get_node(c.artifact_b).source_id))) for c in audit.conflicts)
    by_attr = Counter(c.fact_a.split(":")[-1] for c in audit.conflicts)
    st = s.ingest_stats
    return {
        "documents": st.documents, "chunks": st.chunks,
        "dated_document_share": round(st.dated_documents / max(1, st.documents), 4),
        "by_source": st.by_source, "by_domain": st.by_domain,
        "facts": s.n_facts, "typed_fact_share": round(s.typed_share, 4),
        "duplicate_candidates": s.edge_stats.duplicate_candidates, "duplicate_edges": s.edge_stats.duplicates,
        "semantic_duplicate_edges": s.edge_stats.semantic_duplicates,
        "cite_edges": s.edge_stats.cites,
        "conflicts": len(audit.conflicts), "supersessions": len(audit.supersessions),
        "conflict_clusters": len(conflict_clusters(audit.conflicts)),
        "largest_cluster_pairs": max((len(g) for g in conflict_clusters(audit.conflicts)), default=0),
        "conflicts_by_kind": dict(by_kind), "conflicts_by_attribute": dict(by_attr.most_common(15)),
        "conflicts_by_source_pair": {f"{a}|{b}": n for (a, b), n in by_pair.most_common(15)},
        "conflicts_with_exposure": sum(1 for v in audit.exposure.values() if v > 0),
        "kii": round(audit.kii, 5),
        "intra_document_conflicts_excluded": getattr(s, "intra_document_conflicts", 0),
        "cross_doc_dropped_not_same_object": getattr(s, "dropped_not_same_object", 0),
        "marked_entities": len(s.marked),
        "precision_mode": s.precision_mode,
        "whitelist_size": len(s.whitelist),
        "extraction_funnel": dict(s.pipeline.extractor.policy.stats) if s.pipeline.extractor.policy else {},
        "in_text_updates": len(s.pipeline.extractor.policy.updates) if s.pipeline.extractor.policy else 0,
    }


def export_adjudication(s: ErbSetup, audit: AuditReport, path: Path, n: int = 100) -> int:
    """CSV for manual labelling: ONE representative pair per conflict cluster (highest
    exposure, then score), clusters ordered by total exposure. Empty label columns are
    filled by the team; `cluster_pairs` shows how many pairs the label stands for."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["conflict_id", "kind", "score", "exposure", "attribute", "subject",
                    "doc_a", "source_a", "title_a", "value_a", "sentence_a",
                    "doc_b", "source_b", "title_b", "value_b", "sentence_b",
                    "cluster_pairs", "LABEL_is_conflict(y/n/unsure)", "LABEL_winner(a/b/neither)", "LABEL_notes"])
        ex = audit.exposure
        clusters = sorted(conflict_clusters(audit.conflicts),
                          key=lambda g: (-sum(ex.get(c.conflict_id, 0.0) for c in g), -len(g), g[0].conflict_id))
        reps = [(max(g, key=lambda c: (ex.get(c.conflict_id, 0.0), c.score, c.conflict_id)), len(g)) for g in clusters]
        for c, size in reps[:n]:
            fa, fb = s.graph.get_fact(c.fact_a), s.graph.get_fact(c.fact_b)
            na, nb = s.graph.get_node(c.artifact_a), s.graph.get_node(c.artifact_b)

            def sent(node, f):
                return clause_around(node.content, f.span)
            w.writerow([c.conflict_id, c.kind, c.score, round(audit.exposure.get(c.conflict_id, 0.0), 3),
                        fa.attribute, fa.subject,
                        doc_of(c.artifact_a), na.source_id, s.titles.get(doc_of(c.artifact_a), ""), fa.value, sent(na, fa),
                        doc_of(c.artifact_b), nb.source_id, s.titles.get(doc_of(c.artifact_b), ""), fb.value, sent(nb, fb),
                        size, "", "", ""])
            rows += 1
    return rows


# ─────────────────────────────── E1 smoke ───────────────────────────────
def _chunks_only(g: BiTemporalGraph, ids: Iterable[str]) -> Set[str]:
    return {a for a in ids if g.has_node(a) and g.get_node(a).artifact_type == "CHUNK"}


def run_e1(s: ErbSetup, n_cases: int, *, mode: str, at: datetime, effective: datetime, seed: int = 7,
           rebuild_edges_after_injection: bool = True) -> Dict[str, Dict[str, float]]:
    """Estimator comparison on mutation-engine gold (chunk level), handoff §10.1:
    B0 NONE, B1 ALL (every chunk impacted: recall ceiling, precision floor), B2 RANDOM@|gold|,
    B3 DUPLICATES-edge neighbours (MinHash), B4 BM25, B5 co-retrieval (query log), B6 semantic
    (embeddings; only when an embedder was given), B7 TRACE, B8 PPR.
    Metrics averaged over cases with non-empty gold."""
    eng = MutationEngine(s.graph, seed=seed, extractor=s.pipeline.extractor)
    cases: List[MutationCase] = eng.generate(n_cases, mode=mode, at=at, effective=effective)
    if mode == "INJECTED" and rebuild_edges_after_injection:
        build_duplicate_edges(s.graph, s.registry, at=at)     # deployment would edge-link new content too
        s.bm25 = BM25({n.artifact_id: n.content for n in s.graph.nodes("CHUNK", retrievable_only=True)})
    rng = random.Random(seed)
    all_chunks = sorted(n.artifact_id for n in s.graph.nodes("CHUNK"))
    agg: Dict[str, List[Dict[str, float]]] = defaultdict(list)
    trace, ppr = TraceEstimator(s.graph), PPREstimator(s.graph)
    from p3_optimization.impact import CoRetrievalEstimator
    coret = CoRetrievalEstimator(s.exposure_log, s.graph)
    semantic = None
    if s.dense is not None:
        from serving.dense import SemanticEstimator
        semantic = SemanticEstimator(s.dense, s.graph)
    for c in cases:
        gold = _chunks_only(s.graph, c.gold_impacted)
        if not gold:
            continue
        preds: Dict[str, Dict[str, float]] = {
            "B0_NONE": {},
            "B2_RANDOM": {a: 1.0 for a in rng.sample([x for x in all_chunks if x != c.artifact_id],
                                                     min(len(gold), len(all_chunks) - 1))},
            "B3_MINHASH_DUP": {(e.src if e.dst == c.artifact_id else e.dst): e.weight
                               for e in s.graph.neighbors(c.artifact_id, edge_types=["DUPLICATES"])},
            "B4_BM25": {d: sc for d, sc in s.bm25.search(s.graph.get_node(c.artifact_id).content, k=20)
                        if d != c.artifact_id},
            "B7_TRACE": {e.artifact_id: e.impact_score for e in trace.estimate(c.case_id, c.artifact_id)},
            "B8_PPR": {e.artifact_id: e.impact_score for e in ppr.estimate(c.case_id, c.artifact_id)},
            "B1_ALL": {a: 1.0 for a in all_chunks if a != c.artifact_id},
            "B5_CORET": {e.artifact_id: e.impact_score for e in coret.estimate(c.case_id, c.artifact_id)},
        }
        if semantic is not None:
            preds["B6_SEMANTIC"] = {e.artifact_id: e.impact_score for e in semantic.estimate(c.case_id, c.artifact_id)}
        for name, p in preds.items():
            keep = _chunks_only(s.graph, p)
            p = {a: v for a, v in p.items() if a in keep}
            top = max(p.values(), default=1.0) or 1.0
            p = {a: v / top for a, v in p.items()}           # normalise so one threshold fits all
            agg[name].append(compute_impact_metrics(p, gold, threshold=0.5, budget=len(gold)))
    return {name: {k: round(sum(m[k] for m in ms) / len(ms), 4) for k in ms[0]} | {"n_cases": len(ms)}
            for name, ms in agg.items() if ms}
