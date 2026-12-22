"""
eval/cross_source_eval.py — generate the cross-source benchmark (P2-2) and measure linking on it.

For each case the graph is forked, copies are planted with p1_data.cross_source, the planted chunks are indexed
the way deployment would on arrival (BM25, containment, anchor), and then:

  pool_before = Phase 1 candidate pool (TRACE ∪ PPR ∪ BM25 top-50 ∪ co-retrieval)      eval.e1_supervised protocol
  pool_after  = pool_before ∪ containment ∪ edit-focused BM25          (recommended after the ERB Review 1 run)
  anchor      = sentence-anchor index, reported per style as an ablation only

Reported per SPLIT (dev / heldout), per ATTACK (UPDATE / CONTRADICT / ADVERSARIAL) and per COPY STYLE (recall of
the planted copies of that style). HELDOUT contains styles never used while tuning (REFORMATTED, EMBEDDED); a
drop there is the honest generalisation number.

Benchmark validity statistics (do not need any estimator):
  naive_majority_wrong   share of CONTRADICT/ADVERSARIAL cases where counting ARTIFACTS that state each value
                         favours the wrong value
  lineage_majority_wrong same, counting independent ORIGINS (provenance lineage) instead — the claim-ledger premise
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from eval.e1_supervised import split_documents
from eval.maintenance_eval import authoritative_candidates
from p1_data.cross_source import MODES, CrossSourceGenerator
from p1_data.mutation_engine import MutationEngine
from p1_data.provenance import EditGenerator, ProvenanceLog
from p2_estimation.containment import (ContainmentEstimator, ContainmentIndex, SentenceAnchorEstimator,
                                       changed_sentence, EditFocusEstimator, link_new_chunk)
from p2_estimation.graph_dataset import ImpactExample, case_extension
from p2_estimation.erb_lexicon import erb_extractor
from p2_estimation.lgbm_estimator import CONTENT_FEATURES, FeatureBuilder, _doc


def generate_cases(s, n_per_attack: int, *, split: str, at: datetime, seed: int = 11, k_copies: int = 3,
                   k_repeat: int = 3, train_share: float = 0.7, attacks: Sequence[str] = MODES,
                   n_independent: int = 0):
    """Yields (forked_graph, CrossSourceCase, provenance_log). dev -> TRAIN documents, heldout -> TEST documents."""
    train_docs, test_docs = split_documents(s.titles, train_share)
    keep = train_docs if split == "dev" else test_docs
    pool = [f for f in authoritative_candidates(s, MutationEngine(s.graph, seed=seed), "INJECTED", 2)
            if _doc(f.artifact_id) in keep]
    rng = random.Random(f"{seed}:{split}")
    for ai, attack in enumerate(attacks):
        for i, f0 in enumerate(rng.sample(pool, min(n_per_attack, len(pool)))):
            g = s.graph.fork()
            log = ProvenanceLog()
            gen = CrossSourceGenerator(g, s.registry, seed=seed * 100_000 + ai * 1000 + i,
                                       extractor=erb_extractor(s.whitelist),
                                       provenance=EditGenerator(seed=seed + i), log=log)
            try:
                case = gen.make_case(g.get_fact(f0.fact_id), attack=attack, split=split, at=at, effective=at,
                                     k_copies=k_copies, k_repeat=k_repeat, case_tag=f"{split}_{attack}_{i:04d}",
                                     n_independent=n_independent)
            except ValueError:                        # fact span holds no mutable number (rare); skip, count it
                continue
            yield g, case, log, keep


def _majority_wrong(case, g, *, lineage_aware: bool, log: ProvenanceLog) -> Optional[bool]:
    if case.attack == "UPDATE":
        return None
    truth = [a for a in case.case.gold_impacted if g.has_node(a) and g.get_node(a).artifact_type == "CHUNK"]
    truth = sorted(set(truth) | {case.origin})
    wrong = list(case.wrong)
    if lineage_aware:
        return len(log.independent_groups(wrong)) > len(log.independent_groups(truth))
    return len(wrong) > len(truth)


def run_cross_source_eval(s, n_per_attack: int, *, at: datetime, seed: int = 11, containment_threshold: float = 0.5,
                          anchor_threshold: float = 0.6, anchor_max_df: int = 500, focus_k: int = 10,
                          containment_edge: float = 0.6, scores: Optional[list] = None,
                          attacks: Sequence[str] = MODES,
                          out: Optional[Path] = None,
                          splits: Sequence[str] = ("dev", "heldout"),
                          collect: Optional[List[ImpactExample]] = None) -> Dict[str, object]:
    """scores: if a list is given, raw generator scores of UPDATE cases are appended (scripts.calibrate_thresholds).
    collect: if a list is given, one ImpactExample per case is appended (GNN / LightGBM training data, with
    candidates = the linked pool and labels = construction gold)."""
    fb = FeatureBuilder(s.registry, s.titles)
    cidx = ContainmentIndex.from_graph(s.graph)
    aidx = ContainmentIndex.from_graph(s.graph, k=1, weighting="idf", max_df=anchor_max_df, min_shingles=3)
    results: Dict[str, object] = {}
    base_ids = sorted(n.artifact_id for n in s.graph.nodes("CHUNK", retrievable_only=True))
    bench_fh = open(out / "cross_source_cases.jsonl", "w") if out else None
    prov_all = ProvenanceLog()
    try:
        for split in splits:
            rows: List[Dict[str, object]] = []
            style_hits: Dict[str, List[float]] = defaultdict(list)
            style_hits_before: Dict[str, List[float]] = defaultdict(list)
            gen_hits: Dict[tuple, List[float]] = defaultdict(list)
            for g, cs, log, keep in generate_cases(s, n_per_attack, split=split, at=at, seed=seed,
                                                    attacks=attacks):
                for r in log.records():
                    prov_all.append(r)
                if bench_fh:
                    bench_fh.write(json.dumps(cs.to_json()) + "\n")
                planted = list(cs.styles)
                for c in planted:
                    t = g.get_node(c).content
                    s.bm25.update(c, t)
                    aidx.add(c, t)
                try:
                    cc = case_candidates(s, g, cs, keep, fb=fb, cidx=cidx, aidx=aidx, at=at, base_ids=base_ids,
                                        containment_threshold=containment_threshold,
                                        anchor_threshold=anchor_threshold, focus_k=focus_k,
                                        containment_edge=containment_edge, collect=collect is not None)
                    if cc is None:
                        continue
                    gold, before, after = cc["gold"], cc["before"], cc["after"]
                    cont_s, anc_s, foc_s = cc["containment"], cc["anchor"], cc["edit_focus"]
                    cont, anc, foc = set(cont_s), set(anc_s), set(foc_s)
                    if scores is not None and cs.attack == "UPDATE":   # raw scores for threshold calibration
                        scores.append({"gold": set(gold), "before": set(before), "containment": dict(cont_s),
                                       "anchor": dict(anc_s),
                                       "focus": [c for c, _ in sorted(foc_s.items(), key=lambda t: (-t[1], t[0]))]})
                    for name, pool in (("containment", cont), ("anchor", anc), ("edit_focus", foc)):
                        for c, st in cs.styles.items():
                            if c in gold and cs.attack == "UPDATE":   # copies of the CHANGED fact only
                                gen_hits[(name, st)].append(float(c in pool))
                    if collect is not None:
                        collect.append(cc["example"])
                    for c, st in cs.styles.items():
                        if c in gold:
                            style_hits[st].append(float(c in after))
                            style_hits_before[st].append(float(c in before))
                    rows.append({"attack": cs.attack,
                                 "recall_before": len(before & gold) / len(gold),
                                 "recall_after": len(after & gold) / len(gold),
                                 "pool_before": len(before), "pool_after": len(after),
                                 "naive_majority_wrong": _majority_wrong(cs, g, lineage_aware=False, log=log),
                                 "lineage_majority_wrong": _majority_wrong(cs, g, lineage_aware=True, log=log)})
                finally:
                    for c in planted:
                        s.bm25.remove(c)
                        cidx.remove(c)
                        aidx.remove(c)
            results[split] = _summarise(rows, style_hits, style_hits_before, seed)
            results[split]["planted_recall_by_generator_and_style"] = {
                f"{gen}/{st}": round(float(np.mean(v)), 4) for (gen, st), v in sorted(gen_hits.items())}
    finally:
        if bench_fh:
            bench_fh.close()
    if out:
        prov_all.save(out / "cross_source_provenance.jsonl")
    return results


def case_candidates(s, g, cs, keep, *, fb, cidx, aidx, at: datetime, base_ids: Sequence[str],
                    containment_threshold: float = 0.5, anchor_threshold: float = 0.6, focus_k: int = 10,
                    containment_edge: float = 0.6, collect: bool = True) -> Optional[Dict[str, object]]:
    """One case's candidate pools and (optionally) its ImpactExample. The planted chunks must already be in
    s.bm25 and `aidx`; this adds their online CONTAINS links to `g` and to `cidx`. None if the case has no gold."""
    case = cs.case
    planted = list(cs.styles)
    gold = {a for a in case.gold_impacted if g.has_node(a) and g.get_node(a).artifact_type == "CHUNK"
            and _doc(a) in keep}
    if not gold:
        return None
    # Phase 1 pool FIRST, on the graph without Phase 2 edges (TRACE/PPR would follow new CONTAINS edges)
    cf = fb.build(g, case, bm25=s.bm25, retrieval_log=s.exposure_log, gold=gold, keep_docs=keep)
    before = set(cf.candidates)
    for c in planted:
        link_new_chunk(g, cidx, c, threshold=containment_edge, at=at)   # online CONTAINS + index
    cont_s = {e.artifact_id: e.impact_score for e in
              ContainmentEstimator(cidx, g, threshold=containment_threshold)
              .estimate(case.case_id, case.artifact_id) if _doc(e.artifact_id) in keep}
    if cs.attack == "UPDATE":
        focus = changed_sentence(g.get_node(case.artifact_id).content, case.new_content)
    else:
        focus = case.new_content
    anc_s = {e.artifact_id: e.impact_score for e in
             SentenceAnchorEstimator(aidx, g, threshold=anchor_threshold)
             .estimate(case.case_id, case.artifact_id, focus=focus) if _doc(e.artifact_id) in keep}
    foc_s = {e.artifact_id: e.impact_score for e in EditFocusEstimator(s.bm25, g, k=focus_k)
             .estimate(case.case_id, case.artifact_id, focus=focus) if _doc(e.artifact_id) in keep}
    after = before | set(cont_s) | set(foc_s)                # recommended pool (anchor = ablation only)
    out: Dict[str, object] = {"gold": gold, "before": before, "after": after, "containment": cont_s,
                              "anchor": anc_s, "edit_focus": foc_s}
    if collect:
        cfx = fb.build(g, case, bm25=s.bm25, retrieval_log=s.exposure_log, gold=gold, keep_docs=keep,
                       extra_candidates=(after | set(anc_s)) - before)
        keepc = [k for k, n in enumerate(cfx.names) if n in CONTENT_FEATURES]
        feats = [[float(cfx.X[r, k]) for k in keepc] + [cont_s.get(c, 0.0), anc_s.get(c, 0.0), foc_s.get(c, 0.0)]
                 for r, c in enumerate(cfx.candidates)]
        nodes, edges = case_extension(g, base_ids, planted)
        out["example"] = ImpactExample(case.case_id, cs.split, cs.attack, case.artifact_id, list(cfx.candidates),
                                       [int(v) for v in cfx.y], feats,
                                       [cfx.names[k] for k in keepc] + ["containment", "anchor", "edit_focus"],
                                       nodes, edges)
    return out


def _summarise(rows, style_hits, style_hits_before, seed) -> Dict[str, object]:
    def mean(xs):
        xs = [x for x in xs if x is not None]
        return round(float(np.mean(xs)), 4) if xs else None

    by_attack = {}
    for attack in MODES:
        rs = [r for r in rows if r["attack"] == attack]
        if not rs:
            continue
        d = np.array([r["recall_after"] - r["recall_before"] for r in rs])
        b = np.random.default_rng(seed).choice(d, size=(2000, len(d)), replace=True).mean(axis=1)
        by_attack[attack] = {
            "cases": len(rs),
            "recall_before": mean([r["recall_before"] for r in rs]),
            "recall_after": mean([r["recall_after"] for r in rs]),
            "recall_gain_ci95": [round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)],
            "pool_before": mean([r["pool_before"] for r in rs]),
            "pool_after": mean([r["pool_after"] for r in rs]),
            "naive_majority_wrong": mean([None if r["naive_majority_wrong"] is None else float(r["naive_majority_wrong"])
                                          for r in rs]),
            "lineage_majority_wrong": mean([None if r["lineage_majority_wrong"] is None
                                            else float(r["lineage_majority_wrong"]) for r in rs]),
        }
    return {"cases": len(rows), "by_attack": by_attack,
            "planted_recall_by_style": {st: {"n": len(v), "before": mean(style_hits_before[st]), "after": mean(v)}
                                        for st, v in sorted(style_hits.items())}}
