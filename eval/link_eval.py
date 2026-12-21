"""
eval/link_eval.py — Review 1 evidence for cross-source linking (template §4.2, items 1–6).

Question: does linking lift candidate-pool recall on INJECTED cases, the 0.33 ceiling Phase 1 found for every
impact estimator (VALIDITY_REVIEW §E1)?

Protocol (kept identical to eval/e1_supervised.py so the "before" number is the Phase 1 number):
  * documents split once by eval.e1_supervised.split_documents; cases come from TEST documents, seed + 1
  * per case: fork the graph, plant k copies (MutationEngine INJECTED), index the copies (BM25, containment,
    dense) as deployment would on arrival, then
        pool_before = FeatureBuilder candidates   (TRACE ∪ PPR ∪ BM25 top-50 ∪ co-retrieval ∪ semantic)
        pool_after  = pool_before ∪ ContainmentEstimator (3-shingle, whole chunk)
                                  ∪ SentenceAnchorEstimator (idf unigram, the edited sentence only)
                                  ∪ dense neighbours (if a dense index is given)
  * gold = mutation-engine gold, CHUNK artifacts in test documents (planted copies + natural copies)

copy_style:
  verbatim     the engine's own copies: template prefix + the exact sentence (Phase 1 protocol)
  paraphrased  the same copies, lexically perturbed (synonyms, dropped function words, prefix moved) with the
               numbers and entity tokens kept. Containment on verbatim copies is an UPPER BOUND; the paraphrased
               number is the one to defend. Report both.

Ablation: recall_bm25_focus_only queries plain BM25 with the same edited sentence (top focus_bm25_k). If it matches
the anchor estimator, the gain comes from QUERYING WITH THE EDITED SENTENCE, not from the new index — say so.

Link precision is reported against construction gold only: a proposed link to a non-gold chunk can still be a
genuine relation, so it is a LOWER bound; adjudicate a sample by hand before claiming precision.
"""
from __future__ import annotations

import random
import re
import time
import tracemalloc
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np

from eval.e1_supervised import split_documents
from p1_data.mutation_engine import MutationEngine
from p2_estimation.containment import (ContainmentEstimator, ContainmentIndex, SentenceAnchorEstimator,
                                      changed_sentence)
from p2_estimation.erb_lexicon import erb_extractor
from p2_estimation.lgbm_estimator import FeatureBuilder, _doc

_SYN = {"target": "goal", "limit": "cap", "retained": "kept", "service": "system", "team": "group",
        "policy": "rule", "for": "on", "has": "carries", "is": "stands at", "are": "remain", "the": "",
        "a": "", "an": "", "of": "", "days": "days", "minutes": "minutes", "logs": "log data"}
_WORD = re.compile(r"[A-Za-z]+")


def paraphrase(text: str, rng: random.Random, p: float = 0.7) -> str:
    """Lexical perturbation that keeps numbers, units and hyphenated codenames intact."""
    body = re.sub(r"^(FYI: |Reminder for the team — |Per the .{0,60}? page: |Quick note from the last sync: |"
                  r"As documented, )", "", text)

    def swap(m):
        w = m.group(0)
        r = _SYN.get(w.lower())
        return r if (r is not None and rng.random() < p) else w
    out = re.sub(r"(?<![-\w])[A-Za-z]+(?![-\w])", swap, body)
    out = re.sub(r"\s{2,}", " ", out).strip()
    return f"{out} (as mentioned earlier)" if rng.random() < 0.5 else f"Heads up, {out}"


def run_link_eval(s, n_cases: int, *, at: datetime, seed: int = 7, copy_style: str = "verbatim",
                  containment_threshold: float = 0.5, dense=None, sim_threshold: float = 0.80, sim_k: int = 5,
                  k_inject: int = 2, train_share: float = 0.7,
                  anchor_threshold: float = 0.6, anchor_max_df: int = 500,
                  focus_bm25_k: int = 10) -> Dict[str, object]:
    if copy_style not in ("verbatim", "paraphrased"):
        raise ValueError(copy_style)
    _, test_docs = split_documents(s.titles, train_share)
    fb = FeatureBuilder(s.registry, s.titles)
    pool = [f for f in MutationEngine(s.graph, seed=seed).candidates() if _doc(f.artifact_id) in test_docs]
    rng = random.Random(seed + 1)
    picked = rng.sample(pool, min(n_cases, len(pool)))
    prng = random.Random(seed + 99)

    tracemalloc.start()
    t0 = time.perf_counter()
    cidx = ContainmentIndex.from_graph(s.graph)
    aidx = ContainmentIndex.from_graph(s.graph, k=1, weighting="idf", max_df=anchor_max_df, min_shingles=3)
    index_seconds = time.perf_counter() - t0
    index_peak_mb = tracemalloc.get_traced_memory()[1] / 2 ** 20
    tracemalloc.stop()

    rows: List[Dict[str, float]] = []
    t_cont = t_base = t_anchor = 0.0
    for i, f0 in enumerate(picked):
        g = s.graph.fork()
        eng = MutationEngine(g, seed=(seed + 1) * 1000 + i, extractor=erb_extractor(s.whitelist))
        case = eng.make_case(g.get_fact(f0.fact_id), mode="INJECTED", at=at, effective=at, k_inject=k_inject)
        if copy_style == "paraphrased":
            for inj in case.injected:
                g.update_node_content(inj, paraphrase(g.get_node(inj).content, prng), at)
        for inj in case.injected:
            s.bm25.update(inj, g.get_node(inj).content)
            cidx.add(inj, g.get_node(inj).content)
            aidx.add(inj, g.get_node(inj).content)
            if dense is not None:
                dense.update(inj, g.get_node(inj).content)
        try:
            gold = {a for a in case.gold_impacted if g.has_node(a) and g.get_node(a).artifact_type == "CHUNK"
                    and _doc(a) in test_docs}
            if not gold:
                continue
            tb = time.perf_counter()
            cf = fb.build(g, case, bm25=s.bm25, retrieval_log=s.exposure_log, gold=gold, keep_docs=test_docs)
            t_base += time.perf_counter() - tb
            before = set(cf.candidates)
            tc = time.perf_counter()
            cont = {e.artifact_id for e in ContainmentEstimator(cidx, g, threshold=containment_threshold)
                    .estimate(case.case_id, case.artifact_id) if _doc(e.artifact_id) in test_docs}
            t_cont += time.perf_counter() - tc
            ta = time.perf_counter()
            focus = changed_sentence(g.get_node(case.artifact_id).content, case.new_content)
            anchor = {e.artifact_id for e in SentenceAnchorEstimator(aidx, g, threshold=anchor_threshold)
                      .estimate(case.case_id, case.artifact_id, focus=focus) if _doc(e.artifact_id) in test_docs}
            t_anchor += time.perf_counter() - ta
            # ablation baseline: plain BM25 queried with the same focus sentence (is the anchor index needed?)
            bm_focus = {d for d, _ in s.bm25.search(focus, focus_bm25_k + 1)
                        if d != case.artifact_id and _doc(d) in test_docs and g.has_node(d)
                        and g.get_node(d).artifact_type == "CHUNK"} if focus else set()
            sim = set()
            if dense is not None:
                v = dense.M[dense.row[case.artifact_id]] if case.artifact_id in dense.row else \
                    dense.embedder.encode([g.get_node(case.artifact_id).content])[0]
                sc = np.where(dense.live, dense.M @ v, -np.inf)
                own = _doc(case.artifact_id).split("#c")[0]
                for j in np.argsort(-sc)[: sim_k + 1]:
                    c = dense.ids[j]
                    if sc[j] >= sim_threshold and c != case.artifact_id and _doc(c) in test_docs \
                            and c.split("#c")[0] != own:
                        sim.add(c)
            after = before | cont | anchor | sim
            planted = {a for a in gold if a in case.injected}
            rows.append({
                "recall_before": len(before & gold) / len(gold),
                "recall_after": len(after & gold) / len(gold),
                # recommended configuration after the ERB run: Phase 1 pool ∪ containment ∪ edit-focused BM25
                "recall_after_focus": len((before | cont | bm_focus) & gold) / len(gold),
                "pool_after_focus": len(before | cont | bm_focus),
                "recall_containment_only": len(cont & gold) / len(gold),
                "recall_anchor_only": len(anchor & gold) / len(gold),
                "anchor_links": len(anchor),
                "recall_bm25_focus_only": len(bm_focus & gold) / len(gold),
                "anchor_precision_vs_gold": (len(anchor & gold) / len(anchor)) if anchor else float("nan"),
                "recall_similarity_only": len(sim & gold) / len(gold) if dense is not None else float("nan"),
                "planted_recall_before": len(before & planted) / len(planted) if planted else float("nan"),
                "planted_recall_after": len(after & planted) / len(planted) if planted else float("nan"),
                "pool_before": len(before), "pool_after": len(after), "new_candidates": len(after - before),
                "containment_links": len(cont),
                "containment_precision_vs_gold": (len(cont & gold) / len(cont)) if cont else float("nan"),
            })
        finally:
            for inj in case.injected:
                s.bm25.remove(inj)
                cidx.remove(inj)
                aidx.remove(inj)
                if dense is not None:
                    dense.remove(inj)
    agg: Dict[str, float] = {}
    keys = rows[0].keys() if rows else []
    for k in keys:
        v = [r[k] for r in rows if not (isinstance(r[k], float) and np.isnan(r[k]))]
        agg[k] = round(float(np.mean(v)), 4) if v else None
    # paired bootstrap CI on the recall gain (same cases before/after)
    ci = None
    if rows:
        d = np.array([r["recall_after"] - r["recall_before"] for r in rows])
        b = np.random.default_rng(seed).choice(d, size=(2000, len(d)), replace=True).mean(axis=1)
        ci = [round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)]
    return {"mode": "INJECTED", "copy_style": copy_style, "cases": len(rows), "metrics": agg,
            "recall_gain_ci95": ci, "containment_threshold": containment_threshold,
            "anchor_threshold": anchor_threshold,
            "similarity": None if dense is None else {"threshold": sim_threshold, "k": sim_k,
                                                      "embedder": getattr(dense.embedder, "name", "?")},
            "runtime": {"containment_index_build_s": round(index_seconds, 3),
                        "containment_index_peak_mb": round(index_peak_mb, 1),
                        "containment_query_ms_per_case": round(1000 * t_cont / max(1, len(rows)), 2),
                        "anchor_query_ms_per_case": round(1000 * t_anchor / max(1, len(rows)), 2),
                        "phase1_pool_ms_per_case": round(1000 * t_base / max(1, len(rows)), 2)},
            "indexed_chunks": len(cidx)}
