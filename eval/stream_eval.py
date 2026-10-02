"""
eval/stream_eval.py — end-to-end streaming experiment (roadmap step 6): snapshots -> change detector ->
event queue -> maintenance worker (apply, plan, execute, commit) -> probe answers on the final state.

Snapshot t1 is snapshot t0 with real edits:
  UPDATE  `n_updates` FACT_LEVEL mutations (ground truth: chunk, key, old -> new value)
  CREATE  `n_creates` new chat chunks restating an existing fact ("FYI: ...")
  DELETE  `n_deletes` chunks removed from their source
Measured: detector precision/recall per change type, fact-diff accuracy (did the diff name the mutated key?),
queue idempotency (re-detection adds 0 events), and probe CRAG on the final state for M0 (changes only) vs
M6 (full maintenance) — both workers consume the SAME queue, in separate consumer groups, on separate graphs.
"""
from __future__ import annotations

import random
from collections import Counter
from datetime import datetime
from typing import Dict

from p1_data.change_detector import ChangeDetector, ChunkRecord, snapshot_from_graph
from p1_data.event_queue import EventQueue
from p1_data.memory import EpisodicLog
from p1_data.mutation_engine import MutationEngine
from p2_estimation.erb_lexicon import erb_extractor, normalise_title
from p3_optimization.pipeline import MaintenancePipeline
from p3_optimization.worker import MaintenanceWorker
from serving.bm25 import BM25, BM25Estimator
from serving.readers import ExtractiveReader
from eval.maintenance_eval import authoritative_candidates, make_conflict_filter
from eval.probes import CRAG, make_probe, score


def run_stream(setup, *, n_updates: int = 30, n_creates: int = 10, n_deletes: int = 10, at: datetime,
               seed: int = 41, k: int = 5) -> Dict[str, object]:
    rng = random.Random(seed)
    base = setup.graph
    hint = lambda cid: normalise_title(setup.titles.get(cid.split("#c")[0], ""))  # noqa: E731
    snap0 = snapshot_from_graph(base, subject_hint=hint)
    snap1 = dict(snap0)
    truth = {}
    cases = []
    pool = authoritative_candidates(setup, MutationEngine(base, seed=seed), "FACT_LEVEL", 2)
    used = set()
    for i, f0 in enumerate(rng.sample(pool, min(n_updates * 3, len(pool)))):
        if len(cases) >= n_updates:
            break
        if f0.artifact_id in used:
            continue                                        # one edit per chunk in this snapshot
        case = MutationEngine(base.fork(), seed=seed * 1000 + i).make_case(base.get_fact(f0.fact_id),
                                                                         mode="FACT_LEVEL", at=at, effective=at)
        used.add(f0.artifact_id)
        r = snap1[f0.artifact_id]
        snap1[f0.artifact_id] = ChunkRecord(case.new_content, r.source_id, r.domain, r.parent, r.subject_hint)
        truth[f0.artifact_id] = "UPDATE"
        cases.append(case)
    others = sorted(c for c in snap0 if c not in used)
    for j, cid in enumerate(rng.sample(others, min(n_creates, len(others)))):
        r = snap0[cid]
        new_id = f"{r.parent}#c9{j:02d}"
        sentence = r.content.split(". ")[0][:300]
        snap1[new_id] = ChunkRecord(f"FYI: {sentence}.", "slack", r.domain, r.parent, r.subject_hint)
        truth[new_id] = "CREATE"
    rest = sorted(c for c in snap0 if c not in used and c not in truth)
    for cid in rng.sample(rest, min(n_deletes, len(rest))):
        del snap1[cid]
        truth[cid] = "DELETE"

    det = ChangeDetector(lambda: erb_extractor(setup.whitelist))
    changes = det.diff(snap0, snap1, at)
    found = {c.event.source_artifact_id: c.event.change_type for c in changes}
    detection = {}
    for t in ("CREATE", "UPDATE", "DELETE"):
        gold = {c for c, tt in truth.items() if tt == t}
        pred = {c for c, tt in found.items() if tt == t}
        detection[t] = {"gold": len(gold), "detected": len(pred), "true_positive": len(gold & pred)}
    key_hits = sum(1 for case in cases for c in changes
                   if c.event.source_artifact_id == case.artifact_id and tuple(case.key) in c.fact_diff.changed_keys)
    q = EventQueue()
    published = sum(q.publish(c.event.event_id, c) is not None for c in changes)
    again = [q.publish(c.event.event_id, c) for c in det.diff(snap0, snap1, at)]
    duplicate_drops, added_again = sum(o is None for o in again), sum(o is not None for o in again)

    results, stats = {}, {}
    reader = ExtractiveReader(lambda: erb_extractor(setup.whitelist))
    for name, maintain in (("M0", False), ("M6", True)):
        g = base.fork()
        idx = BM25({n.artifact_id: n.content for n in g.nodes("CHUNK", retrievable_only=True)})
        pipe = MaintenancePipeline(g, setup.registry, extractor=erb_extractor(setup.whitelist), log=EpisodicLog())
        plan_kw = dict(typed_only=True, conflict_filter=make_conflict_filter(setup),
                       extra_estimators=[BM25Estimator(idx, g)], invalidate_superseded=False, conflict_scope="change",
                       fold_quality=True, exposure_prior=0.1, quality_scope="conflicts")
        w = MaintenanceWorker(pipe, q, group=name, retrieval_log=setup.exposure_log, plan_kw=plan_kw,
                              maintain=maintain, index=idx)
        st = w.run(at)
        stats[name] = {"processed": st.processed, "by_type": st.by_type, "actions": st.actions,
                       "seconds": round(st.seconds, 2), "errors": st.errors[:3], "lag": q.lag(name)}
        labels = Counter()
        crag = []
        for case in cases:
            p = make_probe(case)
            hits = [(c, g.get_node(c).content, g.get_node(c).source_id) for c, _ in idx.search(p.question, k)
                    if g.has_node(c) and g.get_node(c).retrievable]
            lab = score(p, reader.read(p, hits).answer)
            labels[lab] += 1
            crag.append(CRAG[lab])
        deleted_ok = all(not g.get_node(c).retrievable for c, t in truth.items() if t == "DELETE" and g.has_node(c))
        created_ok = all(g.has_node(c) and g.get_node(c).retrievable for c, t in truth.items() if t == "CREATE")
        results[name] = {"labels": dict(labels), "crag_mean": round(sum(crag) / len(crag), 4) if crag else None,
                         "deleted_not_retrievable": deleted_ok, "created_retrievable": created_ok}
    return {"detection": detection, "fact_diff_named_mutated_key": f"{key_hits}/{len(cases)}",
            "queue": {"published": published, "duplicates_dropped_on_redetect": duplicate_drops,
                      "added_on_redetect": added_again},
            "workers": stats, "probes": results}
