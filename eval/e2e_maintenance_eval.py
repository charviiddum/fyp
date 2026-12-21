"""
eval/e2e_maintenance_eval.py — does better impact ranking give better ANSWERS? (Phase 2, P2-5 end to end)

The enterprise setting. An authoritative page changes; copies of the old value sit in other tools (Slack, Jira,
Gmail, ...). The automatic maintainer (M6-TR-ID, the Phase 1 final system) fixes what it can prove from extracted
facts. Whatever it cannot prove goes to a human reviewer, whose capacity is the scarce resource: B reviews per
change. The impact ranker decides WHICH candidates the reviewer sees. The reviewer is an oracle on what they see
(a stale copy is rewritten to the new value, or quarantined if the rewrite fails); they never see the rest.

Cases: cross-source UPDATE cases on TEST documents (held-out seeds), generated fresh — never the exported training
cases. Rankers are trained on the exported DEV examples only (train documents). Nothing is tuned on these cases:
budgets, thresholds and model settings are fixed before the run.

Strategies, all on the same case and the same post-change index:
  M0                         no maintenance
  M6-TR-ID                   automatic maintenance only
  review@B:<ranker>          reviewer fixes stale copies among the ranker's top-B (no automatic maintenance)
  M6-TR-ID+review@B:<ranker> automatic maintenance, then the reviewer gets the top-B of what M6 did not touch
  oracle                     every stale copy fixed (upper bound)
Outcome: the probe question about the changed fact is answered from the top-k retrieved chunks by the same
extractive reader as Phase 1, and labelled CORRECT / STALE / WRONG / REFUSED (CRAG +1 / -1 / -1 / 0).
Reported on EXPOSED cases (a stale copy reaches the top-k before maintenance), with paired bootstrap CIs.
Also reported: reviews needed to repair EVERY stale copy (rank of the last stale copy in each ranker's order),
a reader-independent cost measure.
"""
from __future__ import annotations

import random
import time
from collections import Counter, defaultdict
from datetime import datetime
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from eval.cross_source_eval import case_candidates, generate_cases
from eval.erb_setup import doc_of
from eval.gnn_eval import pick_embedder, train_rankers
from eval.maintenance_eval import apply_plans, make_conflict_filter
from eval.probes import CRAG, make_probe, score
from p1_data.executor import replace_value, rewrite_by_fact
from p1_data.memory import EpisodicLog
from p2_estimation.containment import ContainmentIndex
from p2_estimation.erb_lexicon import erb_extractor, normalise_title
from p2_estimation.gnn import Reducer, prepare_cases
from p2_estimation.graph_dataset import GraphData, ImpactExample
from p2_estimation.lgbm_estimator import FeatureBuilder
from p3_optimization.pipeline import MaintenancePipeline
from serving.bm25 import BM25, BM25Estimator
from serving.readers import ExtractiveReader
from serving.view import EvalView

RANKERS = ("trace", "edit_focus", "pair-GBM", "SGC", "R-SAGE")
BUDGETS = (1, 2, 3, 5)


def _order(scores: np.ndarray, salt: str) -> List[int]:
    """Descending score, ties broken by a fixed per-case random key (candidate order must not matter)."""
    rnd = random.Random(salt)
    key = [rnd.random() for _ in range(len(scores))]
    return sorted(range(len(scores)), key=lambda i: (-float(scores[i]), key[i]))


def _fix(view: EvalView, g, cid: str, old: str, new: str) -> None:
    """Oracle reviewer on a stale copy: rewrite the value; if the rewrite fails, quarantine the chunk."""
    cur = view.content(cid)
    txt = rewrite_by_fact(cur, g.facts_for(cid, as_of=None), old, new) or replace_value(cur, old, new)
    if txt and txt != cur:
        view.set_content(cid, txt)
        view.reindex(cid, txt)
    else:
        view.set_retrievable(cid, False)


def run_e2e(s, data: GraphData, train_examples: Sequence[ImpactExample], *, seeds: Sequence[int], n_cases: int,
            at: datetime, th, budgets: Sequence[int] = BUDGETS, rankers: Sequence[str] = RANKERS, k: int = 5,
            hidden: int = 64, epochs: int = 40, rsage_seeds: Sequence[int] = (0, 1, 2), backend=None,
            log: Callable[[str], None] = print, progress: Optional[Callable[[int, int], None]] = None) -> List[dict]:
    from p3_optimization.priority_resolver import PolicyConfig
    t0 = time.time()
    emb = pick_embedder(data)
    reducer = Reducer.fit(data, 64)
    dev = [c for c in prepare_cases(data, [e for e in train_examples if e.split == "dev"], reducer=reducer,
                                    embedder=emb, registry=s.registry) if c.y.sum() > 0 and (c.y < 1).any()]
    names = train_examples[0].pair_feature_names
    trained = train_rankers(dev, names=names, hidden=hidden, epochs=epochs, seeds=rsage_seeds)
    score_fn = {r: trained[r] for r in rankers}
    log(f"[{time.time() - t0:6.1f}s] rankers trained on {len(dev)} DEV cases: {list(rankers)}")

    fb = FeatureBuilder(s.registry, s.titles)
    cidx = ContainmentIndex.from_graph(s.graph)
    aidx = ContainmentIndex.from_graph(s.graph, k=1, weighting="idf", max_df=500, min_shingles=3)
    base_ids = sorted(n.artifact_id for n in s.graph.nodes("CHUNK", retrievable_only=True))
    qa = BM25({c: s.graph.get_node(c).content for c in base_ids})        # the serving index the reader sees
    reader = ExtractiveReader(lambda: erb_extractor(s.whitelist))
    cfilter = make_conflict_filter(s)
    policy = PolicyConfig(intra_document_propagation=True, trust_gate_resolution=th.trust_gate_resolution)
    rows: List[dict] = []
    for seed in seeds:
        n_done = 0
        for g, cs, _, keep in generate_cases(s, n_cases, split="heldout", at=at, seed=seed, attacks=("UPDATE",)):
            case = cs.case
            planted = list(cs.styles)
            for c in planted:
                t = g.get_node(c).content
                s.bm25.update(c, t)
                aidx.add(c, t)
                qa.update(c, t)
            try:
                cc = case_candidates(s, g, cs, keep, fb=fb, cidx=cidx, aidx=aidx, at=at, base_ids=base_ids,
                                     containment_threshold=th.containment_estimator, anchor_threshold=th.anchor,
                                     focus_k=th.edit_focus_k, containment_edge=th.containment_edge, collect=True)
                if cc is None:
                    continue
                ex = cc["example"]
                pc = prepare_cases(data, [ex], reducer=reducer, embedder=emb, registry=s.registry)[0]
                stale = set(cc["gold"])
                order = {r: [ex.candidates[i] for i in _order(np.asarray(score_fn[r](pc), float), case.case_id)]
                         for r in rankers}
                origin = case.artifact_id
                pre = g.get_node(origin).content
                view = EvalView(g, qa, base_text=lambda cid, pre=pre, origin=origin:
                                pre if cid == origin else g.get_node(cid).content)
                view.checkpoint()
                pipe = MaintenancePipeline(g, s.registry, extractor=erb_extractor(s.whitelist), log=EpisodicLog(),
                                           backend=backend, policy_cfg=policy)
                hint = normalise_title(s.titles.get(doc_of(origin), ""))
                pipe.apply_change(case.event, case.new_content, case.effective, at, subject_hint=hint)
                view.reindex(origin, case.new_content)
                probe = make_probe(case)
                m0 = view.search(probe.question, k)
                exposed = any(cid in stale for cid, _, _ in m0)
                out = pipe.plan_change(case.event, at, s.exposure_log, typed_only=True, conflict_filter=cfilter,
                                       extra_estimators=[BM25Estimator(qa, g)], invalidate_superseded=False,
                                       conflict_scope="change", fold_quality=True, exposure_prior=0.1,
                                       quality_scope="conflicts")
                m6_cost = sum(p.cost for p in out.plans if p.action != "RETAIN")
                touched = {p.artifact_id for p in out.plans if p.action != "RETAIN"}

                def evaluate(strategy, ranker, budget, *, m6: bool, review: Sequence[str]):
                    view.checkpoint()
                    if m6:
                        apply_plans(view, g, out.plans, out.new_values)
                    fixed = [c for c in review if c in stale]
                    for c in fixed:
                        _fix(view, g, c, case.old_value, case.new_value)
                    hits = view.search(probe.question, k)
                    label = score(probe, reader.read(probe, hits).answer)
                    view.revert()
                    rows.append({"seed": seed, "case_id": case.case_id, "exposed": exposed, "strategy": strategy,
                                 "ranker": ranker, "budget": budget, "label": label, "crag": CRAG[label],
                                 "reviews": len(review), "stale_fixed": len(fixed), "stale_total": len(stale),
                                 "m6_cost": round(m6_cost, 3) if m6 else 0.0,
                                 "m6_touched_stale": len(stale & touched) if m6 else 0})

                evaluate("M0", "", 0, m6=False, review=())
                evaluate("oracle", "", len(stale), m6=False, review=sorted(stale))
                evaluate("M6-TR-ID", "", 0, m6=True, review=())
                for r in rankers:
                    last = max(order[r].index(c) for c in stale if c in order[r]) + 1 if stale & set(order[r]) \
                        else None
                    rows.append({"seed": seed, "case_id": case.case_id, "exposed": exposed,
                                 "strategy": "reviews_to_full_repair", "ranker": r, "budget": 0, "label": "",
                                 "crag": np.nan, "reviews": last if last is not None else len(order[r]),
                                 "stale_fixed": len(stale & set(order[r])), "stale_total": len(stale),
                                 "m6_cost": 0.0, "m6_touched_stale": 0})
                    rest = [c for c in order[r] if c not in touched]
                    for b in budgets:
                        evaluate(f"review@{b}", r, b, m6=False, review=order[r][:b])
                        evaluate(f"M6-TR-ID+review@{b}", r, b, m6=True, review=rest[:b])
                view.revert()
                n_done += 1
                if progress:
                    progress(n_done, n_cases)
            finally:
                for c in planted:
                    s.bm25.remove(c)
                    cidx.remove(c)
                    aidx.remove(c)
                    qa.remove(c)
        log(f"[{time.time() - t0:6.1f}s] seed {seed}: {n_done} held-out UPDATE cases")
    return rows


def _boot(x: Sequence[float], seed: int = 0, n: int = 4000):
    x = np.asarray(x, float)
    if len(x) == 0:
        return float("nan"), float("nan")
    b = np.random.default_rng(seed).choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def summarise(rows: Sequence[dict], *, subset: str = "exposed", ref: str = "R-SAGE",
              others: Sequence[str] = ("pair-GBM", "edit_focus", "trace", "SGC")) -> Dict[str, object]:
    rs = [r for r in rows if subset == "all" or r["exposed"]]
    by: Dict[tuple, List[dict]] = defaultdict(list)
    for r in rs:
        by[(r["strategy"], r["ranker"])].append(r)
    table = {}
    for (strat, rk), xs in sorted(by.items()):
        name = f"{strat}:{rk}" if rk else strat
        if strat == "reviews_to_full_repair":
            v = [x["reviews"] for x in xs]
            table[name] = {"n": len(xs), "mean_reviews": round(float(np.mean(v)), 3),
                           "median_reviews": float(np.median(v))}
            continue
        c = Counter(x["label"] for x in xs)
        cr = [x["crag"] for x in xs]
        lo, hi = _boot(cr)
        table[name] = {"n": len(xs), "correct": c.get("CORRECT", 0), "stale": c.get("STALE", 0),
                       "wrong": c.get("WRONG", 0), "refused": c.get("REFUSED", 0),
                       "crag": round(float(np.mean(cr)), 4), "crag_ci95": [round(lo, 4), round(hi, 4)],
                       "stale_rate": round(c.get("STALE", 0) / len(xs), 4),
                       "reviews": round(float(np.mean([x["reviews"] for x in xs])), 3),
                       "m6_cost": round(float(np.mean([x["m6_cost"] for x in xs])), 3),
                       "m6_stale_coverage": round(float(np.sum([x["m6_touched_stale"] for x in xs]) /
                                                        max(1, np.sum([x["stale_total"] for x in xs]))), 4)}
    # paired: same case, ref ranker minus another ranker, per strategy family and budget
    val = {(r["seed"], r["case_id"], r["strategy"], r["ranker"]): r for r in rs}
    paired = {}
    strategies = sorted({r["strategy"] for r in rs if r["ranker"] and r["strategy"] != "reviews_to_full_repair"})
    for strat in strategies:
        for o in others:
            d = [val[(sd, cid, strat, ref)]["crag"] - val[(sd, cid, strat, o)]["crag"]
                 for (sd, cid, st, rk) in val if st == strat and rk == ref and (sd, cid, strat, o) in val]
            if d:
                lo, hi = _boot(d)
                paired[f"{strat}: {ref} - {o}"] = [round(float(np.mean(d)), 4), round(lo, 4), round(hi, 4), len(d)]
        d = [val[(sd, cid, strat, ref)]["crag"] - val[(sd, cid, "M6-TR-ID", "")]["crag"]
             for (sd, cid, st, rk) in val if st == strat and rk == ref and strat.startswith("M6-TR-ID+")
             and (sd, cid, "M6-TR-ID", "") in val]
        if d:
            lo, hi = _boot(d)
            paired[f"{strat}:{ref} - M6-TR-ID alone"] = [round(float(np.mean(d)), 4), round(lo, 4), round(hi, 4),
                                                         len(d)]
    for o in others:                                   # review effort to full repair: other minus ref (saved)
        d = [val[(sd, cid, "reviews_to_full_repair", o)]["reviews"] - val[(sd, cid, "reviews_to_full_repair", ref)]
             ["reviews"] for (sd, cid, st, rk) in val if st == "reviews_to_full_repair" and rk == ref
             and (sd, cid, "reviews_to_full_repair", o) in val]
        if d:
            lo, hi = _boot(d)
            paired[f"reviews saved to full repair: {o} - {ref}"] = [round(float(np.mean(d)), 3), round(lo, 3),
                                                                     round(hi, 3), len(d)]
    return {"subset": subset, "cases": len({(r["seed"], r["case_id"]) for r in rs}), "table": table,
            "paired_mean_ci95_n": paired}


def print_summary(summ: Dict[str, object], log=print) -> None:
    log(f"  {summ['subset'].upper()} cases: {summ['cases']}")
    log(f"  {'strategy':<34} {'n':>4} {'correct':>7} {'stale':>6} {'CRAG (95% CI)':>24} {'reviews':>8} {'M6 cost':>8}")
    for name, m in summ["table"].items():
        if "crag" not in m:
            continue
        ci = f"{m['crag']:+.3f} ({m['crag_ci95'][0]:+.2f},{m['crag_ci95'][1]:+.2f})"
        log(f"  {name:<34} {m['n']:>4} {m['correct']:>7} {m['stale']:>6} {ci:>24} {m['reviews']:>8.2f} "
            f"{m['m6_cost']:>8.2f}")
    m6 = summ["table"].get("M6-TR-ID")
    if m6:
        log(f"  M6-TR-ID acts on {m6['m6_stale_coverage']:.1%} of stale copies by itself")
    log("  reviews needed to repair every stale copy (mean / median):")
    for name, m in summ["table"].items():
        if "mean_reviews" in m:
            log(f"    {name:<40} {m['mean_reviews']:6.2f} / {m['median_reviews']:.0f}")
    log("  paired differences (mean, 95% CI, n):")
    for k, v in summ["paired_mean_ci95_n"].items():
        log(f"    {k:<52} {v[0]:+.3f}  ({v[1]:+.3f}, {v[2]:+.3f})  n={v[3]}")
