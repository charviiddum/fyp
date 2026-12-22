"""
eval/linked_loop_eval.py — linking and learned ranking INSIDE the maintenance loop: do answers improve, and what
gets damaged? (Phase 2, integration of M3 / P2-5 with M6-TR-ID)

eval/e2e_maintenance_eval.py used the rankers only to order a reviewer's queue. Here they decide what the automatic
loop may repair. All arms share one case, one post-change state and one serving index:

  M0                 no maintenance
  M6-TR-ID           the Phase 1 final system; its graph holds no link edges
  links              + cross-source linking: every linked chunk that restates the replaced value may be repaired
  links+<ranker>     the same, but only chunks the ranker scores above its threshold: edit_focus (the BM25 score
                     alone, the non-learned control), pair-GBM, SGC, R-SAGE
  links+R-SAGE, contested too   the same without the contested-change rule of MaintenancePipeline.plan_change
  oracle             every stale copy fixed
  <arm>+review@B     then a reviewer fixes the stale copies among the first B chunks of that arm's own review queue
                     (M6-TR-ID has no ranker, so its reviewer uses the R-SAGE order)

UPDATE  an authoritative page changes and its planted + natural copies are stale. Reported: answers, share of stale
        copies acted on, and FALSE ACTIONS: chunks changed or hidden that are not in the construction gold.
POISON  the same copies, but a planted copy in a source of the SAME authority tier is edited to a wrong value. Every
        other holder is right. Linking shows the loop more true copies, so it also gives a bad edit more to damage.
        Reported: answers (truth = the old value) and the share of true copies acted on.

Protocol. Rankers train on the exported DEV examples. Each arm's threshold maximises F1 of linked repairs against gold
on fresh DEV cases (train documents, skipping every page the rankers trained on). Held-out cases (test documents, two
unseen copy styles) are run once with both frozen. Unlike the export, live candidates are NOT restricted to test documents.
"""
from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import replace
from datetime import datetime
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from eval.cross_source_eval import generate_cases
from eval.e2e_maintenance_eval import _fix
from eval.erb_setup import doc_of
from eval.maintenance_eval import apply_plans, make_conflict_filter
from eval.probes import CRAG, make_probe, score
from p1_data.memory import EpisodicLog
from p1_data.mutation_engine import MutationEngine, make_poison_case
from p2_estimation.containment import ContainmentIndex
from p2_estimation.erb_lexicon import erb_extractor, normalise_title
from p2_estimation.gnn import prepare_cases
from p2_estimation.lgbm_estimator import FeatureBuilder
from p2_estimation.link_impact import CalibratedRanker, CrossSourceLinker
from p3_optimization.impact import PPREstimator, TraceEstimator
from p3_optimization.pipeline import MaintenancePipeline
from p3_optimization.priority_resolver import PolicyConfig
from serving.bm25 import BM25, BM25Estimator
from serving.readers import ExtractiveReader
from serving.view import EvalView

GATES = ("edit_focus", "pair-GBM", "SGC", "R-SAGE")
ARMS = ("M6-TR-ID", "links") + tuple(f"links+{r}" for r in GATES)
UNGUARDED = "links+R-SAGE, contested too"      # ablation: also acts when an equal authority contradicts the change
ARMS += (UNGUARDED,)
BUDGETS = (1, 3)
F1_GRID = tuple(round(0.05 * i, 2) for i in range(20))


class RankerSet:
    """Scores one live example with every ranker, preparing the graph case once."""
    act_threshold = 0.0

    def __init__(self, rankers: Dict[str, CalibratedRanker]):
        self.rankers = rankers
        first = next(iter(rankers.values()))
        self.data, self._prep = first.data, dict(reducer=first.reducer, embedder=first.embedder,
                                                 registry=first.registry)
        self.last: Dict[str, Dict[str, float]] = {}

    def probabilities(self, ex) -> np.ndarray:
        c = prepare_cases(self.data, [ex], **self._prep)[0]
        p = {k: r.case_probabilities(c) for k, r in self.rankers.items()}
        self.last = {k: dict(zip(ex.candidates, map(float, v))) for k, v in p.items()}
        return next(iter(p.values()))


class _Precomputed:
    """An estimator's output, reused by every arm that plans from the same graph state."""

    def __init__(self, est, event_id: str, changed: str):
        self.name, self._out = est.name, est.estimate(event_id, changed)

    def estimate(self, event_id, changed, as_of=None):
        return self._out


class LoopHarness:
    """Shared indexes for many cases on one corpus. `cases` leaves every index as it found it."""

    def __init__(self, s, rankers: Dict[str, CalibratedRanker], th, *, at: datetime, k: int = 5, backend=None):
        self.s, self.th, self.at, self.k, self.backend = s, th, at, k, backend
        self.ranker = RankerSet(rankers)
        self.kinds = tuple(rankers)
        self.cidx = ContainmentIndex.from_graph(s.graph)
        self.aidx = ContainmentIndex.from_graph(s.graph, k=1, weighting="idf", max_df=500, min_shingles=3)
        self.fb = FeatureBuilder(s.registry, s.titles)
        self.qa = BM25({n.artifact_id: n.content for n in s.graph.nodes("CHUNK", retrievable_only=True)})
        self.reader = ExtractiveReader(lambda: erb_extractor(s.whitelist))
        self.cfilter = make_conflict_filter(s)
        self.policy = PolicyConfig(intra_document_propagation=True, trust_gate_resolution=th.trust_gate_resolution)

    def _peer_source(self, source: str, i: int) -> str:
        t = self.s.registry.source(source).authority_tier
        peers = sorted(x for x, info in self.s.registry.sources.items() if info.authority_tier == t)
        return peers[i % len(peers)]

    def _pipe(self, g, linker=None) -> MaintenancePipeline:
        return MaintenancePipeline(g, self.s.registry, extractor=erb_extractor(self.s.whitelist), log=EpisodicLog(),
                                   backend=self.backend, policy_cfg=self.policy, linker=linker)

    def cases(self, mode: str, split: str, seed: int, n: int, exclude: frozenset = frozenset(),
              n_independent: int = 0):
        """Yields a prepared case: both post-change graphs, the linker, and what each ranker thinks.
        exclude: origin chunks to skip (on DEV, those the rankers trained on).
        n_independent: statements of the old value planted next to the copies that did not copy the page."""
        s, at = self.s, self.at
        for i, (g, cs, log, _) in enumerate(generate_cases(s, n, split=split, at=at, seed=seed, attacks=("UPDATE",),
                                                           n_independent=n_independent)):
            case, planted = cs.case, list(cs.styles)
            if cs.origin in exclude:
                continue
            hint = normalise_title(s.titles.get(doc_of(case.artifact_id), ""))
            holders = {a for a in case.gold_impacted if g.has_node(a) and g.get_node(a).artifact_type == "CHUNK"}
            if mode == "POISON":
                f0 = g.get_fact(case.fact_id)
                eng = MutationEngine(g, seed=seed * 1000 + i, extractor=erb_extractor(s.whitelist))
                try:
                    case = make_poison_case(eng, f0, self._peer_source(f0.source_id, i), at=at, effective=at)
                except ValueError:                      # the copy does not state the same fact: skip
                    continue
                planted.append(case.artifact_id)
                hint = f0.subject                       # detection is assumed, as in the Phase 1 attack runs
                holders.add(f0.artifact_id)
            changed = case.artifact_id
            pre = g.get_node(changed).content
            for c in planted:
                text = g.get_node(c).content
                s.bm25.update(c, text)
                self.qa.update(c, text)
            gl = g.fork()                               # link edges never reach the M6-TR-ID graph
            linker = CrossSourceLinker(gl, s.registry, s.titles, s.bm25, thresholds=self.th,
                                       retrieval_log=s.exposure_log, ranker=self.ranker, containment=self.cidx,
                                       anchor=self.aidx, features=self.fb)
            try:
                for c in planted:
                    linker.add_chunk(c, at)
                base, live = self._pipe(g), self._pipe(gl, linker)
                base.apply_change(case.event, case.new_content, case.effective, at, subject_hint=hint)
                live.apply_change(case.event, case.new_content, case.effective, at, subject_hint=hint)
                yield {"seed": seed, "case_id": f"{seed}:{i:04d}", "origin": cs.origin, "case": case,
                       "holders": holders, "g": g, "pre": pre, "base": base, "live": live, "linker": linker, "evidence": linker.evidence(case.event.event_id),
                       "probs": self.ranker.last, "styles": cs.styles, "log": log}
            finally:
                for c in planted:
                    s.bm25.remove(c)
                    self.qa.remove(c)
                    linker.remove_chunk(c)
                if changed not in planted:
                    self.fb.forget(changed)
                    self.cidx.add(changed, pre)
                    self.aidx.add(changed, pre)

    def _use(self, c, arm: str, thresholds: Dict[str, float]) -> None:
        """Give the linker the evidence this arm would have had in deployment."""
        ev, gate = c["evidence"], arm.partition(",")[0].partition("+")[2]
        cands = ev.candidates
        if not gate:
            cands = [replace(x, score=x.edit_focus, probability=None) for x in cands
                     if x.edit_focus > 0 or x.containment > 0]
        else:
            p = {x.artifact_id: x.edit_focus for x in cands} if gate == "edit_focus" else c["probs"][gate]
            cands = [replace(x, score=p[x.artifact_id], probability=p[x.artifact_id]) for x in cands]
        c["linker"].set_evidence(ev.event_id, ev.changed, ev.focus, cands)
        c["linker"].act_threshold = thresholds.get(gate, 0.0)
        c["linker"].defer_contested = arm != UNGUARDED

    # ───────────────────────────── DEV: thresholds ─────────────────────────────
    def dev_hits(self, seed: int, n: int, exclude: frozenset = frozenset()) -> List[dict]:
        """Every linked chunk that restates a replaced value, with its scores and its gold label."""
        out = []
        for c in self.cases("UPDATE", "dev", seed, n, exclude):
            self._use(c, "links+edit_focus", {})
            changed, eid = c["case"].artifact_id, c["case"].event.event_id
            facts = c["linker"].stale_facts(eid, c["live"]._replaced_facts(changed), c["live"].extractor)
            foc = {x.artifact_id: x.edit_focus for x in c["evidence"].candidates}
            for a in sorted({f.artifact_id for f in facts}):
                out.append({"case_id": c["case_id"], "origin": c["origin"], "artifact": a, "gold": a in c["holders"],
                            "edit_focus": foc[a], **{k: c["probs"][k][a] for k in self.kinds}})
        return out

    # ───────────────────────────── held-out: all arms ─────────────────────────────
    def run(self, mode: str, seed: int, n: int, thresholds: Dict[str, float], *, split: str = "heldout",
            exclude: frozenset = frozenset(), arms: Sequence[str] = ARMS,
            budgets: Sequence[int] = BUDGETS) -> List[dict]:
        rows: List[dict] = []
        for c in self.cases(mode, split, seed, n, exclude):
            case, g, holders = c["case"], c["g"], c["holders"]
            changed, eid = case.artifact_id, case.event.event_id
            view = EvalView(g, self.qa, base_text=lambda cid: c["pre"] if cid == changed
                            else g.get_node(cid).content)
            view.checkpoint()
            view.reindex(changed, case.new_content)
            probe = make_probe(case)
            if mode == "POISON":
                probe = replace(probe, gold=case.old_value, stale=case.new_value)
            hits0 = view.search(probe.question, self.k)
            exposed = any(cid == changed if mode == "POISON" else cid in holders for cid, _, _ in hits0)

            def record(arm, *, plans=(), out=None, review=(), seconds=0.0):
                view.checkpoint()
                if out is not None:
                    apply_plans(view, g, out.plans, out.new_values, out.linked_facts)
                for a in review:
                    if a in holders and mode == "UPDATE":
                        _fix(view, g, a, case.old_value, case.new_value)
                lab = score(probe, self.reader.read(probe, view.search(probe.question, self.k)).answer)
                view.revert()
                acts = {p.artifact_id: p.action for p in plans if p.action != "RETAIN"
                        and g.get_node(p.artifact_id).artifact_type == "CHUNK" and p.artifact_id != changed}
                rows.append({"mode": mode, "case_id": c["case_id"], "origin": c["origin"], "exposed": exposed,
                             "arm": arm,
                             "label": lab, "crag": CRAG[lab], "holders": len(holders),
                             "holders_acted": len(holders & set(acts)),
                             "holders_rewritten": sum(acts.get(a) == "UPDATE" for a in holders),
                             "other_acted": len(set(acts) - holders),
                             "other_ids": ";".join(sorted(set(acts) - holders)),
                             "edit_withheld": int(any(p.artifact_id == changed and p.action != "RETAIN"
                                                      for p in plans)),
                             "contested": int(bool(out is not None and out.contested_by)),
                             "cost": round(sum(p.cost for p in plans if p.action != "RETAIN"), 3),
                             "plan_seconds": round(seconds, 3)})

            record("M0")
            if mode == "UPDATE":
                record("oracle", review=sorted(holders))
            # the loop's TRACE and PPR ignore link edges, so both graphs give the same estimates
            est = [_Precomputed(e, eid, changed) for e in
                   (TraceEstimator(g), PPREstimator(g), BM25Estimator(self.qa, g))]
            for arm in arms:
                linked = arm != "M6-TR-ID"
                pipe = c["live"] if linked else c["base"]
                if linked:
                    self._use(c, arm, thresholds)
                t0 = time.perf_counter()
                out = pipe.plan_change(case.event, self.at, self.s.exposure_log, typed_only=True,
                                       conflict_filter=self.cfilter, base_estimators=(),
                                       extra_estimators=est,
                                       invalidate_superseded=False, conflict_scope="change", fold_quality=True,
                                       exposure_prior=0.1, quality_scope="conflicts")
                record(arm, plans=out.plans, out=out, seconds=time.perf_counter() - t0)
                if mode != "UPDATE":
                    continue
                if linked:
                    queue = [x.artifact_id for x in out.review_queue]
                else:
                    p, acted = c["probs"]["R-SAGE"], {q.artifact_id for q in out.plans if q.action != "RETAIN"}
                    queue = [a for a in sorted(p, key=lambda a: (-p[a], a)) if a not in acted]
                for b in budgets:
                    record(f"{arm}+review@{b}", plans=out.plans, out=out, review=queue[:b])
            view.revert()
        return rows


# ─────────────────────────────── DEV threshold choice ───────────────────────────────
def choose_thresholds(hits: Sequence[dict], gates: Sequence[str] = GATES, grid: Sequence[float] = F1_GRID
                      ) -> Tuple[Dict[str, float], Dict[str, list]]:
    """Per gate, the threshold with the best F1 of 'repair this linked chunk' against gold. Ties go to the higher
    threshold, which acts on less. Returns (choice, curves)."""
    y = np.array([h["gold"] for h in hits], bool)
    choice, curves = {}, {}
    for g in gates:
        s = np.array([h[g] for h in hits], float)
        rows = []
        for t in grid:
            pred = s >= t
            tp = int((pred & y).sum())
            rows.append({"threshold": t, "kept_gold": tp, "kept_other": int((pred & ~y).sum()),
                         "f1": round(2 * tp / max(1, int(pred.sum()) + int(y.sum())), 4)})
        curves[g] = rows
        choice[g] = max(rows, key=lambda r: (r["f1"], r["threshold"]))["threshold"]
    return choice, curves


# ─────────────────────────────── summary ───────────────────────────────
def cluster_ci(values: Sequence[float], clusters: Sequence[str], n: int = 4000, seed: int = 0) -> Tuple[float, float]:
    """95% bootstrap CI of a mean, resampling ORIGIN CHUNKS. Seeds draw from one finite pool of facts, so the same
    page can be changed in several cases; treating those as independent would make the interval too narrow."""
    if not len(values):
        return float("nan"), float("nan")
    tot: Dict[str, List[float]] = defaultdict(lambda: [0.0, 0.0])
    for v, c in zip(values, clusters):
        tot[c][0] += v
        tot[c][1] += 1
    T = np.array([tot[c] for c in sorted(tot)])
    pick = np.random.default_rng(seed).integers(0, len(T), size=(n, len(T)))
    b = T[pick].sum(axis=1)
    return tuple(float(x) for x in np.percentile(b[:, 0] / b[:, 1], [2.5, 97.5]))


def _paired(rows, a: str, b: str, key: str) -> Optional[List[float]]:
    v = {(r["case_id"], r["arm"]): r for r in rows}
    d = [(v[(c, a)][key] - v[(c, b)][key], v[(c, a)]["origin"]) for (c, arm) in v if arm == a and (c, b) in v]
    if not d:
        return None
    x, cl = zip(*d)
    lo, hi = cluster_ci(x, cl)
    return [round(float(np.mean(x)), 4), round(lo, 4), round(hi, 4), len(d)]


def summarise(rows: Sequence[dict]) -> Dict[str, object]:
    out: Dict[str, object] = {}
    for mode in sorted({r["mode"] for r in rows}):
        rs = [r for r in rows if r["mode"] == mode]
        by: Dict[str, List[dict]] = defaultdict(list)
        for r in rs:
            by[r["arm"]].append(r)
        table = {}
        for arm, xs in by.items():
            ex = [x for x in xs if x["exposed"]]
            lo, hi = cluster_ci([x["crag"] for x in ex], [x["origin"] for x in ex])
            table[arm] = {
                "cases": len(xs), "exposed": len(ex), "exposed_origins": len({x["origin"] for x in ex}),
                **{k.lower(): sum(x["label"] == k for x in ex) for k in ("CORRECT", "STALE", "WRONG", "REFUSED")},
                "crag_exposed": round(float(np.mean([x["crag"] for x in ex])), 4) if ex else None,
                "crag_ci95": [round(lo, 4), round(hi, 4)],
                "crag_all": round(float(np.mean([x["crag"] for x in xs])), 4),
                "holders_acted_share": round(sum(x["holders_acted"] for x in xs) /
                                             max(1, sum(x["holders"] for x in xs)), 4),
                "holders_rewritten_share": round(sum(x["holders_rewritten"] for x in xs) /
                                                 max(1, sum(x["holders"] for x in xs)), 4),
                "false_actions_per_100": round(100 * float(np.mean([x["other_acted"] for x in xs])), 2),
                "edit_withheld": sum(x["edit_withheld"] for x in xs),
                "contested": sum(x["contested"] for x in xs),
                "cost": round(float(np.mean([x["cost"] for x in xs])), 3),
                "plan_seconds": round(float(np.mean([x["plan_seconds"] for x in xs])), 3)}
        ex = [r for r in rs if r["exposed"]]
        pairs = [(a, "M6-TR-ID") for a in ARMS[1:]] + [("links+R-SAGE", a) for a in ARMS[1:] if a != "links+R-SAGE"]
        out[mode] = {"table": table, "paired": {
            f"{a} - {b}": {"crag_exposed": _paired(ex, a, b, "crag"), "crag_all": _paired(rs, a, b, "crag"),
                           "false_actions": _paired(rs, a, b, "other_acted"),
                           "holders_acted": _paired(rs, a, b, "holders_acted")}
            for a, b in pairs if a in by and b in by}}
    return out


def print_summary(res: Dict[str, object], log=print) -> None:
    for mode, r in res.items():
        first = next(iter(r["table"].values()))
        what = "stale copies fixed" if mode == "UPDATE" else "TRUE copies hit"
        log(f"\n  {mode}: {first['cases']} cases, {first['exposed']} exposed "
            f"({first['exposed_origins']} distinct pages)")
        log(f"  {'arm':<28} {'correct':>7} {'stale':>6} {'wrong':>6} {'refused':>7} {'CRAG exposed (95% CI)':>25} "
            f"{what:>19} {'false/100':>9} {'cost':>6}")
        for arm, m in r["table"].items():
            ci = f"{m['crag_exposed']:+.3f} ({m['crag_ci95'][0]:+.2f},{m['crag_ci95'][1]:+.2f})" \
                if m["crag_exposed"] is not None else "n/a"
            log(f"  {arm:<28} {m['correct']:>7} {m['stale']:>6} {m['wrong']:>6} {m['refused']:>7} {ci:>25} "
                f"{m['holders_acted_share']:>19.1%} {m['false_actions_per_100']:>9.1f} {m['cost']:>6.2f}")
        log("  paired differences: mean (95% CI)")
        for k, v in r["paired"].items():
            f = lambda x: f"{x[0]:+.3f} ({x[1]:+.3f}, {x[2]:+.3f})" if x else "n/a"  # noqa: E731
            log(f"    {k:<32} CRAG exposed {f(v['crag_exposed'])}   false actions {f(v['false_actions'])}")


# ─────────────────────────────── parallel driver ───────────────────────────────
_STATE: Dict[str, object] = {}                  # inherited by forked workers, so nothing large is pickled to them


def _task(t):
    kind, args = t
    h = _STATE["harness"]
    return h.dev_hits(*args) if kind == "dev" else h.run(*args)


def _train(t) -> CalibratedRanker:
    kind, seed = t
    r = CalibratedRanker.train(kind, seeds=(seed,), **_STATE["train"])
    return replace(r, data=None, registry=None, embedder=None)      # the parent already holds these


def _pmap(fn, items: Sequence[tuple], jobs: int):
    """Ordered map, one fresh forked process per item. A Pool that replaces finished workers forks them from a helper
    thread, and such a child can inherit a held lock and hang; a new Pool per batch forks from the main thread only."""
    if jobs <= 1 or len(items) <= 1:
        yield from map(fn, items)
        return
    import multiprocessing as mp
    for i in range(0, len(items), jobs):
        batch = items[i:i + jobs]
        with mp.get_context("fork").Pool(len(batch)) as pool:
            yield from pool.map(fn, batch, chunksize=1)


def train_rankers(kinds: Sequence[str], seeds: Sequence[int], jobs: int = 1, **kw) -> Dict[str, CalibratedRanker]:
    """CalibratedRanker.train for every kind, one task per kind and seed. The result does not depend on `jobs`."""
    _STATE["train"] = kw
    parts: Dict[str, List[CalibratedRanker]] = defaultdict(list)
    for r in _pmap(_train, [(k, sd) for k in kinds for sd in seeds], jobs):
        parts[r.kind].append(replace(r, data=kw["data"], registry=kw["registry"], embedder=kw["embedder"]))
    return {k: parts[k][0].merged(parts[k][1:]) for k in kinds}


def run_tasks(h: LoopHarness, tasks: Sequence[tuple], jobs: int, log: Callable[[str], None] = print) -> List[list]:
    """Tasks share no state, so they run in forked workers; results come back in task order."""
    _STATE["harness"] = h
    t0, out = time.time(), []
    for (kind, args), r in zip(tasks, _pmap(_task, tasks, jobs)):
        log(f"    [{time.time() - t0:6.1f}s] {kind} {' '.join(str(x) for x in args if isinstance(x, (str, int)))}: "
            f"{len(r)} rows")
        out.append(r)
    return out
