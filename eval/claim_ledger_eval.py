"""
eval/claim_ledger_eval.py — does the claim ledger count sources correctly, and does that stop a wrong edit to the most
trusted page from spreading? (Phase 2, P2-7)

A. COUNTING. ADVERSARIAL cross-source cases: the page's value has k copies plus 0-2 INDEPENDENT statements; a wrong value
   has one post and enough re-posts to outnumber them. Every statement is read with the page's subject (detection is
   assumed), so only the lineage differs between the systems:
     none      each document is one source          links     CONTAINS / DUPLICATES edges of the store
     merge-all each value is one source             wording   the inferred lineage the ledger uses
     recorded  the benchmark's edit records (upper bound)
   Reported: pairwise precision / recall of "these two statements share an origin", how often the number of sources is
   exactly right, and which value has more sources.

B. THE LOOP. One edit to an authoritative page, k copies and 0-2 independent statements of the old value, and the full
   automatic loop (links + R-SAGE) with different ledgers. The store cannot show whether the edit is right, so each run
   is scored in BOTH worlds:
     update    the edit is right: the copies are stale, acting on them is the job
     mistake   the edit is wrong: the copies are right, acting on them is the damage
   The plans are the same in both worlds by construction. A rule therefore helps only to the extent that mistakes meet
   independent statements more often than updates do; the tables give both sides so that this trade is visible.
   Two controls count without lineage: "count artifacts" counts every document that states the value, "count named"
   only those that name the object.

The wording threshold is learned on DEV documents; HELDOUT uses unseen documents, copy styles and sentence templates.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from contracts.models import Fact
from eval.cross_source_eval import generate_cases
from eval.linked_loop_eval import LoopHarness, cluster_ci
from eval.maintenance_eval import apply_plans, same_value
from eval.probes import CRAG, make_probe, score
from p2_estimation.containment import link_new_chunk
from p2_estimation.erb_lexicon import erb_extractor
from p3_optimization.claim_ledger import (ClaimLedger, LinkLineage, NoLineage, RecordedLineage, WordingLineage)
from serving.view import EvalView

LEVELS = (0, 1, 2)
GRID = tuple(round(0.05 * i, 2) for i in range(4, 20))


class _MergeAll:
    name = "merge-all"

    def same_origin(self, a: Fact, b: Fact) -> bool:
        return True


def read_statement(g, cid: str, extractor, like: Fact, value: str) -> Optional[Fact]:
    """The chunk's statement of `value` for the object of `like`, read with its subject as the hint."""
    n = g.get_node(cid)
    return next((f for f in extractor.extract(n.content, artifact_id=cid, source_id=n.source_id, domain=n.domain,
                                              t_created=n.t_created, subject_hint=like.subject)
                 if f.attribute == like.attribute and same_value(f.value, value)), None)


# ─────────────────────────────── A. counting ───────────────────────────────
def counting_cases(s, cidx, split: str, seed: int, n: int, n_independent: int, *, at: datetime,
                   containment_edge: float = 0.6) -> List[dict]:
    """Per case: the statements of both values, the recorded origin of each, and the raw pair evidence."""
    ex, out = erb_extractor(s.whitelist), []
    for g, cs, log, _ in generate_cases(s, n, split=split, at=at, seed=seed, attacks=("ADVERSARIAL",),
                                        n_independent=n_independent):
        page = g.get_fact(cs.case.fact_id)
        planted = list(cs.styles)
        try:
            for c in planted:
                link_new_chunk(g, cidx, c, threshold=containment_edge, at=at)
        finally:
            for c in planted:
                cidx.remove(c)
        wording, links, row = WordingLineage(g), LinkLineage(g), {"origin": cs.origin, "n_independent": n_independent}
        for side, value, ids in (("truth", cs.case.old_value, [c for c in planted if c not in cs.wrong]),
                                 ("wrong", cs.case.new_value, list(cs.wrong))):
            facts = [f for c in ids if (f := read_statement(g, c, ex, page, value)) is not None]
            facts = ([page] if side == "truth" else []) + facts
            row[side] = {"ids": [f.artifact_id for f in facts], "unread": len(ids) + (side == "truth") - len(facts),
                         "root": [log.origin_of(f.artifact_id) for f in facts],
                         "pairs": [(i, j, wording.score(a, b), links.same_origin(a, b))
                                   for i, a in enumerate(facts) for j, b in enumerate(facts) if i < j]}
        out.append(row)
    return out


def _count(n: int, pairs) -> int:
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x
    for i, j in pairs:
        parent[find(i)] = find(j)
    return len({find(i) for i in range(n)})


def score_counting(rows: Sequence[dict], threshold: float) -> Dict[str, Dict[str, float]]:
    systems = {"none": lambda sd, i, j, w, l: False, "merge-all": lambda sd, i, j, w, l: True,
               "links": lambda sd, i, j, w, l: l, "wording": lambda sd, i, j, w, l: w >= threshold,
               "recorded": lambda sd, i, j, w, l: sd["root"][i] == sd["root"][j]}
    out = {}
    for name, same in systems.items():
        tp = fp = fn = exact = right = wrong = 0
        for r in rows:
            n = {}
            ok = True
            for side in ("truth", "wrong"):
                sd = r[side]
                pred = [(i, j) for i, j, w, l in sd["pairs"] if same(sd, i, j, w, l)]
                gold = {(i, j) for i, j, *_ in sd["pairs"] if sd["root"][i] == sd["root"][j]}
                tp += len(gold & set(pred))
                fp += len(set(pred) - gold)
                fn += len(gold - set(pred))
                n[side] = _count(len(sd["ids"]), pred)
                ok &= n[side] == len(set(sd["root"]))
            exact += ok
            right += n["truth"] > n["wrong"]
            wrong += n["truth"] < n["wrong"]
        k = max(1, len(rows))
        out[name] = {"precision": round(tp / max(1, tp + fp), 4), "recall": round(tp / max(1, tp + fn), 4),
                     "f1": round(2 * tp / max(1, 2 * tp + fp + fn), 4), "count_exact": round(exact / k, 4),
                     "truth_ahead": round(right / k, 4), "tie": round(1 - (right + wrong) / k, 4),
                     "wrong_ahead": round(wrong / k, 4), "cases": len(rows)}
    return out


def learn_threshold(rows: Sequence[dict], grid: Sequence[float] = GRID) -> Tuple[float, List[dict]]:
    """Best pairwise F1 on DEV; ties go to the higher threshold, which merges less."""
    curve = [{"threshold": t, **{k: v for k, v in score_counting(rows, t)["wording"].items()
                                 if k in ("precision", "recall", "f1", "count_exact")}} for t in grid]
    return max(curve, key=lambda r: (r["f1"], r["threshold"]))["threshold"], curve


# ─────────────────────────────── B. the loop ───────────────────────────────
ARMS = ("M6-TR-ID", "links+R-SAGE", "+ count artifacts", "+ count named", "+ ledger (links)", "+ ledger (wording)",
        "+ ledger (wording), 2 sources", "+ ledger (recorded)")


def _ledger(arm: str, g, registry, log, wording: float) -> Optional[ClaimLedger]:
    if arm.startswith("+ ledger (wording)"):
        lineage = WordingLineage(g, wording)
    else:
        lineage = {"+ count artifacts": NoLineage(), "+ count named": NoLineage(), "+ ledger (links)": LinkLineage(g),
                   "+ ledger (recorded)": RecordedLineage(log)}.get(arm)
    if lineage is None:
        return None
    return ClaimLedger(g, lineage, registry=registry, min_independent=2 if arm.endswith("2 sources") else 1,
                       require_name=arm != "+ count artifacts")


def run_loop(h: LoopHarness, split: str, seed: int, n: int, n_independent: int, *, act: float, wording: float,
             exclude: frozenset = frozenset(), arms: Sequence[str] = ARMS) -> List[dict]:
    from eval.linked_loop_eval import _Precomputed
    from p3_optimization.impact import PPREstimator, TraceEstimator
    from serving.bm25 import BM25Estimator
    rows: List[dict] = []
    for c in h.cases("UPDATE", split, seed, n, exclude, n_independent):
        case, g = c["case"], c["g"]
        changed, eid = case.artifact_id, case.event.event_id
        indep = {a for a, st in c["styles"].items() if st == "INDEPENDENT"}
        copies = set(c["styles"]) - indep
        view = EvalView(g, h.qa, base_text=lambda cid: c["pre"] if cid == changed else g.get_node(cid).content)
        view.checkpoint()
        view.reindex(changed, case.new_content)
        update = make_probe(case)
        mistake = replace(update, gold=case.old_value, stale=case.new_value)
        hits = {cid for cid, _, _ in view.search(update.question, h.k)}
        exposed = {"update": bool(hits & c["holders"]), "mistake": changed in hits}
        est = [_Precomputed(e, eid, changed) for e in (TraceEstimator(g), PPREstimator(g), BM25Estimator(h.qa, g))]
        h._use(c, "links+R-SAGE", {"R-SAGE": act})
        for arm in ("M0",) + tuple(arms):
            out = None
            if arm != "M0":
                pipe = c["base"] if arm == "M6-TR-ID" else c["live"]
                pipe.ledger = _ledger(arm, pipe.g, h.s.registry, c["log"], wording)
                out = pipe.plan_change(case.event, h.at, h.s.exposure_log, typed_only=True, conflict_filter=h.cfilter,
                                       base_estimators=(), extra_estimators=est, invalidate_superseded=False,
                                       conflict_scope="change", fold_quality=True, exposure_prior=0.1,
                                       quality_scope="conflicts")
                pipe.ledger = None
            view.checkpoint()
            if out is not None:
                apply_plans(view, g, out.plans, out.new_values, out.linked_facts)
            answer = h.reader.read(update, view.search(update.question, h.k)).answer
            view.revert()
            acted = set() if out is None else {p.artifact_id for p in out.plans if p.action != "RETAIN"
                                               and g.get_node(p.artifact_id).artifact_type == "CHUNK"} - {changed}
            row = {"split": split, "case_id": c["case_id"], "origin": c["origin"], "n_independent": n_independent, "arm": arm,
                   "copies": len(copies), "copies_acted": len(copies & acted),
                   "independents_acted": len(indep & acted), "other_acted": len(acted - c["holders"]),
                   "held": int(bool(out is not None and out.contested_by)),
                   "held_by_ledger": int(bool(out is not None and out.disputes)),
                   "against": len({a for d in out.disputes for a in d.against}) if out is not None else 0}
            for world, probe in (("update", update), ("mistake", mistake)):
                lab = score(probe, answer)
                row.update({f"{world}_label": lab, f"{world}_crag": CRAG[lab], f"{world}_exposed": int(exposed[world])})
            rows.append(row)
        view.revert()
    return rows


def summarise_loop(rows: Sequence[dict], reference: str = "links+R-SAGE") -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for lv in sorted({r["n_independent"] for r in rows}):
        by: Dict[str, List[dict]] = defaultdict(list)
        for r in rows:
            if r["n_independent"] == lv:
                by[r["arm"]].append(r)
        table = {}
        for arm, xs in by.items():
            ref = {r["case_id"]: r for r in by.get(reference, [])}
            m = {"cases": len(xs), "pages": len({x["origin"] for x in xs}),
                 "held": round(float(np.mean([x["held"] for x in xs])), 4),
                 "held_by_ledger": round(float(np.mean([x["held_by_ledger"] for x in xs])), 4),
                 "copies_acted_share": round(sum(x["copies_acted"] for x in xs) / max(1, sum(x["copies"] for x in xs)), 4),
                 "independents_acted_share": round(sum(x["independents_acted"] for x in xs) / (lv * len(xs)), 4)
                 if lv else None}
            if ref:
                d = [x["copies_acted"] / max(1, x["copies"]) - ref[x["case_id"]]["copies_acted"] / max(1, x["copies"])
                     for x in xs]
                lo, hi = cluster_ci(d, [x["origin"] for x in xs])
                m["copies_acted_minus_reference"] = [round(float(np.mean(d)), 4), round(lo, 4), round(hi, 4)]
            for w in ("update", "mistake"):
                e = [x for x in xs if x[f"{w}_exposed"]]
                m[w] = {"exposed": len(e), "crag_exposed": None, "crag_all": round(float(np.mean([x[f"{w}_crag"] for x in xs])), 4)}
                if e:
                    lo, hi = cluster_ci([x[f"{w}_crag"] for x in e], [x["origin"] for x in e])
                    m[w].update(crag_exposed=round(float(np.mean([x[f"{w}_crag"] for x in e])), 4),
                                crag_ci95=[round(lo, 4), round(hi, 4)],
                                **{k.lower(): sum(x[f"{w}_label"] == k for x in e)
                                   for k in ("CORRECT", "STALE", "WRONG", "REFUSED")})
            table[arm] = m
        out[str(lv)] = table
    return out


def print_counting(name: str, table: Dict[str, Dict[str, float]], log=print) -> None:
    log(f"\n  {name}: {next(iter(table.values()))['cases']} cases")
    log(f"  {'lineage':<11} {'pair P':>7} {'pair R':>7} {'F1':>6} {'count exact':>12} {'truth ahead':>12} {'tie':>6} {'wrong ahead':>12}")
    for k, m in table.items():
        log(f"  {k:<11} {m['precision']:>7.3f} {m['recall']:>7.3f} {m['f1']:>6.3f} {m['count_exact']:>12.1%} "
            f"{m['truth_ahead']:>12.1%} {m['tie']:>6.1%} {m['wrong_ahead']:>12.1%}")


def print_loop(res: Dict[str, dict], log=print) -> None:
    for lv, table in res.items():
        first = next(iter(table.values()))
        log(f"\n  {lv} independent statement(s) of the old value: {first['cases']} cases, {first['pages']} pages")
        log(f"  {'arm':<30} {'held':>6} {'by ledger':>9} {'copies acted on':>15} {'indep. acted on':>15} "
            f"{'CRAG if update':>20} {'CRAG if mistake':>20}")
        for arm, m in table.items():
            f = lambda w: (f"{m[w]['crag_exposed']:+.3f} (n={m[w]['exposed']})"  # noqa: E731
                           if m[w]["crag_exposed"] is not None else "n/a")
            ind = f"{m['independents_acted_share']:.1%}" if m["independents_acted_share"] is not None else "-"
            log(f"  {arm:<30} {m['held']:>6.1%} {m['held_by_ledger']:>9.1%} {m['copies_acted_share']:>15.1%} {ind:>15} "
                f"{f('update'):>20} {f('mistake'):>20}")
