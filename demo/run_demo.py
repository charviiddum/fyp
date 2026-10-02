"""
Run:  python -m demo.run_demo            (from the kgevo/ directory)

Prints, in order:
  1. Bootstrap debt audit (N2)                — finds the pre-existing IT conflict
  2. Truth discovery: plain CRH vs copy/time-aware CRH on the $500→$750 change
  3. Resolutions + directives (N1, N4)
  4. Optimised plan vs threshold baseline (M6 vs M5), expected quality per domain
  5. Execution with WAL, point-in-time audit (N5), and rollback
"""
from __future__ import annotations

from p1_data.executor import Executor
from p1_data.memory import EpisodicLog
from p1_data.source_registry import Registry
from p3_optimization.optimizer import plan_quality, threshold_plan
from p3_optimization.pipeline import MaintenancePipeline
from p3_optimization.truth_discovery import estimate_reliability
from demo import scenario as S


def hr(t: str) -> None:
    print(f"\n{'─' * 8} {t} {'─' * max(4, 70 - len(t))}")


def main() -> None:
    reg = Registry.load()
    g = S.build_graph()
    log = EpisodicLog()
    pipe = MaintenancePipeline(g, reg, log=log)
    n = pipe.extract_all(S.t_valid_map())
    hr("1. Bootstrap consistency audit (runs once at t0)")
    print(f"facts extracted: {n}")
    audit = pipe.audit(S.T0, S.RETRIEVAL_LOG)
    for c in audit.backlog:
        print(f"  {c.kind:17s} {c.artifact_a} ↔ {c.artifact_b}  exposure={audit.exposure[c.conflict_id]:.2f}")
    print(f"  KII(t0) = {audit.kii:.3f}   ← debt no change event would ever surface")

    hr("2. Change: chunk_exp_02  $500 → $750  (effective 2026-03-01)")
    out = pipe.handle_change(S.CHANGE, S.NEW_POLICY_TEXT, S.CHANGE_EFFECTIVE, S.NOW, S.RETRIEVAL_LOG)
    facts = g.all_facts()
    plain = estimate_reliability(facts, graph=g, prior=reg.reliability_prior(), copy_aware=False)
    key = ("expense_line_item", "approval_threshold")
    print(f"  plain CRH       truth={plain.truths.get(key)!s:10s} reliability={_fmt(plain.reliability)}")
    print(f"  copy-aware CRH  truth={out.crh.truths.get(key)!s:10s} reliability={_fmt(out.crh.reliability)}")
    print("  → plain CRH lets stale copies outvote the updated system of record.")

    hr("3. Resolutions (constraints handed to the optimiser)")
    for r, d in zip(out.resolutions, out.directives):
        print(f"  {d.policy:13s} margin={r.margin:.3f} trust={r.rationale.get('update_trust', 0):.2f} "
              f"loser={d.loser_artifact or '-'} forbid_update={list(d.forbid_update)}")

    hr(f"4. Plan  [{out.report.status} via {out.report.backend}, relaxations={list(out.report.relaxations)}]")
    base = threshold_plan(out.optimizer_input)
    bmap = {p.artifact_id: p.action for p in base}
    print(f"  {'artifact':18s} {'impact':>6s}  {'M6 optimised':13s} {'M5 threshold':13s}")
    imp = {a.artifact_id: a.impact for a in out.optimizer_input.artifacts}
    for p in out.plans:
        if p.action != "RETAIN" or bmap[p.artifact_id] != "RETAIN":
            print(f"  {p.artifact_id:18s} {imp[p.artifact_id]:6.2f}  {p.action:13s} {bmap[p.artifact_id]:13s}")
    print(f"  cost: M6={out.report.total_cost:.2f}  M5={sum(p.cost for p in base):.2f}")
    print(f"  quality: M6={_fmt(plan_quality(out.optimizer_input, out.plans))}")
    print(f"           M5={_fmt(plan_quality(out.optimizer_input, base))}")
    print(f"  tau     : {_fmt(dict(out.optimizer_input.tau))}")
    print(f"  unresolved exposure after M6: {out.report.unresolved_exposure:.2f}")

    hr("5. Execute (WAL) → point-in-time audit → rollback")
    ex = Executor(g, log, extractor=pipe.extractor)
    journal = ex.apply(S.CHANGE.event_id, out.plans, S.NOW, out.new_values)
    for j in journal:
        print(f"  applied {j['action']:10s} {j['artifact']}")
    print(f"  FAQ now: {g.get_node('chunk_faq_17').content!r}")
    before = g.snapshot(S.CHANGE_EFFECTIVE.replace(day=1, month=2)).node("chunk_faq_17")
    print(f"  FAQ as of 2026-02-01: {before.content!r}")
    print(f"  slack retrievable: {g.get_node('chunk_slack_88').retrievable}")
    audit2 = pipe.audit(S.NOW, S.RETRIEVAL_LOG)
    print(f"  KII after maintenance = {audit2.kii:.3f}  (open conflicts: {len(audit2.conflicts)})")
    n_rb = ex.rollback(S.CHANGE.event_id, S.NOW)
    print(f"  rollback restored {n_rb} actions; FAQ: {g.get_node('chunk_faq_17').content!r}")
    print(f"  KII after rollback = {pipe.audit(S.NOW, S.RETRIEVAL_LOG).kii:.3f}  (conflicts visible again)")
    print(f"\n  precedent hit rate: {pipe.prec.hit_rate:.0%}; episodic records: {len(log.records())}")


def _fmt(d) -> str:
    return "{" + ", ".join(f"{k}: {v:.2f}" if isinstance(v, float) else f"{k}: {v}" for k, v in sorted(d.items())) + "}"


if __name__ == "__main__":
    main()
