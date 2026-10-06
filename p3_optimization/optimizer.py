"""
p3_optimization/optimizer.py — cost–quality–consistency maintenance optimiser (handoff §3, §7 L7).

Owner: P3.

    minimise   Σ cost(a,k)·x[a,k]  +  λ Σ_c exposure(c)·s_c
    s.t. (1)   Σ_k x[a,k] = 1                                         one action per artifact
         (2)   Σ_{a∈Q_d} w_a·q(a,k)·x[a,k] ≥ τ_d·Σ_{a∈Q_d} w_a     per domain, q = expected_quality
         (3)   Σ_{k∈R} x[target(c),k] + s_c ≥ 1 ;  Σ_{c∈C_d} e_c·s_c ≤ (1−γ_d)·Σ e_c
         (4)   x[a,UPDATE] = 0  if gate blocks | no known target value | directive forbids
               x[a,RETAIN] = 0  if directive forbids (high-margin loser)
         (5)   x[emb,RE_EMBED]+x[emb,REBUILD] ≥ x[chk,UPDATE]+x[chk,REBUILD]   (re-embed after rewrite)
               x[emb,INVALIDATE] ≥ x[chk,INVALIDATE]                          (NEW: no orphan vectors)
         (6)   Σ cost·x ≤ B  (optional)

Changes vs. the handoff draft (docs/VALIDITY_REVIEW.md §B2, §B3):
  * q(a,k) = (1−p_a)·keep(k) + p_a·eff(type,k). The draft used eff[a,k] with
    RETAIN = 0 for all artifacts, which forces work on unimpacted artifacts.
  * Closure (5b) added: invalidating a chunk while its vector stays live
    re-surfaces the suppressed text through similarity search.
  * UPDATE requires a known target value; with no winner there is nothing to write.
  * A conflict is resolved by acting on its LOSER when known; acting on the
    winner does not resolve anything.
  * Cross-domain conflicts are charged to the stricter domain ([DESIGN]).

Backends
  - "cpsat": OR-Tools CP-SAT (handoff spec). Coefficients scaled to integers;
    random_seed=42, num_search_workers=1 for determinism.
  - "highs": scipy.optimize.milp (HiGHS). Exact MILP, deterministic; used when
    OR-Tools is not installed (as in the reference sandbox).
Both consume the same LinearModel, so results are comparable.

Infeasibility ladder (logged, fixed order): drop budget → γ −0.05 ×4 → τ −0.05 ×4 → greedy.
Report the distribution of relaxations; "how often is the MIP infeasible" is an
expected review question.
"""
from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from contracts.models import ACTIONS, MaintenancePlan, ResolutionDirective, SolveReport
from p3_optimization.conflict_graph import DEFAULT_EFFICACY, expected_quality

# REBUILD = re-derive from upstream. Only DERIVED artifacts can be rebuilt; re-ingesting a
# primary chunk (a Slack message, an FAQ page) reproduces the same stale text, so REBUILD
# is not offered for CHUNK. (First draft allowed it; the optimiser then used REBUILD, with
# efficacy 1.0, as an escape hatch around the trust gate — see VALIDITY_REVIEW §B3.)
ALLOWED: Dict[str, Tuple[str, ...]] = {
    "CHUNK": ("UPDATE", "INVALIDATE", "RETAIN"),
    # REBUILD of a GENERATED artifact means regenerating it from its sources. No generator exists in
    # this system (the executor's REBUILD only re-embeds), so offering it let the efficacy-weighted
    # model buy a 'full resolution' that never happens (increment 7). Re-add with a regenerator.
    "GENERATED": ("UPDATE", "INVALIDATE", "RETAIN"),
    "DOCUMENT": ("UPDATE", "INVALIDATE", "RETAIN"),
    "EMBEDDING": ("RE_EMBED", "INVALIDATE", "RETAIN", "REBUILD"),
    "FACT": ("UPDATE", "INVALIDATE", "RETAIN"),
}
QUALITY_TYPES = ("CHUNK", "GENERATED")      # what the generator actually reads (DOCUMENT is a container)
RESOLVING = ("UPDATE", "INVALIDATE", "REBUILD")


# ─────────────────────────────── inputs ───────────────────────────────
@dataclass(frozen=True)
class ArtifactInput:
    artifact_id: str
    artifact_type: str
    domain: str
    impact: float
    retrieval_weight: float = 1.0
    update_trust: Optional[float] = None   # trust in the value UPDATE would write; None = no value known


@dataclass(frozen=True)
class ConflictInput:
    conflict_id: str
    artifact_a: str
    artifact_b: str
    loser: Optional[str]
    exposure: float
    domain: str                            # stricter domain for cross-domain conflicts


@dataclass
class OptimizerInput:
    artifacts: Sequence[ArtifactInput]
    conflicts: Sequence[ConflictInput] = ()
    embeds: Sequence[Tuple[str, str]] = ()              # (chunk_id, embedding_id)
    directives: Sequence[ResolutionDirective] = ()
    tau: Mapping[str, float] = field(default_factory=dict)
    gamma: Mapping[str, float] = field(default_factory=dict)
    cost: Callable[[str, str], float] = lambda t, k: 0.0
    efficacy: Mapping[str, Mapping[str, float]] = field(default_factory=lambda: DEFAULT_EFFICACY)
    theta_low: float = 0.45
    theta_high: float = 0.5
    budget: Optional[float] = None
    lam: float = 50.0
    # Actions fixed outside the optimiser, e.g. the triggering change itself:
    # {changed_chunk: "RETAIN" (already rewritten), its_embedding: "RE_EMBED"}.
    # The draft's closure rule (5) only covered optimiser-initiated UPDATEs, so the
    # changed chunk's own vector could stay stale.
    forced: Mapping[str, str] = field(default_factory=dict)
    # Untouched quality-bearing chunks folded into constants: domain -> (weight_sum, quality_sum).
    # Keeps tau measured over the whole domain without one variable per untouched chunk.
    fixed_quality: Mapping[str, Tuple[float, float]] = field(default_factory=dict)
    # Increment 7 (VALIDITY_REVIEW §K). quality_scope:
    #   'domain'    tau over every quality chunk of the domain (untouched ones folded in as constants).
    #               Real-data finding: diluted by thousands of untouched chunks, it never binds, so the
    #               cheapest resolving action (INVALIDATE) always wins — M6 made 0 UPDATEs in 300 cases.
    #   'conflicts' tau over the artifacts in conflict (`local_quality`), as a share of their BEST
    #               ACHIEVABLE expected quality: recover >= tau of what is physically possible. An
    #               immutable chat copy (best = suppress) never makes the model infeasible; a rewritable
    #               copy must be UPDATEd when tau demands it.
    # Allowed-action subsets for specific artifacts (e.g. the embedding of an UNTRUSTED change).
    restricted: Mapping[str, Tuple[str, ...]] = field(default_factory=dict)
    quality_scope: str = "domain"
    local_quality: frozenset = frozenset()
    # Credit a resolving action by its efficacy (UPDATE 0.77, INVALIDATE 0.34 measured) instead of
    # counting any action as a full resolution. Slack becomes the unresolved FRACTION (continuous).
    efficacy_weighted_resolution: bool = True
    # Ablation switches (handoff §10.3): '-RE_EMBED closure' and '-conflict constraint (gamma off)'.
    closure: bool = True
    consistency: bool = True
    # Step 9: REBUILD of GENERATED artifacts is offered only when a regenerator can actually perform it.
    allow_rebuild_generated: bool = False
    # Per-artifact trust gate for UPDATE (default: theta_low). Rewrites approved by the intra-document rule carry the
    # calibrated resolution gate, so the optimiser does not veto with a second, uncalibrated threshold.
    gate_overrides: Mapping[str, float] = field(default_factory=dict)


# ─────────────────────────────── linear model ───────────────────────────────
@dataclass
class LinearModel:
    names: List[str] = field(default_factory=list)
    obj: List[float] = field(default_factory=list)
    rows: List[Tuple[Dict[int, float], float, float, str]] = field(default_factory=list)
    ub: List[float] = field(default_factory=list)
    cont: List[bool] = field(default_factory=list)         # True = continuous in [0, ub]

    def var(self, name: str, cost: float = 0.0, continuous: bool = False) -> int:
        self.names.append(name)
        self.obj.append(cost)
        self.ub.append(1.0)
        self.cont.append(continuous)
        return len(self.names) - 1

    def fix0(self, i: int) -> None:
        self.ub[i] = 0.0

    def add(self, coefs: Dict[int, float], lo: float, hi: float, tag: str) -> None:
        if coefs:
            self.rows.append((coefs, lo, hi, tag))


def allowed_actions(inp: "OptimizerInput", artifact_type: str) -> Tuple[str, ...]:
    ks = ALLOWED[artifact_type]
    if artifact_type == "GENERATED" and getattr(inp, "allow_rebuild_generated", False) and "REBUILD" not in ks:
        ks = ks + ("REBUILD",)
    return ks


def resolution_credit(inp: OptimizerInput, artifact_type: str, action: str) -> float:
    if not inp.efficacy_weighted_resolution:
        return 1.0
    row = inp.efficacy.get(artifact_type) or inp.efficacy.get("CHUNK", {})
    return float(row.get(action, 1.0))


def build_model(inp: OptimizerInput, tau_shift: float = 0.0, gamma_shift: float = 0.0,
                use_budget: bool = True) -> Tuple[LinearModel, Dict[Tuple[str, str], int], Dict[str, int]]:
    m = LinearModel()
    x: Dict[Tuple[str, str], int] = {}
    arts = {a.artifact_id: a for a in inp.artifacts}
    for a in sorted(arts):
        ai = arts[a]
        for k in allowed_actions(inp, ai.artifact_type):
            x[a, k] = m.var(f"x[{a},{k}]", inp.cost(ai.artifact_type, k))
    # (4) fixings first: the quality row needs to know which actions are actually available
    forbid_u = {a for dct in inp.directives for a in dct.forbid_update}
    forbid_r = {a for dct in inp.directives for a in dct.forbid_retain}
    forbid_u -= set(inp.forced)          # a forced action (e.g. the triggering change itself) overrides
    forbid_r -= set(inp.forced)          # directives; otherwise the model is infeasible by construction
    for a, ai in arts.items():
        if (a, "UPDATE") in x:
            blocked = (ai.update_trust is None or a in forbid_u or
                       (ai.update_trust < inp.gate_overrides.get(a, inp.theta_low) and ai.impact > inp.theta_high))
            if blocked:
                m.fix0(x[a, "UPDATE"])
        if a in forbid_r:
            m.fix0(x[a, "RETAIN"])
        if a in inp.forced:
            for k in allowed_actions(inp, ai.artifact_type):
                if k != inp.forced[a]:
                    m.fix0(x[a, k])
        if a in inp.restricted:
            for k in allowed_actions(inp, ai.artifact_type):
                if k not in inp.restricted[a]:
                    m.fix0(x[a, k])
    # (1)
    for a in sorted(arts):
        m.add({x[a, k]: 1.0 for k in allowed_actions(inp, arts[a].artifact_type)}, 1.0, 1.0, f"one[{a}]")
    # (2) quality floor
    for d in sorted({a.domain for a in inp.artifacts}):
        tau = max(0.0, inp.tau.get(d, 0.85) - tau_shift)
        if inp.quality_scope == "conflicts":
            Q = [arts[a] for a in sorted(arts) if arts[a].domain == d and arts[a].artifact_type in QUALITY_TYPES
                 and a in inp.local_quality]
            if not Q:
                continue
            coefs, target = {}, 0.0
            for a in Q:
                qs = {k: a.retrieval_weight * expected_quality(a.artifact_type, k, a.impact, inp.efficacy)
                      for k in allowed_actions(inp, a.artifact_type)}
                for k, q in qs.items():
                    coefs[x[a.artifact_id, k]] = q
                target += max((q for k, q in qs.items() if m.ub[x[a.artifact_id, k]] > 0), default=0.0)
            m.add(coefs, tau * target - 1e-9, np.inf, f"tau[{d}]")
        else:
            Q = [arts[a] for a in sorted(arts) if arts[a].domain == d and arts[a].artifact_type in QUALITY_TYPES]
            W = sum(a.retrieval_weight for a in Q)
            Wf, Qf = inp.fixed_quality.get(d, (0.0, 0.0))
            if W <= 0:
                continue
            coefs = {}
            for a in Q:
                for k in allowed_actions(inp, a.artifact_type):
                    coefs[x[a.artifact_id, k]] = a.retrieval_weight * expected_quality(a.artifact_type, k, a.impact,
                                                                                       inp.efficacy)
            m.add(coefs, tau * (W + Wf) - Qf, np.inf, f"tau[{d}]")
    # (3) consistency
    s: Dict[str, int] = {}
    achievable: Dict[str, float] = {}          # best possible resolution credit per conflict
    for c in sorted(inp.conflicts if inp.consistency else (), key=lambda c: c.conflict_id):
        targets = [c.loser] if c.loser else [c.artifact_a, c.artifact_b]
        if all(t in inp.forced and inp.forced[t] not in RESOLVING for t in targets if t in arts):
            # Only resolvable by acting on a forced artifact (e.g. the change itself lost to a more
            # authoritative source): human review, not maintenance. Kept out of gamma.
            continue
        s[c.conflict_id] = m.var(f"s[{c.conflict_id}]", inp.lam * c.exposure,
                                 continuous=inp.efficacy_weighted_resolution)
        coefs = {s[c.conflict_id]: 1.0}
        for t in targets:
            if t not in arts:
                continue
            for k in RESOLVING:
                if (t, k) in x:
                    coefs[x[t, k]] = coefs.get(x[t, k], 0.0) + resolution_credit(inp, arts[t].artifact_type, k)
        m.add(coefs, 1.0, np.inf, f"resolve[{c.conflict_id}]")
        achievable[c.conflict_id] = min(1.0, sum(
            max((resolution_credit(inp, arts[t].artifact_type, k) for k in RESOLVING
                 if (t, k) in x and m.ub[x[t, k]] > 0), default=0.0) for t in targets if t in arts))
    for d in sorted({c.domain for c in inp.conflicts} if inp.consistency else set()):
        Cd = [c for c in inp.conflicts if c.domain == d and c.conflict_id in s]
        tot = sum(c.exposure for c in Cd)
        if tot <= 0:
            continue
        gamma = max(0.0, inp.gamma.get(d, 0.9) - gamma_shift)
        # Resolve >= gamma of what is ACHIEVABLE. With efficacy-weighted credit a suppress-only conflict
        # can be at most 0.34-0.6 resolved; 'unresolved <= (1-gamma)' would be infeasible by construction.
        # With unweighted credit, achievable = 1 and this is the original constraint.
        allowed = sum(c.exposure * (1.0 - gamma * achievable[c.conflict_id]) for c in Cd)
        m.add({s[c.conflict_id]: c.exposure for c in Cd}, -np.inf, allowed + 1e-12, f"gamma[{d}]")
    # (5)
    for chk, emb in (inp.embeds if inp.closure else ()):
        if chk in arts and emb in arts:
            coefs = {x[emb, "RE_EMBED"]: 1.0, x[emb, "REBUILD"]: 1.0}
            for k in ("UPDATE", "REBUILD"):
                if (chk, k) in x:
                    coefs[x[chk, k]] = coefs.get(x[chk, k], 0.0) - 1.0
            m.add(coefs, 0.0, np.inf, f"closure_reembed[{chk}]")
            m.add({x[emb, "INVALIDATE"]: 1.0, x[chk, "INVALIDATE"]: -1.0}, 0.0, np.inf, f"closure_inval[{chk}]")
    # (6)
    if use_budget and inp.budget is not None:
        m.add({i: inp.cost(arts[a].artifact_type, k) for (a, k), i in x.items()}, -np.inf, inp.budget, "budget")
    return m, x, s


# ─────────────────────────────── backends ───────────────────────────────
# Each backend returns (solution, status) with status 'OPTIMAL' (proved within mip_rel_gap) or
# 'TIME_LIMIT' (best incumbent when the limit hit) — reported honestly. Increment 6 labelled a
# time-limited incumbent 'OPTIMAL', and solved to a 0.0 gap, which made 5-seed runs take 12 h.
MIP_REL_GAP = 1e-3


def _solve_highs(m: LinearModel, time_limit: float) -> Tuple[Optional[np.ndarray], str]:
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix
    n = len(m.names)
    rows, cols, vals = [], [], []
    lo, hi = np.empty(len(m.rows)), np.empty(len(m.rows))
    for r, (coefs, l, h, _) in enumerate(m.rows):
        for i, v in coefs.items():
            rows.append(r); cols.append(i); vals.append(v)
        lo[r], hi[r] = l, h
    A = coo_matrix((vals, (rows, cols)), shape=(len(m.rows), n)).tocsr()
    res = milp(c=np.array(m.obj), constraints=[LinearConstraint(A, lo, hi)] if m.rows else [],
               integrality=np.array([0 if c else 1 for c in m.cont]), bounds=Bounds(np.zeros(n), np.array(m.ub)),
               options={"time_limit": time_limit, "disp": False, "mip_rel_gap": MIP_REL_GAP})
    if res.x is None or res.status not in (0, 1):
        return None, "INFEASIBLE"
    sol = np.array([v if c else round(v) for v, c in zip(res.x, m.cont)])
    return sol, ("OPTIMAL" if res.status == 0 else "TIME_LIMIT")


def _solve_cpsat(m: LinearModel, time_limit: float, scale: int = 100000, cont_res: int = 100
                 ) -> Tuple[Optional[np.ndarray], str]:
    """Continuous vars become integers 0..cont_res (value = iv / cont_res)."""
    from ortools.sat.python import cp_model
    model = cp_model.CpModel()
    v = []
    for nm, ub, c in zip(m.names, m.ub, m.cont):
        if ub <= 0:
            v.append(model.NewConstant(0))
        elif c:
            v.append(model.NewIntVar(0, cont_res, nm))
        else:
            v.append(model.NewBoolVar(nm))
    k = [scale / cont_res if c else scale for c in m.cont]
    for coefs, lo, hi, _ in m.rows:
        expr = sum(int(round(k[i] * c)) * v[i] for i, c in coefs.items())
        if np.isfinite(lo):
            model.Add(expr >= int(np.ceil(scale * lo - 1e-6)))
        if np.isfinite(hi):
            model.Add(expr <= int(np.floor(scale * hi + 1e-6)))
    model.Minimize(sum(int(round(k[i] * c)) * v[i] for i, c in enumerate(m.obj) if c))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.random_seed = 42
    solver.parameters.num_search_workers = 1
    st = solver.Solve(model)
    if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        sol = np.array([solver.Value(b) / (cont_res if c else 1) for b, c in zip(v, m.cont)], float)
        return sol, ("OPTIMAL" if st == cp_model.OPTIMAL else "TIME_LIMIT")
    return None, "INFEASIBLE"


def available_backend() -> str:
    """HiGHS by default — every reported result was produced with it. CP-SAT is OPT-IN (KGEVO_BACKEND=cpsat or an
    explicit backend="cpsat"). Before step 9 CP-SAT was auto-selected whenever ortools was importable, so merely
    installing ortools for the verification would have silently switched every later experiment's solver."""
    import os
    want = os.environ.get("KGEVO_BACKEND", "highs").lower()
    if want == "cpsat":
        try:
            import ortools.sat.python.cp_model  # noqa: F401
            return "cpsat"
        except Exception:
            return "highs"
    return "highs"


# ─────────────────────────────── orchestration ───────────────────────────────
LADDER: Tuple[Tuple[str, float, float, bool], ...] = (
    ("strict", 0.0, 0.0, True),
    ("drop_budget", 0.0, 0.0, False),
    *((f"gamma-{0.05 * i:.2f}", 0.0, 0.05 * i, False) for i in range(1, 5)),
    *((f"tau-{0.05 * i:.2f}", 0.05 * i, 0.20, False) for i in range(1, 5)),
)


def optimize(inp: OptimizerInput, backend: Optional[str] = None,
             time_limit: float = 3.0) -> Tuple[List[MaintenancePlan], SolveReport]:
    backend = backend or available_backend()
    solve = _solve_cpsat if backend == "cpsat" else _solve_highs
    t0 = time.perf_counter()
    tried: List[str] = []
    culprits = None
    for tag, tshift, gshift, use_budget in LADDER:
        if tag == "drop_budget" and inp.budget is None:
            continue
        if tag != "strict" and culprits is None:
            culprits = _diagnose(inp, solve, time_limit)
        if culprits is not None:
            if tag.startswith("gamma") and "gamma" not in culprits:
                continue
            if tag.startswith("tau") and "tau" not in culprits:
                continue
            if tag.startswith("tau") and "gamma" not in culprits:
                gshift = 0.0
        m, x, s = build_model(inp, tshift, gshift, use_budget)
        sol, st = solve(m, time_limit)
        tried.append(tag)
        if sol is None and tag.startswith("tau") and gshift == 0.0 and inp.conflicts:
            # tau and gamma can be JOINTLY binding (see increment-5 notes)
            m, x, s = build_model(inp, tshift, 0.20, use_budget)
            sol, st = solve(m, time_limit)
            tried[-1] = f"{tag}+gamma-0.20"
        if sol is not None:
            plans = _decode(inp, x, sol)
            open_exp = sum(c.exposure * float(sol[s[c.conflict_id]]) for c in inp.conflicts if c.conflict_id in s)
            cost = sum(p.cost for p in plans)
            obj = float(np.dot(m.obj, sol))
            status = ("OPTIMAL" if st == "OPTIMAL" else "FEASIBLE") if tag == "strict" else "RELAXED"
            return plans, SolveReport(status, backend if st == "OPTIMAL" else f"{backend}:time_limit",
                                      tuple(tried[1:]), obj, cost, open_exp, time.perf_counter() - t0)
    plans = greedy_plan(inp)
    cost = sum(p.cost for p in plans)
    return plans, SolveReport("GREEDY", "greedy", tuple(tried[1:]) + ("greedy",), cost, cost,
                              _open_exposure(inp, plans), time.perf_counter() - t0)


def unresolvable_by_maintenance(inp: OptimizerInput) -> List[str]:
    """Conflicts whose only resolution targets are forced artifacts (see build_model)."""
    arts = {a.artifact_id for a in inp.artifacts}
    out = []
    for c in inp.conflicts:
        targets = [c.loser] if c.loser else [c.artifact_a, c.artifact_b]
        if all(t in inp.forced and inp.forced[t] not in RESOLVING for t in targets if t in arts):
            out.append(c.conflict_id)
    return out


def _diagnose(inp: OptimizerInput, solve, time_limit: float) -> set:
    """Which soft families (budget, gamma, tau) are binding? Feasibility probes with
    one family fully relaxed at a time. A cheap stand-in for an IIS computation."""
    culprits = set()
    probes = {"tau": dict(tau_shift=1.0, gamma_shift=0.0, use_budget=False),
              "gamma": dict(tau_shift=0.0, gamma_shift=1.0, use_budget=False)}
    base_ok = solve(build_model(inp, 0.0, 0.0, False)[0], time_limit)[0] is not None
    if inp.budget is not None and base_ok:
        return {"budget"}
    for fam, kw in probes.items():
        if solve(build_model(inp, **kw)[0], time_limit)[0] is not None:
            culprits.add(fam)
    return culprits or {"tau", "gamma"}          # jointly binding: relax both, in order


def _directive_index(inp: OptimizerInput) -> Dict[str, List[ResolutionDirective]]:
    cache = getattr(inp, "_dir_index", None)
    if cache is None:
        cache = defaultdict(list)
        for dd in inp.directives:
            for a in {dd.loser_artifact, *dd.forbid_update, *dd.forbid_retain} - {None}:
                cache[a].append(dd)
        inp._dir_index = cache
    return cache


def _reason(inp: OptimizerInput, a: ArtifactInput, k: str) -> str:
    d = _directive_index(inp).get(a.artifact_id, [])
    parts = [f"impact={a.impact:.2f}"]
    if a.update_trust is not None:
        parts.append(f"update_trust={a.update_trust:.2f}")
    if d:
        parts.append("policy=" + ",".join(sorted({dd.policy for dd in d})))
    if k == "RE_EMBED":
        parts.append("closure: chunk rewritten")
    return "; ".join(parts)


def _decode(inp: OptimizerInput, x: Mapping[Tuple[str, str], int], sol: np.ndarray) -> List[MaintenancePlan]:
    arts = {a.artifact_id: a for a in inp.artifacts}
    plans = []
    for a in sorted(arts):
        ai = arts[a]
        k = next(k for k in allowed_actions(inp, ai.artifact_type) if sol[x[a, k]] > 0.5)
        plans.append(_plan(inp, ai, k))
    return plans


def _plan(inp: OptimizerInput, ai: ArtifactInput, k: str) -> MaintenancePlan:
    addressed = [c.conflict_id for c in inp.conflicts
                 if k in RESOLVING and ai.artifact_id in ((c.loser,) if c.loser else (c.artifact_a, c.artifact_b))]
    return MaintenancePlan(ai.artifact_id, k, _reason(inp, ai, k), inp.cost(ai.artifact_type, k),
                           round(expected_quality(ai.artifact_type, k, ai.impact, inp.efficacy), 4)
                           if ai.artifact_type in QUALITY_TYPES else float(k != "RETAIN" or ai.impact == 0),
                           ai.update_trust if ai.update_trust is not None else 0.0, addressed)


def _open_exposure(inp: OptimizerInput, plans: Sequence[MaintenancePlan]) -> float:
    act = {p.artifact_id: p.action for p in plans}
    tot = 0.0
    for c in inp.conflicts:
        targets = [c.loser] if c.loser else [c.artifact_a, c.artifact_b]
        if not any(act.get(t) in RESOLVING for t in targets):
            tot += c.exposure
    return tot


# ─────────────────────────────── greedy fallback ───────────────────────────────
def greedy_plan(inp: OptimizerInput) -> List[MaintenancePlan]:
    """Feasibility-first heuristic. Never crashes; hard constraints (4)(5) always hold."""
    arts = {a.artifact_id: a for a in inp.artifacts}
    forbid_u = {a for d in inp.directives for a in d.forbid_update}
    forbid_r = {a for d in inp.directives for a in d.forbid_retain}

    def feasible(a: ArtifactInput) -> List[str]:
        ks = list(allowed_actions(inp, a.artifact_type))
        if "UPDATE" in ks and (a.update_trust is None or a.artifact_id in forbid_u or
                               (a.update_trust < inp.theta_low and a.impact > inp.theta_high)):
            ks.remove("UPDATE")
        if a.artifact_id in forbid_r and "RETAIN" in ks:
            ks.remove("RETAIN")
        if a.artifact_id in inp.forced:
            ks = [inp.forced[a.artifact_id]]
        if a.artifact_id in inp.restricted:
            ks = [k for k in ks if k in inp.restricted[a.artifact_id]] or list(inp.restricted[a.artifact_id])
        return ks

    choice = {a: min(feasible(ai), key=lambda k: (inp.cost(ai.artifact_type, k), k)) for a, ai in arts.items()}
    # conflicts, by exposure
    for c in sorted(inp.conflicts, key=lambda c: (-c.exposure, c.conflict_id)):
        targets = [c.loser] if c.loser else [c.artifact_a, c.artifact_b]
        if any(choice.get(t) in RESOLVING for t in targets):
            continue
        best = min(((inp.cost(arts[t].artifact_type, k), t, k) for t in targets if t in arts
                    for k in feasible(arts[t]) if k in RESOLVING), default=None)
        if best:
            choice[best[1]] = best[2]
    # quality floors
    for d in sorted({a.domain for a in inp.artifacts}):
        Q = [a for a in arts.values() if a.domain == d and a.artifact_type in QUALITY_TYPES]
        tau = inp.tau.get(d, 0.85)
        q_of = lambda a, k: a.retrieval_weight * expected_quality(a.artifact_type, k, a.impact, inp.efficacy)  # noqa: E731
        if inp.quality_scope == "conflicts":
            Q = [a for a in Q if a.artifact_id in inp.local_quality]
            Qf, W = 0.0, (tau * sum(max(q_of(a, k) for k in feasible(a)) for a in Q)) or 1.0
            tau = 1.0                          # compare achieved mass against tau x best-achievable mass
        else:
            Wf, Qf = inp.fixed_quality.get(d, (0.0, 0.0))
            W = (sum(a.retrieval_weight for a in Q) + Wf) or 1.0
        for _ in range(4 * len(Q) + 1):
            qual = (Qf + sum(q_of(a, choice[a.artifact_id]) for a in Q)) / W
            if qual >= tau - 1e-9:
                break
            cands = []
            for a in Q:
                cur = expected_quality(a.artifact_type, choice[a.artifact_id], a.impact, inp.efficacy)
                for k in feasible(a):
                    gain = a.retrieval_weight * (expected_quality(a.artifact_type, k, a.impact, inp.efficacy) - cur)
                    dc = inp.cost(a.artifact_type, k) - inp.cost(a.artifact_type, choice[a.artifact_id])
                    if gain > 1e-9:
                        cands.append((-(gain / max(dc, 1e-3)), a.artifact_id, k))
            if not cands:
                break
            _, aid, k = min(cands)
            choice[aid] = k
    # closure
    for chk, emb in inp.embeds:
        if chk in choice and emb in choice:
            if choice[chk] in ("UPDATE", "REBUILD") and choice[emb] not in ("RE_EMBED", "REBUILD"):
                choice[emb] = "RE_EMBED"
            if choice[chk] == "INVALIDATE" and emb not in inp.forced:
                choice[emb] = "INVALIDATE"
    return [_plan(inp, arts[a], choice[a]) for a in sorted(arts)]


# ─────────────────────────────── baseline M5 ───────────────────────────────
def threshold_plan(inp: OptimizerInput, hi: float = 0.8, lo: float = 0.4) -> List[MaintenancePlan]:
    """Inherited 'impact-ranking' baseline (M5): UPDATE ≥ hi, INVALIDATE ≥ lo, else RETAIN.
    Ignores trust, conflicts and τ — that is the point of the comparison — but
    respects PHYSICAL feasibility (no target value / immutable source => no UPDATE),
    otherwise M5 is credited with quality from actions that cannot be executed."""
    out = []
    for a in sorted(inp.artifacts, key=lambda a: a.artifact_id):
        ks = allowed_actions(inp, a.artifact_type)
        if a.artifact_id in inp.forced:
            out.append(_plan(inp, a, inp.forced[a.artifact_id]))
            continue
        if a.impact >= hi:
            if "UPDATE" in ks:
                k = "UPDATE" if a.update_trust is not None else "INVALIDATE"
            else:
                k = "RE_EMBED"
        elif a.impact >= lo:
            k = "INVALIDATE"
        else:
            k = "RETAIN"
        out.append(_plan(inp, a, k))
    return out


def plan_quality(inp: OptimizerInput, plans: Sequence[MaintenancePlan]) -> Dict[str, float]:
    """Per-domain expected retrieval-weighted quality of a plan (for M0–M8 comparison)."""
    act = {p.artifact_id: p.action for p in plans}
    out = {}
    for d in sorted({a.domain for a in inp.artifacts}):
        Q = [a for a in inp.artifacts if a.domain == d and a.artifact_type in QUALITY_TYPES]
        if inp.quality_scope == "conflicts":
            Q = [a for a in Q if a.artifact_id in inp.local_quality]
            W = sum(a.retrieval_weight for a in Q)
            if W > 0:
                out[d] = sum(a.retrieval_weight * expected_quality(a.artifact_type, act[a.artifact_id], a.impact,
                                                                    inp.efficacy) for a in Q) / W
            continue
        Wf, Qf = inp.fixed_quality.get(d, (0.0, 0.0))
        W = sum(a.retrieval_weight for a in Q) + Wf
        if W > 0:
            out[d] = (Qf + sum(a.retrieval_weight * expected_quality(a.artifact_type, act[a.artifact_id], a.impact,
                                                                      inp.efficacy) for a in Q)) / W
    return out
