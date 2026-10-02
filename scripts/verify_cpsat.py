"""
Verify the CP-SAT backend against HiGHS on random maintenance problems (roadmap step 9).

    python -m pip install ortools
    python -m scripts.verify_cpsat --instances 200

Same model, two solvers: the optimal OBJECTIVE must agree (up to CP-SAT's integer scaling of coefficients);
plans may differ only where several plans tie. Reports status agreement, objective agreement and plan agreement.
"""
from __future__ import annotations

import argparse
import random
import time

from contracts.models import ResolutionDirective
from p3_optimization.conflict_graph import DEFAULT_EFFICACY
from p3_optimization.optimizer import ArtifactInput, ConflictInput, OptimizerInput, optimize

COST = {"UPDATE": 3.0, "RE_EMBED": 0.5, "INVALIDATE": 1.0, "RETAIN": 0.0, "REBUILD": 15.0}


def random_input(rng: random.Random, n: int = 8) -> OptimizerInput:
    arts, embeds = [], []
    for i in range(n):
        cid = f"c{i}"
        arts.append(ArtifactInput(cid, "CHUNK", "d", round(rng.random(), 3), round(0.5 + rng.random() / 2, 3),
                                  round(rng.random(), 3) if rng.random() < 0.6 else None))
        arts.append(ArtifactInput(f"emb:{cid}", "EMBEDDING", "d", 0.0, 1.0, None))
        embeds.append((cid, f"emb:{cid}"))
    conflicts, directives = [], []
    for j in range(rng.randint(1, max(1, n // 2))):
        a, b = rng.sample(range(1, n), 2)
        loser = f"c{b}"
        pol = rng.choice(["AUTO_REWRITE", "AUTO_SUPPRESS", "ESCALATE"])
        conflicts.append(ConflictInput(f"k{j}", "c0" if a == 0 else f"c{a}", loser, loser if pol != "ESCALATE" else None,
                                       round(rng.random(), 3), "d"))
        directives.append(ResolutionDirective(f"k{j}", pol, f"c{a}", loser if pol != "ESCALATE" else None,
                                              forbid_retain=(loser,) if pol != "ESCALATE" else (),
                                              forbid_update=(loser,) if pol == "AUTO_SUPPRESS" else ()))
    return OptimizerInput(artifacts=arts, conflicts=conflicts, directives=directives,
                          tau={"d": round(rng.uniform(0.3, 0.9), 2)}, gamma={"d": round(rng.uniform(0.0, 0.9), 2)},
                          embeds=embeds, cost=lambda t, k: COST[k], efficacy=DEFAULT_EFFICACY,
                          forced={"c0": "RETAIN", "emb:c0": "RE_EMBED"}, quality_scope="conflicts",
                          local_quality=frozenset({c.artifact_a for c in conflicts} | {c.artifact_b for c in conflicts}))


def compare(inp, tol: float = 0.02):
    p_h, r_h = optimize(inp, backend="highs")
    p_c, r_c = optimize(inp, backend="cpsat")
    same_status = r_h.status == r_c.status
    denom = max(1.0, abs(r_h.objective))
    obj_ok = abs(r_h.objective - r_c.objective) / denom <= tol
    plans_same = {p.artifact_id: p.action for p in p_h} == {p.artifact_id: p.action for p in p_c}
    return same_status, obj_ok, plans_same, r_h, r_c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", type=int, default=200)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    try:
        import ortools  # noqa: F401
    except ImportError:
        raise SystemExit("CP-SAT needs `python -m pip install ortools`")
    rng = random.Random(a.seed)
    t0 = time.time()
    stats = {"status": 0, "objective": 0, "plans": 0}
    worst = []
    for i in range(a.instances):
        inp = random_input(rng, n=rng.randint(4, 14))
        s, o, p, rh, rc = compare(inp)
        stats["status"] += s
        stats["objective"] += o
        stats["plans"] += p
        if not o:
            worst.append((i, rh.status, rh.objective, rc.status, rc.objective))
    n = a.instances
    print(f"{n} random instances  ({time.time() - t0:.1f}s)")
    print(f"  status agreement     {stats['status']}/{n}")
    print(f"  objective agreement  {stats['objective']}/{n}   (relative tolerance 2% for CP-SAT integer scaling)")
    print(f"  identical plans      {stats['plans']}/{n}   (differences are expected only where plans tie)")
    for w in worst[:5]:
        print(f"    mismatch #{w[0]}: HiGHS {w[1]} obj {w[2]:.4f} vs CP-SAT {w[3]} obj {w[4]:.4f}")


if __name__ == "__main__":
    main()
