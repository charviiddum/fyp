"""
p3_optimization/conflict_graph.py — exposure-ranked debt backlog, KII, efficacy table.

Owner: P3. Handoff §7 L3 steps 4–5 and §10.2.

exposure(c) = Σ_q 1[both artifacts of c ∈ top-k(q)] · w_q
KII         = Σ_{c open} exposure(c) · criticality(domain(c)) / Σ_q w_q

LEAKAGE RULE (docs/VALIDITY_REVIEW.md §B7): exposure weights feed the γ
constraint, so they must come from a query log disjoint from the evaluation
queries. `split_queries()` enforces a deterministic hash split.

KII is a STORE-level metric over retrievable artifacts. A query-time filter
(M7) does not change the store, so it cannot move KII by design; for M7 report
the separate `served_inconsistency` metric (contradiction rate in the context
actually passed to the generator). Keep the two apart or the M6-vs-M7
comparison is apples to oranges.
"""
from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from contracts.models import ACTIONS, Conflict


@dataclass(frozen=True)
class RetrievalRecord:
    query_id: str
    weight: float
    retrieved: Tuple[str, ...]          # artifact ids in the top-k


def split_queries(query_ids: Iterable[str], exposure_share: float = 0.5, salt: str = "kgevo") -> Tuple[Set[str], Set[str]]:
    exp, ev = set(), set()
    for q in query_ids:
        h = int(hashlib.sha1(f"{salt}:{q}".encode()).hexdigest(), 16) % 10_000
        (exp if h < exposure_share * 10_000 else ev).add(q)
    return exp, ev


def exposure(conflicts: Sequence[Conflict], log: Sequence[RetrievalRecord],
             retrievable: Optional[Callable[[str], bool]] = None) -> Dict[str, float]:
    ok = retrievable or (lambda _a: True)
    out = {c.conflict_id: 0.0 for c in conflicts}
    for r in log:
        s = set(r.retrieved)
        for c in conflicts:
            if c.artifact_a in s and c.artifact_b in s and ok(c.artifact_a) and ok(c.artifact_b):
                out[c.conflict_id] += r.weight
    return out


def kii(conflicts: Sequence[Conflict], exp: Mapping[str, float], criticality: Callable[[Conflict], float],
        total_query_weight: float, is_open: Callable[[Conflict], bool] = lambda c: c.status == "OPEN") -> float:
    if total_query_weight <= 0:
        return 0.0
    return sum(exp.get(c.conflict_id, 0.0) * criticality(c) for c in conflicts if is_open(c)) / total_query_weight


def debt_backlog(conflicts: Sequence[Conflict], exp: Mapping[str, float]) -> List[Conflict]:
    """Rank by exposure, not detector score: an unretrieved conflict costs nothing to leave open."""
    return sorted(conflicts, key=lambda c: (-exp.get(c.conflict_id, 0.0), -c.score, c.conflict_id))


# ─────────────────────────────── efficacy table ───────────────────────────────
# Priors used ONLY until calibrate_efficacy() has run on the calibration split.
# They encode the ordering the handoff expects (§10.2: INVALIDATE ≈ 0.5–0.7,
# UPDATE ≈ 0.9); the numbers themselves are placeholders, not findings.
DEFAULT_EFFICACY: Dict[str, Dict[str, float]] = {
    "CHUNK":     {"UPDATE": 0.90, "RE_EMBED": 0.10, "INVALIDATE": 0.60, "RETAIN": 0.0, "REBUILD": 1.0},
    "GENERATED": {"UPDATE": 0.85, "RE_EMBED": 0.10, "INVALIDATE": 0.60, "RETAIN": 0.0, "REBUILD": 1.0},
    "DOCUMENT":  {"UPDATE": 0.90, "RE_EMBED": 0.10, "INVALIDATE": 0.55, "RETAIN": 0.0, "REBUILD": 1.0},
    "EMBEDDING": {"UPDATE": 0.00, "RE_EMBED": 1.00, "INVALIDATE": 0.50, "RETAIN": 0.0, "REBUILD": 1.0},
    "FACT":      {"UPDATE": 1.00, "RE_EMBED": 0.00, "INVALIDATE": 0.60, "RETAIN": 0.0, "REBUILD": 1.0},
}
# Probability an action preserves an UNIMPACTED artifact's usefulness. INVALIDATE
# removes correct content from retrieval, so it costs coverage.
KEEP_IF_UNIMPACTED: Dict[str, float] = {"UPDATE": 1.0, "RE_EMBED": 1.0, "INVALIDATE": 0.0,
                                        "RETAIN": 1.0, "REBUILD": 1.0}


def expected_quality(artifact_type: str, action: str, impact: float,
                     eff: Optional[Mapping[str, Mapping[str, float]]] = None) -> float:
    """E[correct | action] = (1−p)·keep(action) + p·eff(type, action).

    This is the fix for the draft's quality constraint (VALIDITY_REVIEW §B2): the
    draft assigned RETAIN efficacy 0 to every artifact, which makes the τ floor
    demand work on artifacts that were never impacted. An unimpacted, retained
    artifact is fully correct.
    """
    table = eff or DEFAULT_EFFICACY
    row = table.get(artifact_type, table["CHUNK"])
    return (1.0 - impact) * KEEP_IF_UNIMPACTED[action] + impact * row[action]


@dataclass(frozen=True)
class EfficacyObservation:
    artifact_type: str
    action: str
    delta_oracle: float          # F1_after − F1_before on queries depending on the fact
    max_delta: float             # F1_gold − F1_before


def calibrate_efficacy(obs: Sequence[EfficacyObservation], n_boot: int = 1000,
                       seed: int = 42) -> Dict[Tuple[str, str], Dict[str, float]]:
    """eff = mean(Δ / maxΔ) with percentile bootstrap 95% CI (handoff §10.2)."""
    groups: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    for o in obs:
        if o.max_delta > 1e-9:
            groups[(o.artifact_type, o.action)].append(max(0.0, min(1.0, o.delta_oracle / o.max_delta)))
    rng = random.Random(seed)
    out = {}
    for k, vals in sorted(groups.items()):
        means = sorted(sum(rng.choice(vals) for _ in vals) / len(vals) for _ in range(n_boot))
        out[k] = {"eff": sum(vals) / len(vals), "lo": means[int(0.025 * n_boot)],
                  "hi": means[int(0.975 * n_boot) - 1], "n": float(len(vals))}
    return out


def efficacy_table_from(calibrated: Mapping[Tuple[str, str], Mapping[str, float]]) -> Dict[str, Dict[str, float]]:
    table = {t: dict(row) for t, row in DEFAULT_EFFICACY.items()}
    for (atype, action), v in calibrated.items():
        table.setdefault(atype, dict(DEFAULT_EFFICACY["CHUNK"]))[action] = float(v["eff"])
    return table
