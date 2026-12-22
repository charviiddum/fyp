"""
contracts/models.py — v2 frozen contracts (handoff §8.1).

Single source of truth. Every module imports from here; nothing is redefined
elsewhere. Changes require three-way sign-off (P1, P2, P3).

Design notes that differ from the handoff draft (see docs/VALIDITY_REVIEW.md):
  * `Conflict` carries `artifact_a/artifact_b` so the optimiser never has to
    re-resolve fact -> artifact (draft code referenced `c.fact_a_artifact`,
    which did not exist on the dataclass).
  * `ResolutionDirective` is new: the resolution policy emits *constraints* for
    the optimiser rather than actions, so CP-SAT stays the single decision
    maker and the tau floor cannot be silently violated by the policy table.
  * `ImpactEstimate` is a compatibility shim. In the real repo, import it from
    p2_estimation.models (inherited code) — the shim mirrors that interface:
    plain @dataclass with range/enum validation in __post_init__.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Literal, Optional, Tuple

ArtifactType = Literal["SOURCE", "DOCUMENT", "CHUNK", "EMBEDDING", "FACT", "GENERATED"]
Action = Literal["UPDATE", "RE_EMBED", "INVALIDATE", "RETAIN", "REBUILD"]
ChangeType = Literal["CREATE", "UPDATE", "DELETE"]
EdgeType = Literal[
    "DERIVED_FROM", "EMBEDS", "CITES", "DUPLICATES",
    "PARENT_OF", "ASSERTS", "CONTRADICTS", "SUPERSEDES",
    "CONTAINS", "SIMILAR_TO", "SAME_ENTITY",            # Phase 2 (F0): cross-source links
]
ValueType = Literal["NUMERIC", "DATE", "ENUM", "ENTITY", "TEXT"]
ConflictKind = Literal[
    "NUMERIC_MISMATCH", "DATE_MISMATCH", "ENUM_MISMATCH",
    "ENTITY_MISMATCH", "NLI_CONTRADICTION", "UNIT_MISMATCH",
]

ACTIONS: Tuple[str, ...] = ("UPDATE", "RE_EMBED", "INVALIDATE", "RETAIN", "REBUILD")
ARTIFACT_TYPES: Tuple[str, ...] = ("SOURCE", "DOCUMENT", "CHUNK", "EMBEDDING", "FACT", "GENERATED")
EDGE_TYPES: Tuple[str, ...] = (
    "DERIVED_FROM", "EMBEDS", "CITES", "DUPLICATES",
    "PARENT_OF", "ASSERTS", "CONTRADICTS", "SUPERSEDES",
    "CONTAINS", "SIMILAR_TO", "SAME_ENTITY",
)
# Phase 2 cross-source link edges (additive; Phase 1 behaviour is unchanged unless a linker is run).
#   CONTAINS     container chunk -> contained chunk (other document); weight = shingle containment of dst in src
#                (Broder, 1997). A planted / pasted copy of one sentence is contained in its origin chunk.
#   SIMILAR_TO   chunk <-> chunk (other document); weight = embedding cosine. "Related", NOT "copy".
#   SAME_ENTITY  chunk <-> chunk whose facts name the same resolved entity under DIFFERENT surface subjects
#                and share an attribute (p2_estimation/entity_resolver.py). Feeds conflict blocking, not
#                impact propagation (TRACE weight 0 by default): same-entity is close to the FACT_LEVEL label.
LINK_EDGES: Tuple[str, ...] = ("CONTAINS", "SIMILAR_TO", "SAME_ENTITY")
# Edges along which a *stale value* can be inherited. Used by copy-aware truth
# discovery (Dong, Berti-Equille & Srivastava, PVLDB 2(1), 2009).
DEPENDENCE_EDGES: Tuple[str, ...] = ("DUPLICATES", "DERIVED_FROM", "CITES")


def _check_unit(name: str, v: float) -> None:
    if not (0.0 <= v <= 1.0):
        raise ValueError(f"{name} must be in [0,1], got {v}")


# ─────────────────────────────── graph primitives ───────────────────────────────
@dataclass(frozen=True)
class Node:
    artifact_id: str
    artifact_type: str
    source_id: str = ""
    domain: str = ""
    content: str = ""
    content_hash: str = ""
    retrievable: bool = True
    t_created: Optional[datetime] = None
    t_expired: Optional[datetime] = None
    allowed_roles: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.artifact_type not in ARTIFACT_TYPES:
            raise ValueError(f"unknown artifact_type {self.artifact_type!r}")


@dataclass(frozen=True)
class Edge:
    """Bi-temporal edge per Zep/Graphiti (Rasmussen et al., arXiv:2501.13956):
    t_created/t_expired = system (transaction) time; t_valid/t_invalid = world time."""
    edge_id: str
    src: str
    dst: str
    edge_type: str
    weight: float = 1.0
    t_valid: Optional[datetime] = None
    t_invalid: Optional[datetime] = None
    t_created: Optional[datetime] = None
    t_expired: Optional[datetime] = None

    def __post_init__(self) -> None:
        if self.edge_type not in EDGE_TYPES:
            raise ValueError(f"unknown edge_type {self.edge_type!r}")
        _check_unit("weight", self.weight)

    def valid_at(self, as_of: Optional[datetime]) -> bool:
        return _interval_contains(self.t_valid, self.t_invalid, self.t_created, self.t_expired, as_of)


def _interval_contains(t_valid, t_invalid, t_created, t_expired, as_of) -> bool:
    """True iff the record was both *true in the world* and *known to the system* at as_of.
    as_of=None means 'now / latest belief' — only system-expired records are hidden."""
    if as_of is None:
        return t_expired is None and t_invalid is None
    if t_created is not None and t_created > as_of:
        return False
    if t_expired is not None and t_expired <= as_of:
        return False
    if t_valid is not None and t_valid > as_of:
        return False
    if t_invalid is not None and t_invalid <= as_of:
        return False
    return True


# ─────────────────────────────── facts & conflicts ───────────────────────────────
@dataclass(frozen=True)
class Fact:
    fact_id: str
    subject: str
    attribute: str
    value: str
    value_type: str
    numeric_value: Optional[float] = None
    unit: Optional[str] = None
    source_id: str = ""
    artifact_id: str = ""
    domain: str = ""
    t_valid: Optional[datetime] = None
    t_invalid: Optional[datetime] = None
    t_created: Optional[datetime] = None
    t_expired: Optional[datetime] = None
    span: Tuple[int, int] = (0, 0)

    @property
    def key(self) -> Tuple[str, str]:
        """The truth-discovery 'object': one (subject, attribute) pair."""
        return (self.subject, self.attribute)

    def valid_at(self, as_of: Optional[datetime]) -> bool:
        return _interval_contains(self.t_valid, self.t_invalid, self.t_created, self.t_expired, as_of)


@dataclass(frozen=True)
class Claim:
    """One claimed value of one object, with everything that states it (Phase 2 claim ledger).
    `origins` are the statements judged independent, one per source of evidence; `copies` maps every other holder to
    the origin it descends from. Ten copies of one page are one origin. Rows are versioned in system time."""
    subject: str
    attribute: str
    value: str                                     # canonical, e.g. '270 ms' for '0.27 seconds'
    value_type: str
    origins: Tuple[str, ...] = ()
    copies: Tuple[Tuple[str, str], ...] = ()       # (copy, origin)
    lineage: str = ""                              # how copies were told apart: 'recorded', 'wording', ...
    disputed: bool = False                         # an edit and independent sources disagree; waits for a decision
    t_created: Optional[datetime] = None
    t_expired: Optional[datetime] = None

    @property
    def key(self) -> Tuple[str, str]:
        return (self.subject, self.attribute)

    @property
    def claim_id(self) -> str:
        return "|".join((self.subject, self.attribute, self.value))

    @property
    def support(self) -> int:
        """Independent sources, not artifacts."""
        return len(self.origins)

    @property
    def holders(self) -> Tuple[str, ...]:
        return tuple(sorted({*self.origins, *(c for c, _ in self.copies)}))

    def valid_at(self, as_of: Optional[datetime]) -> bool:
        return _interval_contains(None, None, self.t_created, self.t_expired, as_of)


@dataclass(frozen=True)
class Conflict:
    conflict_id: str
    fact_a: str
    fact_b: str
    artifact_a: str
    artifact_b: str
    kind: str
    score: float
    detected_at: datetime
    domain_a: str = ""
    domain_b: str = ""
    status: Literal["OPEN", "RESOLVED", "ESCALATED", "SUPPRESSED"] = "OPEN"

    def __post_init__(self) -> None:
        _check_unit("score", self.score)

    @property
    def cross_domain(self) -> bool:
        return bool(self.domain_a and self.domain_b and self.domain_a != self.domain_b)


@dataclass(frozen=True)
class Supersession:
    """Disjoint validity intervals ⇒ succession, not conflict (handoff §7 L3 step 2)."""
    newer_fact: str
    older_fact: str
    t_boundary: datetime


@dataclass(frozen=True)
class Resolution:
    conflict_id: str
    winner_fact: Optional[str]
    loser_fact: Optional[str]
    margin: float
    rationale: Dict[str, float]
    resolved_by: Literal["AUTO", "PRECEDENT", "HUMAN", "ESCALATED"]
    resolved_at: datetime


@dataclass(frozen=True)
class ResolutionDirective:
    """What the resolution policy hands to the optimiser for one conflict.
    Constraints, not actions — the optimiser decides."""
    conflict_id: str
    policy: Literal["AUTO_REWRITE", "AUTO_SUPPRESS", "PRECEDENT", "ESCALATE"]
    winner_artifact: Optional[str]
    loser_artifact: Optional[str]
    forbid_update: Tuple[str, ...] = ()     # artifacts where UPDATE is infeasible
    forbid_retain: Tuple[str, ...] = ()     # loser may not be left serving (hard)
    winning_value: Optional[str] = None


@dataclass(frozen=True)
class TrustScore:
    artifact_id: str
    value: float
    components: Dict[str, float]

    def __post_init__(self) -> None:
        _check_unit("trust", self.value)


# ─────────────────────────────── change & impact ───────────────────────────────
@dataclass(frozen=True)
class ChangeEvent:
    event_id: str
    source_artifact_id: str
    change_type: str
    new_content_hash: str
    detected_at: datetime

    def __post_init__(self) -> None:
        if self.change_type not in ("CREATE", "UPDATE", "DELETE"):
            raise ValueError(f"unknown change_type {self.change_type!r}")


@dataclass
class ImpactEstimate:
    """Compatibility shim — in the team repo import from p2_estimation.models."""
    change_event_id: str
    artifact_id: str
    artifact_type: str
    impact_score: float
    confidence: float
    estimator: str
    evidence: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _check_unit("impact_score", self.impact_score)
        _check_unit("confidence", self.confidence)
        if self.artifact_type not in ARTIFACT_TYPES:
            raise ValueError(f"unknown artifact_type {self.artifact_type!r}")


@dataclass(frozen=True)
class AggregatedImpact:
    artifact_id: str
    artifact_type: str
    impact: float
    confidence: float
    agreement: float          # 1 - normalised variance across estimators


# ─────────────────────────────── plans & memory ───────────────────────────────
@dataclass(frozen=True)
class MaintenancePlan:
    artifact_id: str
    action: str
    reason: str
    cost: float
    expected_efficacy: float
    trust: float
    conflicts_addressed: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.action not in ACTIONS:
            raise ValueError(f"unknown action {self.action!r}")


@dataclass(frozen=True)
class SolveReport:
    status: Literal["OPTIMAL", "FEASIBLE", "RELAXED", "GREEDY"]
    backend: str
    relaxations: Tuple[str, ...]
    objective: float
    total_cost: float
    unresolved_exposure: float
    wall_seconds: float
