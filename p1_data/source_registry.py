"""
p1_data/source_registry.py — loads config/sources.yaml, domains.yaml, costs.yaml.

Owner: P1. Implements handoff §5.4 (source registry) and §6 (domain profiles).
The stricter-profile rule for cross-domain conflicts is a project design
decision, not literature-backed ([DESIGN — no citation], handoff §14 Q4).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, Iterable, Optional

import yaml

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"


@dataclass(frozen=True)
class SourceInfo:
    source_id: str
    type: str
    authority_tier: int
    domain: str
    criticality: float
    default_reliability: float
    update_channel: str = ""

    @property
    def authority(self) -> float:
        """Map tier 1..5 to [1.0, 0.2]. Tier is ordinal; this linear map is a
        stated assumption, refit implicitly by the priority-resolver weights."""
        return max(0.0, min(1.0, 1.0 - 0.2 * (self.authority_tier - 1)))


@dataclass(frozen=True)
class DomainProfile:
    name: str
    tau: float
    gamma: float
    criticality: float
    recency_lambda: float
    min_trust_to_update: float
    auto_resolve_min_margin: float
    escalate_below_margin: float
    owner: str

    def stricter(self, other: "DomainProfile") -> "DomainProfile":
        """Cross-domain rule: take the more conservative value of every knob."""
        return replace(
            self,
            name=f"{self.name}+{other.name}",
            tau=max(self.tau, other.tau),
            gamma=max(self.gamma, other.gamma),
            criticality=max(self.criticality, other.criticality),
            recency_lambda=min(self.recency_lambda, other.recency_lambda),
            min_trust_to_update=max(self.min_trust_to_update, other.min_trust_to_update),
            auto_resolve_min_margin=max(self.auto_resolve_min_margin, other.auto_resolve_min_margin),
            escalate_below_margin=max(self.escalate_below_margin, other.escalate_below_margin),
            owner=f"{self.owner},{other.owner}",
        )


DEFAULT_PROFILE = DomainProfile(
    name="default", tau=0.85, gamma=0.90, criticality=0.5, recency_lambda=0.005,
    min_trust_to_update=0.6, auto_resolve_min_margin=0.15, escalate_below_margin=0.05,
    owner="kb-admins",
)


class Registry:
    def __init__(self, sources: Dict[str, SourceInfo], domains: Dict[str, DomainProfile],
                 costs: Dict[str, Dict[str, float]]):
        self.sources = sources
        self.domains = domains
        self.costs = costs

    # ---------------------------------------------------------------- loading
    @classmethod
    def load(cls, config_dir: Path = CONFIG_DIR) -> "Registry":
        src_raw = yaml.safe_load((config_dir / "sources.yaml").read_text())
        dom_raw = yaml.safe_load((config_dir / "domains.yaml").read_text())
        cost_raw = yaml.safe_load((config_dir / "costs.yaml").read_text())
        sources = {s["source_id"]: SourceInfo(
            source_id=s["source_id"], type=s["type"], authority_tier=int(s["authority_tier"]),
            domain=s["domain"], criticality=float(s["criticality"]),
            default_reliability=float(s["default_reliability"]),
            update_channel=s.get("update_channel", "")) for s in src_raw}
        domains = {name: DomainProfile(name=name, **vals) for name, vals in dom_raw.items()}
        cls._validate(sources, domains, cost_raw)
        return cls(sources, domains, cost_raw)

    @staticmethod
    def _validate(sources, domains, costs) -> None:
        for s in sources.values():
            if s.domain not in domains:
                raise ValueError(f"source {s.source_id} references unknown domain {s.domain}")
            if not 0 <= s.default_reliability <= 1:
                raise ValueError(f"{s.source_id}: default_reliability outside [0,1]")
        for d in domains.values():
            if d.escalate_below_margin > d.auto_resolve_min_margin:
                raise ValueError(f"{d.name}: escalate margin must be <= auto margin")
        for atype, row in costs.items():
            if row.get("RETAIN", 0.0) != 0.0:
                raise ValueError(f"{atype}: RETAIN must cost 0")

    # ---------------------------------------------------------------- queries
    def source(self, source_id: str) -> Optional[SourceInfo]:
        return self.sources.get(source_id)

    def profile(self, domain: str) -> DomainProfile:
        return self.domains.get(domain, DEFAULT_PROFILE)

    def profile_for(self, domains: Iterable[str]) -> DomainProfile:
        """Merge profiles with the stricter rule; used for cross-domain conflicts."""
        ds = [d for d in domains if d]
        if not ds:
            return DEFAULT_PROFILE
        prof = self.profile(ds[0])
        for d in ds[1:]:
            if d != prof.name:
                prof = prof.stricter(self.profile(d))
        return prof

    def cost(self, artifact_type: str, action: str) -> float:
        row = self.costs.get(artifact_type) or self.costs["CHUNK"]
        return float(row[action])

    def reliability_prior(self) -> Dict[str, float]:
        return {sid: s.default_reliability for sid, s in self.sources.items()}
