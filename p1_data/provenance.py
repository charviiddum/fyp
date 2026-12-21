"""
p1_data/provenance.py — claim-level provenance records and a deterministic edit generator (Phase 2, P2-1).

Owner: P1. Phase 1 knows only WHICH SOURCE an artifact lives in. Claim-level trust (P2-7) also needs WHO wrote it,
in which ROLE, through which CHANNEL, and whether it was COPIED from another artifact or stated independently —
copying one claim into five chats is one confirmation, not five (Dong, Berti-Equille & Srivastava, PVLDB 2009).
The provenance model follows W3C PROV-DM's core: an artifact (entity) wasGeneratedBy an edit (activity)
wasAssociatedWith an author (agent), and wasDerivedFrom a parent artifact when copied.

EnterpriseRAG-Bench has no edit history, so the generator SIMULATES authors and edits from config/provenance.yaml.
The config is the hidden world: estimators read ProvenanceLog records only, never the config's error rates.

Records are append-only (invalidate, never delete — same invariant as the bi-temporal graph).
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import yaml

CONFIG = Path(__file__).resolve().parent.parent / "config" / "provenance.yaml"
EDIT_KINDS = ("CREATE", "EDIT", "COPY", "PARAPHRASE", "REFORMAT", "EMBED_COPY")
COPY_KINDS = frozenset({"COPY", "PARAPHRASE", "REFORMAT", "EMBED_COPY"})


@dataclass(frozen=True)
class Author:
    author_id: str
    role: str
    source_id: str


@dataclass(frozen=True)
class EditRecord:
    """One write to one artifact. `parent` is set iff the content was derived from another artifact."""
    edit_id: str
    artifact_id: str
    author_id: str
    role: str
    source_id: str
    channel: str
    kind: str
    at: datetime
    parent: Optional[str] = None
    claim_key: Optional[Tuple[str, str]] = None
    value: Optional[str] = None

    def __post_init__(self) -> None:
        if self.kind not in EDIT_KINDS:
            raise ValueError(f"unknown edit kind {self.kind!r}")
        if (self.kind in COPY_KINDS) != (self.parent is not None):
            raise ValueError(f"{self.kind} edit must {'have' if self.kind in COPY_KINDS else 'not have'} a parent")


class ProvenanceLog:
    """Append-only edit log with lineage queries."""

    def __init__(self) -> None:
        self._edits: List[EditRecord] = []
        self._by_artifact: Dict[str, List[int]] = {}

    def __len__(self) -> int:
        return len(self._edits)

    def append(self, r: EditRecord) -> None:
        if r.parent is not None and r.parent == r.artifact_id:
            raise ValueError("an artifact cannot be derived from itself")
        self._by_artifact.setdefault(r.artifact_id, []).append(len(self._edits))
        self._edits.append(r)

    def history(self, artifact_id: str) -> List[EditRecord]:
        return [self._edits[i] for i in self._by_artifact.get(artifact_id, [])]

    def last(self, artifact_id: str) -> Optional[EditRecord]:
        h = self.history(artifact_id)
        return h[-1] if h else None

    def parent_of(self, artifact_id: str) -> Optional[str]:
        for r in reversed(self.history(artifact_id)):
            if r.parent is not None:
                return r.parent
        return None

    def origin_of(self, artifact_id: str, max_depth: int = 32) -> str:
        """Root of the copy chain (an artifact nobody copied it from)."""
        cur, seen = artifact_id, set()
        for _ in range(max_depth):
            p = self.parent_of(cur)
            if p is None or p in seen:
                return cur
            seen.add(cur)
            cur = p
        return cur

    def copies_of(self, artifact_id: str) -> Set[str]:
        """Every artifact whose copy chain passes through artifact_id (transitive)."""
        children: Dict[str, Set[str]] = {}
        for r in self._edits:
            if r.parent is not None:
                children.setdefault(r.parent, set()).add(r.artifact_id)
        out, stack = set(), [artifact_id]
        while stack:
            for c in children.get(stack.pop(), ()):
                if c not in out:
                    out.add(c)
                    stack.append(c)
        return out

    def independent_groups(self, artifacts: Iterable[str]) -> Dict[str, Set[str]]:
        """Group artifacts by copy-chain origin: each group is ONE independent piece of evidence."""
        groups: Dict[str, Set[str]] = {}
        for a in artifacts:
            groups.setdefault(self.origin_of(a), set()).add(a)
        return groups

    def records(self) -> List[EditRecord]:
        return list(self._edits)

    def save(self, path: Path) -> None:
        with open(path, "w") as fh:
            for r in self._edits:
                d = asdict(r)
                d["at"] = r.at.isoformat()
                fh.write(json.dumps(d, sort_keys=True) + "\n")

    @classmethod
    def load(cls, path: Path) -> "ProvenanceLog":
        log = cls()
        with open(path) as fh:
            for line in fh:
                d = json.loads(line)
                d["at"] = datetime.fromisoformat(d["at"])
                d["claim_key"] = tuple(d["claim_key"]) if d.get("claim_key") else None
                log.append(EditRecord(**d))
        return log


@dataclass
class ProvenanceConfig:
    roles: Dict[str, Dict[str, float]]
    source_roles: Dict[str, Dict[str, float]]
    authors_per_role: int = 6

    @classmethod
    def load(cls, path: Path = CONFIG) -> "ProvenanceConfig":
        d = yaml.safe_load(Path(path).read_text())
        cfg = cls(d["roles"], d["source_roles"], int(d.get("authors_per_role", 6)))
        for src, mix in cfg.source_roles.items():
            bad = set(mix) - set(cfg.roles)
            if bad:
                raise ValueError(f"source {src} uses undefined roles {bad}")
        return cfg


class EditGenerator:
    """Deterministic author/edit simulation. Same seed -> same authors, same records."""

    def __init__(self, cfg: Optional[ProvenanceConfig] = None, *, seed: int = 0,
                 channels: Optional[Dict[str, str]] = None):
        self.cfg = cfg or ProvenanceConfig.load()
        self.rng = random.Random(seed)
        self.channels = channels or {}
        self._n = 0

    def author(self, source_id: str, role: Optional[str] = None) -> Author:
        mix = self.cfg.source_roles.get(source_id) or {"external": 1.0}
        if role is None:
            roles, w = zip(*sorted(mix.items()))
            role = self.rng.choices(roles, weights=w)[0]
        k = self.rng.randrange(self.cfg.authors_per_role)
        aid = "u_" + hashlib.sha1(f"{source_id}:{role}:{k}".encode()).hexdigest()[:8]
        return Author(aid, role, source_id)

    def record(self, log: ProvenanceLog, artifact_id: str, source_id: str, kind: str, at: datetime, *,
               parent: Optional[str] = None, author: Optional[Author] = None, role: Optional[str] = None,
               claim_key=None, value: Optional[str] = None) -> EditRecord:
        a = author or self.author(source_id, role)
        self._n += 1
        r = EditRecord(f"ed_{self._n:06d}", artifact_id, a.author_id, a.role, source_id,
                       self.channels.get(source_id, source_id), kind, at, parent,
                       tuple(claim_key) if claim_key else None, value)
        log.append(r)
        return r

    def seed_corpus(self, graph, at: datetime, registry=None) -> ProvenanceLog:
        """A CREATE record per existing chunk (no lineage known for the original corpus)."""
        if registry is not None:
            self.channels = {**{s: registry.source(s).update_channel for s in self.cfg.source_roles
                                if registry.source(s) is not None}, **self.channels}
        log = ProvenanceLog()
        for n in sorted(graph.nodes("CHUNK"), key=lambda n: n.artifact_id):
            self.record(log, n.artifact_id, n.source_id, "CREATE", n.t_created or at)
        return log
