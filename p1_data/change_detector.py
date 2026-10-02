"""
p1_data/change_detector.py — change detection (handoff §7 L4: "content hash + fact-level diff, emits
CREATE, UPDATE, DELETE"). Stand-in for a CDC tool such as Debezium (diagram: "Debezium: change simulator").

Compares two snapshots of chunk records and emits one DetectedChange per created, updated or deleted chunk.
Event ids are derived from (chunk id, new content hash), so diffing the same pair of snapshots twice yields
identical ids — the event queue then drops the duplicates (idempotent producer).

For UPDATEs the typed facts of the old and new text are diffed as well, so downstream consumers know WHICH
(subject, attribute) values changed, not just that bytes changed.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Dict, List, Mapping, Optional, Tuple

from contracts.models import ChangeEvent


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class ChunkRecord:
    content: str
    source_id: str
    domain: str
    parent: Optional[str] = None          # document id
    subject_hint: Optional[str] = None


@dataclass(frozen=True)
class FactDiff:
    added: Tuple[Tuple[str, str, str], ...] = ()        # (subject, attribute, value)
    removed: Tuple[Tuple[str, str, str], ...] = ()
    changed_keys: Tuple[Tuple[str, str], ...] = ()      # keys present before and after with a different value


@dataclass(frozen=True)
class DetectedChange:
    event: ChangeEvent
    record: Optional[ChunkRecord]          # the NEW record (None for DELETE)
    old_record: Optional[ChunkRecord]      # the OLD record (None for CREATE)
    fact_diff: FactDiff = field(default_factory=FactDiff)


def snapshot_from_graph(g, subject_hint: Optional[Callable[[str], Optional[str]]] = None) -> Dict[str, ChunkRecord]:
    """Retrievable chunks of a graph as a snapshot (parent document via PARENT_OF)."""
    out = {}
    for n in g.nodes("CHUNK", retrievable_only=True):
        out[n.artifact_id] = ChunkRecord(n.content, n.source_id, n.domain, n.artifact_id.split("#c")[0],
                                         subject_hint(n.artifact_id) if subject_hint else None)
    return out


class ChangeDetector:
    def __init__(self, extractor_factory: Optional[Callable[[], object]] = None):
        self.make_extractor = extractor_factory

    def _facts(self, rec: ChunkRecord, cid: str):
        if self.make_extractor is None or rec is None:
            return set()
        ex = self.make_extractor()
        return {(f.subject, f.attribute, f.value) for f in ex.extract(rec.content, artifact_id=cid,
                                                                      source_id=rec.source_id, domain=rec.domain,
                                                                      subject_hint=rec.subject_hint)
                if f.value_type != "TEXT"}

    def diff(self, old: Mapping[str, ChunkRecord], new: Mapping[str, ChunkRecord], at: datetime) -> List[DetectedChange]:
        out = []
        for cid in sorted(set(old) | set(new)):
            a, b = old.get(cid), new.get(cid)
            if a is not None and b is not None and content_hash(a.content) == content_hash(b.content):
                continue                                           # unchanged
            kind = "CREATE" if a is None else "DELETE" if b is None else "UPDATE"
            h = content_hash(b.content) if b is not None else "deleted"
            ev = ChangeEvent(f"det:{cid}:{h[:8]}", cid, kind, h, at)
            fa, fb = self._facts(a, cid), self._facts(b, cid)
            ka = {(s, at_): v for s, at_, v in fa}
            kb = {(s, at_): v for s, at_, v in fb}
            changed = tuple(sorted(k for k in ka.keys() & kb.keys() if ka[k] != kb[k]))
            out.append(DetectedChange(ev, b, a, FactDiff(tuple(sorted(fb - fa)), tuple(sorted(fa - fb)), changed)))
        return out
