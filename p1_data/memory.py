"""
p1_data/memory.py — maintenance memory (handoff §7 'Agent memory', novelty N5).

Owner: P1. Episodic / semantic / procedural split follows CoALA (Sumers et al.,
2023, arXiv:2309.02427). Semantic memory is the BiTemporalGraph itself; this
module holds the other two. Every store has a named consumer:
  EpisodicLog      -> HistoricalAccuracy term of Trust; point-in-time audit
  PrecedentStore   -> resolution policy (precedent replay)
  OscillationGuard -> resolution policy (force ESCALATE on flip-flopping facts)
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Deque, Dict, Iterable, List, Optional, Tuple


def _json_default(o):
    if isinstance(o, datetime):
        return o.isoformat()
    if is_dataclass(o):
        return asdict(o)
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(type(o))


class EpisodicLog:
    """Append-only JSONL. Nothing is ever rewritten; reads filter by time."""

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path else None
        self._mem: List[dict] = []
        if self.path and self.path.exists():
            self._mem = [json.loads(l) for l in self.path.read_text().splitlines() if l.strip()]

    def append(self, kind: str, at: datetime, payload) -> dict:
        rec = {"seq": len(self._mem), "kind": kind, "at": at.isoformat(),
               "payload": json.loads(json.dumps(payload, default=_json_default))}
        self._mem.append(rec)
        if self.path:
            with self.path.open("a") as fh:
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
        return rec

    def records(self, kind: Optional[str] = None, until: Optional[datetime] = None) -> List[dict]:
        return [r for r in self._mem if (kind is None or r["kind"] == kind)
                and (until is None or datetime.fromisoformat(r["at"]) <= until)]

    def historical_accuracy(self, source_id: str, prior: float = 0.5, strength: float = 4.0) -> float:
        """Beta-smoothed share of past FEEDBACK records where actions based on this
        source improved the oracle. Cold start returns the prior (handoff §13 risk)."""
        good = bad = 0
        for r in self.records("FEEDBACK"):
            p = r["payload"]
            if p.get("evidence_source") == source_id:
                good += int(p.get("improved", False))
                bad += int(not p.get("improved", False))
        return (good + prior * strength) / (good + bad + strength)


@dataclass
class Precedent:
    signature: Tuple
    outcomes: Counter = field(default_factory=Counter)   # policy -> count

    @property
    def support(self) -> int:
        return sum(self.outcomes.values())

    @property
    def top(self) -> Tuple[str, float]:
        pol, n = sorted(self.outcomes.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        return pol, n / self.support

    @property
    def entropy(self) -> float:
        n = self.support
        return -sum((c / n) * math.log2(c / n) for c in self.outcomes.values() if c)


class PrecedentStore:
    def __init__(self, min_support: int = 3, min_agreement: float = 0.8):
        self.min_support, self.min_agreement = min_support, min_agreement
        self._p: Dict[Tuple, Precedent] = {}
        self.lookups = 0
        self.hits = 0

    def record(self, signature: Tuple, policy: str) -> None:
        self._p.setdefault(signature, Precedent(signature)).outcomes[policy] += 1

    def lookup(self, signature: Tuple) -> Optional[str]:
        self.lookups += 1
        p = self._p.get(signature)
        if p and p.support >= self.min_support:
            pol, agree = p.top
            if agree >= self.min_agreement:
                self.hits += 1
                return pol
        return None

    @property
    def hit_rate(self) -> float:
        return self.hits / self.lookups if self.lookups else 0.0

    def mean_entropy(self) -> float:
        ps = list(self._p.values())
        return sum(p.entropy for p in ps) / len(ps) if ps else 0.0


class OscillationGuard:
    """Counts winner flips per fact key over the last `window` resolutions."""

    def __init__(self, window: int = 10, max_flips: int = 2):
        self.window, self.max_flips = window, max_flips
        self._hist: Dict[Tuple[str, str], Deque[str]] = defaultdict(lambda: deque(maxlen=window))

    def observe(self, key: Tuple[str, str], winning_value: str) -> None:
        self._hist[key].append(winning_value)

    def flips(self, key: Tuple[str, str]) -> int:
        h = list(self._hist.get(key, ()))
        return sum(1 for a, b in zip(h, h[1:]) if a != b)

    def unstable(self, key: Tuple[str, str]) -> bool:
        return self.flips(key) > self.max_flips
