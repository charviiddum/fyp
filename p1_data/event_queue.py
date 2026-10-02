"""
p1_data/event_queue.py — change-event queue (handoff §7 L4; diagram: "Kafka: in-process queue").

An append-only, offset-addressed log with consumer groups:
  * idempotent producer — an event key seen before is not appended again (re-detecting a change is harmless)
  * at-least-once consumption — a consumer commits the last offset it fully processed; anything after the
    committed offset is redelivered after a crash
  * replay — a group can be reset to any offset (re-run maintenance from a point in time)
Records are kept in memory; `dump` / `load` persist them as JSON lines.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class QueueRecord:
    offset: int
    key: str
    payload: Any


class EventQueue:
    def __init__(self):
        self._log: List[QueueRecord] = []
        self._keys: set = set()
        self._committed: Dict[str, int] = {}

    def __len__(self) -> int:
        return len(self._log)

    def publish(self, key: str, payload: Any) -> Optional[int]:
        """Returns the new offset, or None if the key was already published (idempotent producer)."""
        if key in self._keys:
            return None
        rec = QueueRecord(len(self._log), key, payload)
        self._log.append(rec)
        self._keys.add(key)
        return rec.offset

    def poll(self, group: str, max_records: int = 100) -> List[QueueRecord]:
        start = self._committed.get(group, -1) + 1
        return self._log[start:start + max_records]

    def commit(self, group: str, offset: int) -> None:
        if offset < self._committed.get(group, -1):
            raise ValueError("cannot commit backwards; use seek() to replay")
        self._committed[group] = offset

    def seek(self, group: str, offset: int) -> None:
        """Replay: the next poll starts at `offset`."""
        self._committed[group] = offset - 1

    def lag(self, group: str) -> int:
        return len(self._log) - (self._committed.get(group, -1) + 1)

    def dump(self, path, encode=lambda p: p) -> None:
        with Path(path).open("w") as fh:
            for r in self._log:
                fh.write(json.dumps({"offset": r.offset, "key": r.key, "payload": encode(r.payload)}, default=str) + "\n")

    @classmethod
    def load(cls, path, decode=lambda p: p) -> "EventQueue":
        q = cls()
        for line in Path(path).read_text().splitlines():
            d = json.loads(line)
            q.publish(d["key"], decode(d["payload"]))
        return q
