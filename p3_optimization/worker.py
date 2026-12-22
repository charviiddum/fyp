"""
p3_optimization/worker.py — the maintenance loop as a queue consumer (handoff §7 L4 -> L7).

For each queued DetectedChange: apply it to the store, plan maintenance (M6), execute the plan with the
write-ahead-journal executor, and only then commit the offset. A crash between steps redelivers the event
(at-least-once); the executor's idempotency keys make re-execution harmless.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Dict, List, Optional

from p1_data.executor import Executor


@dataclass
class WorkerStats:
    processed: int = 0
    by_type: Dict[str, int] = field(default_factory=dict)
    actions: Dict[str, int] = field(default_factory=dict)
    seconds: float = 0.0
    errors: List[str] = field(default_factory=list)


class MaintenanceWorker:
    def __init__(self, pipeline, queue, *, group: str = "maintenance", retrieval_log=(), plan_kw: Optional[dict] = None,
                 maintain: bool = True, on_planned: Optional[Callable] = None, index=None):
        """maintain=False applies changes only (the M0 baseline of a stream). index: a search index (BM25 /
        DenseIndex) kept in sync with the graph for every chunk the change or the plan touched."""
        self.index = index
        self.pipe, self.q, self.group = pipeline, queue, group
        self.log_rec, self.plan_kw, self.maintain = list(retrieval_log), dict(plan_kw or {}), maintain
        self.executor = Executor(pipeline.g, pipeline.log, extractor=pipeline.extractor,
                                 regenerator=getattr(pipeline, "regenerator", None))
        self.on_planned = on_planned
        self.stats = WorkerStats()

    def run(self, now: datetime, *, max_records: int = 1000, effective: Optional[datetime] = None) -> WorkerStats:
        t0 = time.perf_counter()
        for rec in self.q.poll(self.group, max_records):
            change = rec.payload
            try:
                self.pipe.apply_detected(change, effective or now, now)
                touched = {change.event.source_artifact_id}
                if self.maintain:
                    out = self.pipe.plan_change(change.event, now, self.log_rec, **self.plan_kw)
                    self.pipe.commit_linked_facts(out)
                    self.executor.apply(change.event.event_id, out.plans, now, out.new_values)
                    for p in out.plans:
                        if p.action != "RETAIN":
                            self.stats.actions[p.action] = self.stats.actions.get(p.action, 0) + 1
                            touched.add(p.artifact_id)
                    if self.on_planned:
                        self.on_planned(change, out)
                    if getattr(self.pipe, "ledger", None) is not None:
                        self.pipe.commit_ledger(out, sorted(touched), now)
                self._sync(touched)
            except Exception as e:                       # leave the offset uncommitted -> redelivered
                self.stats.errors.append(f"{rec.key}: {type(e).__name__}: {e}")
                break
            self.q.commit(self.group, rec.offset)
            self.stats.processed += 1
            t = change.event.change_type
            self.stats.by_type[t] = self.stats.by_type.get(t, 0) + 1
        self.stats.seconds += time.perf_counter() - t0
        return self.stats

    def _sync(self, ids) -> None:
        if getattr(self.pipe, "linker", None) is not None:
            self.pipe.linker.refresh(ids)
        if self.index is None:
            return
        g = self.pipe.g
        for a in ids:
            if not g.has_node(a) or g.get_node(a).artifact_type != "CHUNK":
                continue
            n = g.get_node(a)
            if n.retrievable:
                self.index.update(a, n.content)
            elif a in self.index:
                self.index.remove(a)
