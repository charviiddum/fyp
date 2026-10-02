"""
p1_data/executor.py — applies a MaintenancePlan to the store (handoff §7 L7).

Owner: P1.
  * Write-ahead journal: (idempotency_key, artifact, action, before_hash, after_hash, ts)
    written BEFORE each mutation; doubles as episodic-memory persistence.
  * Topological order over DERIVED_FROM / EMBEDS: chunks before their embeddings.
  * Idempotency key = (change_event_id, artifact_id, action).
  * INVALIDATE sets retrievable=False and t_invalid on the artifact's facts.
    Nothing is ever deleted.
  * UPDATE re-extracts facts from the rewritten text, so the new value is visible to
    later audits and truth discovery (first increment omitted this: the rewritten
    chunk silently dropped out of the fact graph).
  * rollback(event_id) restores content, retrievability, embedding vectors and facts.
    Facts invalidated by an action are RE-ASSERTED as new records (new fact_id, new
    t_created) rather than edited, so invalidate-never-delete still holds and the
    history shows "invalidated at T1, re-asserted at T2". Facts added by an action are
    invalidated at rollback time.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import replace
from datetime import datetime
from typing import Callable, Dict, List, Optional, Sequence

import networkx as nx
import numpy as np

from contracts.models import Fact, MaintenancePlan
from p1_data.graph_store import BiTemporalGraph, content_hash
from p1_data.memory import EpisodicLog


class HashingEmbedder:
    """Deterministic offline stand-in for bge-small-en-v1.5 (handoff §8.2).
    Signed feature hashing of unigrams+bigrams. Used ONLY so tests and the demo
    run without model downloads; never report retrieval results with it."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def __call__(self, text: str) -> np.ndarray:
        toks = re.findall(r"[a-z0-9$]+", text.lower())
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        v = np.zeros(self.dim, np.float32)
        for f in feats:
            h = int(hashlib.md5(f.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
        n = np.linalg.norm(v)
        return v / n if n else v


class Executor:
    def __init__(self, graph: BiTemporalGraph, log: EpisodicLog,
                 embed: Optional[Callable[[str], np.ndarray]] = None,
                 rewrite: Optional[Callable[[str, str, str], str]] = None,
                 extractor=None, regenerator=None):
        self.g, self.log = graph, log
        self.embed = embed or HashingEmbedder()
        self.rewrite = rewrite or replace_value
        self.extractor = extractor
        self.regenerator = regenerator          # step 9: REBUILD of GENERATED artifacts
        self._done: set = set()

    def order(self, plans: Sequence[MaintenancePlan]) -> List[MaintenancePlan]:
        ids = {p.artifact_id for p in plans}
        dag = nx.DiGraph()
        dag.add_nodes_from(sorted(ids))
        for e in self.g.edges("EMBEDS") + self.g.edges("DERIVED_FROM"):
            # EMBEDS: chunk -> embedding ; DERIVED_FROM: derived -> source (source first)
            a, b = (e.src, e.dst) if e.edge_type == "EMBEDS" else (e.dst, e.src)
            if a in ids and b in ids:
                dag.add_edge(a, b)
        by_id = {p.artifact_id: p for p in plans}
        return [by_id[a] for a in nx.lexicographical_topological_sort(dag)]

    def apply(self, event_id: str, plans: Sequence[MaintenancePlan], at: datetime,
              new_values: Optional[Dict[str, tuple]] = None) -> List[dict]:
        """new_values: artifact_id -> (old_value_str, new_value_str) for UPDATE."""
        new_values = new_values or {}
        journal = []
        for p in self.order(plans):
            key = (event_id, p.artifact_id, p.action)
            if key in self._done or p.action == "RETAIN":
                continue
            node = self.g.get_node(p.artifact_id)
            before = {"content": node.content, "hash": node.content_hash, "retrievable": node.retrievable}
            entry = {"key": list(key), "artifact": p.artifact_id, "action": p.action,
                     "before_hash": node.content_hash, "before": before, "ts": at.isoformat(),
                     "facts_invalidated": [], "facts_added": [], "old_vector": None}
            vec = self.g.get_embedding(p.artifact_id)
            if vec is not None and p.action in ("RE_EMBED", "REBUILD", "INVALIDATE"):
                entry["old_vector"] = [float(v) for v in vec]
            self.log.append("WAL", at, entry)                  # write-ahead
            if p.action == "UPDATE":
                old, new = new_values.get(p.artifact_id, (None, None))
                if new is None:
                    raise ValueError(f"UPDATE on {p.artifact_id} without a target value")
                text = rewrite_by_fact(node.content, self.g.facts_for(p.artifact_id), old, new)
                if text is None:                                   # no located fact: surface fallback
                    text = self.rewrite(node.content, old, new)
                if text == node.content:
                    raise ValueError(f"UPDATE on {p.artifact_id} changed nothing ({old} -> {new}); "
                                     f"refusing to report a repair that did not happen")
                self.g.update_node_content(p.artifact_id, text, at)
                for f in self.g.facts_for(p.artifact_id):
                    if f.value_type != "TEXT" and _same_value(f.value, old):
                        self.g.invalidate_fact(f.fact_id, at)
                        entry["facts_invalidated"].append(f.fact_id)
                entry["facts_added"] = self._reextract(p.artifact_id, text, at, event_id, entry["facts_invalidated"])
            elif p.action == "REBUILD" and node.artifact_type == "GENERATED":
                if self.regenerator is None:
                    raise ValueError(f"REBUILD of {p.artifact_id} without a regenerator: refusing a repair that "
                                     f"cannot happen")
                text = self.regenerator(p.artifact_id, self.g)
                if not text or text == node.content:
                    raise ValueError(f"REBUILD of {p.artifact_id} regenerated nothing new")
                for f in self.g.facts_for(p.artifact_id):
                    self.g.invalidate_fact(f.fact_id, at)
                    entry["facts_invalidated"].append(f.fact_id)
                self.g.update_node_content(p.artifact_id, text, at)
                entry["facts_added"] = self._reextract(p.artifact_id, text, at, event_id, entry["facts_invalidated"])
                self.g.set_retrievable(p.artifact_id, True)
            elif p.action in ("RE_EMBED", "REBUILD"):
                src = self._embedded_chunk(p.artifact_id)
                if src:
                    self.g.set_embedding(p.artifact_id, self.embed(self.g.get_node(src).content))
                self.g.set_retrievable(p.artifact_id, True)
            elif p.action == "INVALIDATE":
                self.g.set_retrievable(p.artifact_id, False)
                for f in self.g.facts_for(p.artifact_id):
                    self.g.invalidate_fact(f.fact_id, at)
                    entry["facts_invalidated"].append(f.fact_id)
            after = self.g.get_node(p.artifact_id)
            entry["after_hash"] = after.content_hash
            self.log.append("APPLIED", at, entry)
            journal.append(entry)
            self._done.add(key)
        return journal

    def rollback(self, event_id: str, at: datetime) -> int:
        n = 0
        for r in reversed(self.log.records("APPLIED")):
            e = r["payload"]
            if e["key"][0] != event_id or tuple(e["key"]) not in self._done:
                continue
            aid, b = e["artifact"], e["before"]
            node = self.g.get_node(aid)
            if node.content != b["content"]:
                self.g.update_node_content(aid, b["content"], at)
            self.g.set_retrievable(aid, b["retrievable"])
            if e.get("old_vector") is not None:
                self.g.set_embedding(aid, np.asarray(e["old_vector"], np.float32))
            for fid in e.get("facts_added", []):
                self.g.invalidate_fact(fid, at)
            reasserted = []
            for fid in e.get("facts_invalidated", []):
                old = self.g.get_fact(fid)
                new_id = f"{fid}~rb{r['seq']}"
                if not self.g.has_fact(new_id):
                    self.g.add_fact(replace(old, fact_id=new_id, t_invalid=None, t_created=at))
                    reasserted.append(new_id)
            self.log.append("ROLLBACK", at, {"key": e["key"], "reasserted": reasserted})
            self._done.discard(tuple(e["key"]))
            n += 1
        return n

    def _reextract(self, aid: str, text: str, at: datetime, event_id: str, replaced: List[str]) -> List[str]:
        """Assert facts from the rewritten text. Keeps the replaced facts' world-time start
        only if the extractor finds no effective date (the rewrite is a correction of a
        copy, so it becomes valid now)."""
        if self.extractor is None:
            return []
        node = self.g.get_node(aid)
        added = []
        for f in self.extractor.extract(text, artifact_id=aid, source_id=node.source_id, domain=node.domain,
                                        t_created=at, t_valid=at):
            if f.value_type == "TEXT":
                continue
            fid = f"{f.fact_id}@{event_id}"
            if not self.g.has_fact(fid):
                self.g.add_fact(replace(f, fact_id=fid))
                added.append(fid)
        return added

    def _embedded_chunk(self, emb_id: str) -> Optional[str]:
        for e in self.g.neighbors(emb_id, edge_types=["EMBEDS"], direction="in"):
            return e.src
        return None


def _same_value(a: str, b: Optional[str]) -> bool:
    return b is not None and a.strip().lower() == b.strip().lower()


_NUM = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")


def rewrite_by_fact(text: str, facts, old: Optional[str], new: str) -> Optional[str]:
    """Rewrite the number inside the SPAN of the fact whose value is `old`, keeping the
    surface unit: '2s' with canonical 2000 ms -> new 10000 ms is written as '10s'.
    Fixes the increment-1..4 bug where UPDATE only handled '$500'-style currency and
    silently did nothing for '500 ms', '1200 rps', '30 days'. Returns None if no fact
    with that value (and a usable span) is found."""
    if old is None:
        return None
    target = next((f for f in facts if f.value_type == "NUMERIC" and f.value.strip().lower() == old.strip().lower()
                   and f.span[1] > f.span[0] and f.span[1] <= len(text)), None)
    if target is None or target.numeric_value is None:
        return _rewrite_entity(text, facts, old, new)
    lo, hi = target.span
    surface = text[lo:hi]
    m = _NUM.search(surface)
    if not m:
        return None
    orig = m.group(0)
    old_surface = float(orig.replace(",", ""))
    ratio = old_surface / target.numeric_value if target.numeric_value else 1.0
    try:
        new_canonical = float(new.split()[0])
    except (ValueError, IndexError):
        return None
    val = new_canonical * ratio
    decimals = len(orig.split(".")[1]) if "." in orig else (0 if abs(val - round(val)) < 1e-9 else 2)
    new_num = f"{val:,.{decimals}f}" if "," in orig else f"{val:.{decimals}f}"
    return text[:lo] + surface[:m.start()] + new_num + surface[m.end():] + text[hi:]


def _rewrite_entity(text: str, facts, old: str, new: str) -> Optional[str]:
    """Non-numeric (entity / categorical) values, e.g. TemporalWiki 'head of government: A -> B' (step 8).
    Replaces `old` INSIDE the span of the fact that states it — never a coincidental mention elsewhere in the
    chunk. Before this, UPDATE of an entity value was a no-op and the executor (correctly) refused it."""
    o = old.strip().lower()
    for f in facts:
        if f.value_type in ("NUMERIC", "TEXT") or f.value.strip().lower() != o:
            continue
        lo, hi = f.span if f.span and f.span[1] > f.span[0] and f.span[1] <= len(text) else (0, len(text))
        seg = text[lo:hi]
        m = re.search(re.escape(old.strip()), seg, re.I)
        if m:
            return text[:lo] + seg[:m.start()] + new + seg[m.end():] + text[hi:]
    return None


def replace_value(text: str, old: Optional[str], new: str) -> str:
    """Deterministic surface rewrite for NUMERIC currency facts ('500 USD' -> '$750').
    A production system would use a templated or constrained rewrite; LLM free
    rewriting is deliberately avoided (determinism, handoff §8.2)."""
    def num(v: str) -> str:
        return v.split()[0]
    if old is None:
        return text
    o, n = num(old), num(new)
    pat = re.compile(rf"(\$\s?){re.escape(o)}(?!\d|\.\d)|(?<![\d.]){re.escape(o)}(\s?(?:USD|dollars))", re.I)
    out, k = pat.subn(lambda m: (m.group(1) or "") + n + (m.group(2) or ""), text)
    return out if k else text
