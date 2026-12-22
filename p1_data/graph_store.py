"""
p1_data/graph_store.py — Bi-temporal fact graph + GraphClient v2 (handoff §7 L2).

Owner: P1. This is the dependency everything else waits on (handoff §12,
"biggest schedule risk"): TRACE needs typed/weighted edges, the audit needs
as_of to tell SUPERSEDES from CONTRADICTS, and the priority resolver needs
world-time t_valid for recency.

Temporal model follows Zep/Graphiti (Rasmussen et al., 2025, arXiv:2501.13956):
  system time  t_created / t_expired  — when the system learned / unlearned it
  world time   t_valid   / t_invalid  — when it was actually true
Invariant: invalidate, never delete. `purge()` does not exist on purpose.

Prototype backend: NetworkX MultiDiGraph in memory, SQLite for persistence.
Target backend (Neo4j + APOC) is a documented substitution, not built.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Literal, Optional, Protocol, Sequence, Tuple

import networkx as nx
import numpy as np

from contracts.models import EDGE_TYPES, Claim, Edge, Fact, Node

Direction = Literal["in", "out", "both"]


class GraphClient(Protocol):
    """v2 interface — widened from the inherited get_candidates()/get_embedding()."""
    def get_node(self, artifact_id: str) -> Node: ...
    def neighbors(self, artifact_id: str, *, edge_types: Optional[Sequence[str]] = None,
                  direction: Direction = "both", as_of: Optional[datetime] = None) -> List[Edge]: ...
    def get_embedding(self, artifact_id: str) -> Optional[np.ndarray]: ...
    def facts_for(self, artifact_id: str, as_of: Optional[datetime] = None) -> List[Fact]: ...
    def add_edge(self, e: Edge) -> None: ...
    def invalidate_edge(self, edge_id: str, t_invalid: datetime) -> None: ...
    def snapshot(self, as_of: datetime) -> "GraphView": ...


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _dt(s: Optional[str]) -> Optional[datetime]:
    return datetime.fromisoformat(s) if s else None


def _iso(d: Optional[datetime]) -> Optional[str]:
    return d.isoformat() if d else None


class BiTemporalGraph:
    """Implements GraphClient. All reads accept as_of; writes never delete."""

    def __init__(self) -> None:
        self._g = nx.MultiDiGraph()
        self._edges: Dict[str, Edge] = {}
        self._facts: Dict[str, Fact] = {}
        self._facts_by_artifact: Dict[str, List[str]] = {}
        self._emb: Dict[str, np.ndarray] = {}
        self._node_history: Dict[str, List[Node]] = {}   # every content version kept
        self._claims: Dict[str, List[Claim]] = {}        # claim ledger: every version of every row

    # ─────────────────────────────── nodes ───────────────────────────────
    def add_node(self, node: Node) -> None:
        if node.artifact_id in self._g and self._g.nodes[node.artifact_id].get("node") is not None:
            raise ValueError(f"node {node.artifact_id} exists; use update_node_content")
        if not node.content_hash and node.content:
            node = replace(node, content_hash=content_hash(node.content))
        self._g.add_node(node.artifact_id, node=node)
        self._node_history.setdefault(node.artifact_id, []).append(node)

    def get_node(self, artifact_id: str) -> Node:
        try:
            return self._g.nodes[artifact_id]["node"]
        except KeyError as exc:
            raise KeyError(f"unknown artifact {artifact_id}") from exc

    def has_node(self, artifact_id: str) -> bool:
        return artifact_id in self._g

    def nodes(self, artifact_type: Optional[str] = None, *, retrievable_only: bool = False) -> List[Node]:
        out = []
        for _, data in self._g.nodes(data=True):
            n: Node = data["node"]
            if artifact_type and n.artifact_type != artifact_type:
                continue
            if retrievable_only and not n.retrievable:
                continue
            out.append(n)
        return out

    def update_node_content(self, artifact_id: str, new_content: str, at: datetime) -> Node:
        """Content update keeps the old version in history (point-in-time audit)."""
        old = self.get_node(artifact_id)
        new = replace(old, content=new_content, content_hash=content_hash(new_content),
                      t_created=at, retrievable=True)
        self._g.nodes[artifact_id]["node"] = new
        self._node_history[artifact_id].append(new)
        return new

    def set_retrievable(self, artifact_id: str, flag: bool) -> None:
        self._g.nodes[artifact_id]["node"] = replace(self.get_node(artifact_id), retrievable=flag)

    def content_versions(self, artifact_id: str) -> List[str]:
        """Every text this artifact has had, oldest first."""
        return [n.content for n in self._node_history.get(artifact_id, [])]

    def node_as_of(self, artifact_id: str, as_of: datetime) -> Optional[Node]:
        versions = [v for v in self._node_history.get(artifact_id, [])
                    if v.t_created is None or v.t_created <= as_of]
        return versions[-1] if versions else None

    # ─────────────────────────────── edges ───────────────────────────────
    def add_edge(self, e: Edge) -> None:
        if e.edge_id in self._edges:
            raise ValueError(f"edge {e.edge_id} exists")
        for end in (e.src, e.dst):
            if end not in self._g:
                raise KeyError(f"edge {e.edge_id} references unknown node {end}")
        self._edges[e.edge_id] = e
        self._g.add_edge(e.src, e.dst, key=e.edge_id)

    def get_edge(self, edge_id: str) -> Edge:
        return self._edges[edge_id]

    def invalidate_edge(self, edge_id: str, t_invalid: datetime) -> None:
        e = self._edges[edge_id]
        if e.t_invalid is not None and e.t_invalid <= t_invalid:
            return   # idempotent
        self._edges[edge_id] = replace(e, t_invalid=t_invalid)

    def expire_edge(self, edge_id: str, t_expired: datetime) -> None:
        """System-time retraction (we learned the edge was wrongly recorded)."""
        self._edges[edge_id] = replace(self._edges[edge_id], t_expired=t_expired)

    def neighbors(self, artifact_id: str, *, edge_types: Optional[Sequence[str]] = None,
                  direction: Direction = "both", as_of: Optional[datetime] = None) -> List[Edge]:
        if edge_types is not None:
            bad = set(edge_types) - set(EDGE_TYPES)
            if bad:
                raise ValueError(f"unknown edge types {bad}")
        keys: List[str] = []
        if direction in ("out", "both"):
            keys += [k for _, _, k in self._g.out_edges(artifact_id, keys=True)]
        if direction in ("in", "both"):
            keys += [k for _, _, k in self._g.in_edges(artifact_id, keys=True)]
        out = []
        for k in keys:
            e = self._edges[k]
            if edge_types is not None and e.edge_type not in edge_types:
                continue
            if not e.valid_at(as_of):
                continue
            out.append(e)
        return sorted(out, key=lambda e: e.edge_id)   # deterministic order

    def edges(self, edge_type: Optional[str] = None, as_of: Optional[datetime] = None) -> List[Edge]:
        return sorted((e for e in self._edges.values()
                       if (edge_type is None or e.edge_type == edge_type) and e.valid_at(as_of)),
                      key=lambda e: e.edge_id)

    # Inherited-interface adapter so old P2/P3 code keeps working during migration.
    def get_candidates(self, artifact_id: str) -> List[str]:
        return sorted({e.dst if e.src == artifact_id else e.src
                       for e in self.neighbors(artifact_id)})

    # ─────────────────────────────── facts ───────────────────────────────
    def add_fact(self, f: Fact) -> None:
        if f.fact_id in self._facts:
            raise ValueError(f"fact {f.fact_id} exists")
        self._facts[f.fact_id] = f
        self._facts_by_artifact.setdefault(f.artifact_id, []).append(f.fact_id)

    def get_fact(self, fact_id: str) -> Fact:
        return self._facts[fact_id]

    def has_fact(self, fact_id: str) -> bool:
        return fact_id in self._facts

    def invalidate_fact(self, fact_id: str, t_invalid: datetime) -> None:
        f = self._facts[fact_id]
        if f.t_invalid is None or f.t_invalid > t_invalid:
            self._facts[fact_id] = replace(f, t_invalid=t_invalid)

    def expire_fact(self, fact_id: str, t_expired: datetime) -> None:
        self._facts[fact_id] = replace(self._facts[fact_id], t_expired=t_expired)

    def facts_for(self, artifact_id: str, as_of: Optional[datetime] = None) -> List[Fact]:
        return [self._facts[i] for i in self._facts_by_artifact.get(artifact_id, [])
                if self._facts[i].valid_at(as_of)]

    def all_facts(self, as_of: Optional[datetime] = None, *, include_invalid: bool = False) -> List[Fact]:
        fs = self._facts.values() if include_invalid else (f for f in self._facts.values() if f.valid_at(as_of))
        return sorted(fs, key=lambda f: f.fact_id)

    # ─────────────────────────────── claims (Phase 2 ledger) ───────────────────────────────
    def put_claim(self, c: Claim, at: datetime) -> bool:
        """Write a ledger row. An unchanged row is left alone; a changed one expires the old version. True if written."""
        versions = self._claims.setdefault(c.claim_id, [])
        cur = versions[-1] if versions and versions[-1].t_expired is None else None
        c = replace(c, t_created=at, t_expired=None)
        if cur is not None:
            if replace(cur, t_created=at) == c:
                return False
            versions[-1] = replace(cur, t_expired=at)
        versions.append(c)
        return True

    def expire_claim(self, claim_id: str, at: datetime) -> None:
        """Nothing states this value any more. The row stays in the history."""
        versions = self._claims.get(claim_id)
        if versions and versions[-1].t_expired is None:
            versions[-1] = replace(versions[-1], t_expired=at)

    def claims(self, key: Optional[Tuple[str, str]] = None, as_of: Optional[datetime] = None) -> List[Claim]:
        return sorted((c for vs in self._claims.values() for c in vs
                       if (key is None or c.key == key) and c.valid_at(as_of)), key=lambda c: c.claim_id)

    # ─────────────────────────────── embeddings ───────────────────────────────
    def set_embedding(self, artifact_id: str, vec: np.ndarray) -> None:
        v = np.asarray(vec, dtype=np.float32)
        n = float(np.linalg.norm(v))
        self._emb[artifact_id] = v / n if n > 0 else v

    def get_embedding(self, artifact_id: str) -> Optional[np.ndarray]:
        return self._emb.get(artifact_id)

    # ─────────────────────────────── fork ───────────────────────────────
    def fork(self) -> "BiTemporalGraph":
        """Independent copy for what-if evaluation. Node/Edge/Fact records are frozen dataclasses
        (every mutation REPLACES a record), so containers are copied and records shared. ~10-50x
        cheaper than copy.deepcopy on a corpus-sized graph."""
        h = BiTemporalGraph.__new__(BiTemporalGraph)
        h._g = self._g.copy()                       # new adjacency + per-node attr dicts
        h._edges = dict(self._edges)
        h._facts = dict(self._facts)
        h._facts_by_artifact = {k: list(v) for k, v in self._facts_by_artifact.items()}
        h._emb = dict(self._emb)                    # arrays are replaced, never edited in place
        h._node_history = {k: list(v) for k, v in self._node_history.items()}
        h._claims = {k: list(v) for k, v in self._claims.items()}
        return h

    # ─────────────────────────────── views ───────────────────────────────
    def snapshot(self, as_of: datetime) -> "GraphView":
        return GraphView(self, as_of)

    # ─────────────────────────────── persistence ───────────────────────────────
    def save(self, path: Path) -> None:
        path = Path(path)
        if path.exists():
            path.unlink()
        con = sqlite3.connect(path)
        try:
            con.executescript("""
              CREATE TABLE node_version(artifact_id TEXT, seq INT, payload TEXT, PRIMARY KEY(artifact_id, seq));
              CREATE TABLE edge(edge_id TEXT PRIMARY KEY, payload TEXT);
              CREATE TABLE fact(fact_id TEXT PRIMARY KEY, payload TEXT);
              CREATE TABLE claim(claim_id TEXT, seq INT, support INT, payload TEXT, PRIMARY KEY(claim_id, seq));
              CREATE TABLE embedding(artifact_id TEXT PRIMARY KEY, vec BLOB, dim INT);
            """)
            for aid, versions in self._node_history.items():
                current = self.get_node(aid)
                for i, v in enumerate(versions):
                    payload = _node_to_json(v if i < len(versions) - 1 else current)
                    con.execute("INSERT INTO node_version VALUES (?,?,?)", (aid, i, payload))
            con.executemany("INSERT INTO edge VALUES (?,?)",
                            [(e.edge_id, _rec_to_json(e)) for e in self._edges.values()])
            con.executemany("INSERT INTO fact VALUES (?,?)",
                            [(f.fact_id, _rec_to_json(f)) for f in self._facts.values()])
            con.executemany("INSERT INTO claim VALUES (?,?,?,?)",
                            [(k, i, c.support, _rec_to_json(c)) for k, vs in self._claims.items()
                             for i, c in enumerate(vs)])
            con.executemany("INSERT INTO embedding VALUES (?,?,?)",
                            [(k, v.tobytes(), v.shape[0]) for k, v in self._emb.items()])
            con.commit()
        finally:
            con.close()

    @classmethod
    def load(cls, path: Path) -> "BiTemporalGraph":
        g = cls()
        con = sqlite3.connect(path)
        try:
            rows = con.execute("SELECT artifact_id, seq, payload FROM node_version ORDER BY artifact_id, seq").fetchall()
            for aid, seq, payload in rows:
                n = _node_from_json(payload)
                if seq == 0:
                    g._g.add_node(aid, node=n)
                    g._node_history[aid] = [n]
                else:
                    g._node_history[aid].append(n)
                    g._g.nodes[aid]["node"] = n
            for _, payload in con.execute("SELECT edge_id, payload FROM edge ORDER BY edge_id"):
                e = Edge(**_rec_from_json(payload))
                g._edges[e.edge_id] = e
                g._g.add_edge(e.src, e.dst, key=e.edge_id)
            for _, payload in con.execute("SELECT fact_id, payload FROM fact ORDER BY fact_id"):
                d = _rec_from_json(payload)
                d["span"] = tuple(d.get("span", (0, 0)))
                g.add_fact(Fact(**d))
            if con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='claim'").fetchone():  # older stores
                for cid, payload in con.execute("SELECT claim_id, payload FROM claim ORDER BY claim_id, seq"):
                    d = _rec_from_json(payload)
                    d["origins"], d["copies"] = tuple(d["origins"]), tuple(tuple(x) for x in d["copies"])
                    g._claims.setdefault(cid, []).append(Claim(**d))
            for aid, blob, dim in con.execute("SELECT artifact_id, vec, dim FROM embedding"):
                g._emb[aid] = np.frombuffer(blob, dtype=np.float32).reshape(dim).copy()
        finally:
            con.close()
        return g


class GraphView:
    """Read-only point-in-time view: 'what did the system believe at T?'"""

    def __init__(self, g: BiTemporalGraph, as_of: datetime):
        self._g, self.as_of = g, as_of

    def neighbors(self, artifact_id: str, **kw) -> List[Edge]:
        kw["as_of"] = self.as_of
        return self._g.neighbors(artifact_id, **kw)

    def facts_for(self, artifact_id: str) -> List[Fact]:
        return self._g.facts_for(artifact_id, as_of=self.as_of)

    def all_facts(self) -> List[Fact]:
        return self._g.all_facts(as_of=self.as_of)

    def claims(self, key: Optional[Tuple[str, str]] = None) -> List[Claim]:
        return self._g.claims(key, as_of=self.as_of)

    def node(self, artifact_id: str) -> Optional[Node]:
        return self._g.node_as_of(artifact_id, self.as_of)


# ─────────────────────────────── (de)serialisation ───────────────────────────────
_TS = ("t_valid", "t_invalid", "t_created", "t_expired")


def _rec_to_json(rec) -> str:
    d = asdict(rec)
    for k in _TS:
        if k in d:
            d[k] = _iso(d[k])
    return json.dumps(d, sort_keys=True)


def _rec_from_json(s: str) -> dict:
    d = json.loads(s)
    for k in _TS:
        if k in d:
            d[k] = _dt(d[k])
    return d


def _node_to_json(n: Node) -> str:
    return _rec_to_json(n)


def _node_from_json(s: str) -> Node:
    d = _rec_from_json(s)
    d["allowed_roles"] = tuple(d.get("allowed_roles", ()))
    return Node(**d)
