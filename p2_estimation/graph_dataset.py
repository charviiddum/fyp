"""
p2_estimation/graph_dataset.py — the dataset the graph impact estimators train on (Phase 2, prerequisite of P2-5).

SGC (Wu et al., ICML 2019) and relational GraphSAGE (Hamilton et al., NeurIPS 2017; per-relation aggregation as in
R-GCN, Schlichtkrull et al., ESWC 2018) both need the same three things, built here once so the estimators stay small:

  1. a CHUNK-level graph with TYPED, weighted, symmetric adjacency (one sparse matrix per relation)
        DUPLICATES, CONTAINS, SIMILAR_TO, SAME_ENTITY   chunk <-> chunk edges as stored
        CITES                                           chunk -> document, projected to that document's chunks
        SIBLING                                         chunks of the same document (from PARENT_OF)
  2. node features X: text embedding | source authority tier one-hot | log-degree per relation | log length
  3. training examples: (changed chunk, candidate chunks, labels, pair features) per mutation case, from the
     cross-source benchmark (eval.cross_source_eval collect=True) — gold from construction, never from links.

Per-case graphs differ from the base graph only by the planted chunks and the edges the online linker gave them,
so a case is stored as a small EXTENSION (new nodes + new edges) and materialised with `case_view`. Splits are by
document (eval.e1_supervised.split_documents): a node's split is the split of the document its copy came from.

Integration decision 2 of the plan: estimators built on this data implement estimate(event_id, changed, as_of) and
return ImpactEstimate objects; decision 3: SGC/GraphSAGE node vectors can also be appended to the LightGBM features.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags, identity, load_npz, save_npz

RELATIONS = ("DUPLICATES", "CONTAINS", "SIMILAR_TO", "SAME_ENTITY", "CITES", "SIBLING")
_CHUNK_EDGES = ("DUPLICATES", "CONTAINS", "SIMILAR_TO", "SAME_ENTITY")
MAX_SIBLINGS = 50          # a 500-chunk document would add 250k sibling pairs; cap keeps the graph sparse
MAX_CITED_CHUNKS = 20


def _doc_of(g, cid: str) -> str:
    for e in g.neighbors(cid, edge_types=["PARENT_OF"], direction="in"):
        return e.src
    return cid.split("#c")[0]


@dataclass
class GraphData:
    ids: List[str]
    X: np.ndarray
    adj: Dict[str, csr_matrix]
    feature_names: Tuple[str, ...]
    index: Dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.index:
            self.index = {c: i for i, c in enumerate(self.ids)}

    @property
    def n(self) -> int:
        return len(self.ids)

    def save(self, folder: Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "X.npy", self.X)
        for r, A in self.adj.items():
            save_npz(folder / f"adj_{r}.npz", A)
        (folder / "meta.json").write_text(json.dumps({"ids": self.ids, "feature_names": list(self.feature_names),
                                                      "relations": list(self.adj)}))

    @classmethod
    def load(cls, folder: Path) -> "GraphData":
        folder = Path(folder)
        meta = json.loads((folder / "meta.json").read_text())
        adj = {r: load_npz(folder / f"adj_{r}.npz").tocsr() for r in meta["relations"]}
        return cls(meta["ids"], np.load(folder / "X.npy"), adj, tuple(meta["feature_names"]))


def _sym(rows, cols, vals, n) -> csr_matrix:
    A = coo_matrix((vals + vals, (rows + cols, cols + rows)), shape=(n, n)).tocsr()
    A.sum_duplicates()
    A.data = np.minimum(A.data, 1.0)                      # duplicates (both directions stored) collapse to max 1
    return A


def relation_edges(g, ids: Sequence[str], index: Mapping[str, int], *, only: Optional[Iterable[str]] = None
                   ) -> Dict[str, Tuple[List[int], List[int], List[float]]]:
    """Edge lists per relation among `ids`. `only` restricts to edges touching those chunk ids (case extensions)."""
    out: Dict[str, Tuple[List[int], List[int], List[float]]] = {r: ([], [], []) for r in RELATIONS}
    focus = set(only) if only is not None else None

    def add(r, a, b, w):
        if a in index and b in index and a != b and (focus is None or a in focus or b in focus):
            out[r][0].append(index[a])
            out[r][1].append(index[b])
            out[r][2].append(float(w))
    for t in _CHUNK_EDGES:
        for e in g.edges(t):
            add(t, e.src, e.dst, e.weight)
    by_doc: Dict[str, List[str]] = {}
    for c in ids:
        by_doc.setdefault(_doc_of(g, c) if g.has_node(c) else c.split("#c")[0], []).append(c)
    if focus is None:                                     # siblings never change per case: base graph only
        for chunks in by_doc.values():
            chunks = sorted(chunks)[:MAX_SIBLINGS]
            for i in range(len(chunks)):
                for j in range(i + 1, len(chunks)):
                    add("SIBLING", chunks[i], chunks[j], 0.3)
    for e in g.edges("CITES"):
        for c in sorted(by_doc.get(e.dst, []))[:MAX_CITED_CHUNKS]:
            add("CITES", e.src, c, e.weight)
    return out


def node_features(g, ids: Sequence[str], *, embedder=None, registry=None,
                  degrees: Optional[Dict[str, np.ndarray]] = None) -> Tuple[np.ndarray, Tuple[str, ...]]:
    from serving.dense import HashEmbedder
    emb = embedder or HashEmbedder()
    texts = [g.get_node(c).content if g.has_node(c) else "" for c in ids]
    E = emb.encode(texts) if texts else np.zeros((0, 1), np.float32)
    tiers = np.zeros((len(ids), 6), np.float32)
    for i, c in enumerate(ids):
        src = g.get_node(c).source_id if g.has_node(c) else ""
        info = registry.source(src) if registry is not None else None
        t = info.authority_tier if info else 0
        tiers[i, min(max(t, 0), 5)] = 1.0                 # column 0 = unknown source
    deg = np.stack([np.log1p(degrees[r]) for r in RELATIONS], axis=1).astype(np.float32) if degrees \
        else np.zeros((len(ids), len(RELATIONS)), np.float32)
    length = np.log1p(np.array([[len(t.split())] for t in texts], np.float32)) if texts else np.zeros((0, 1), np.float32)
    names = tuple(f"emb_{k}" for k in range(E.shape[1])) + tuple(f"tier_{k}" for k in range(6)) + \
        tuple(f"logdeg_{r}" for r in RELATIONS) + ("log_len",)
    return np.hstack([E.astype(np.float32), tiers, deg, length]).astype(np.float32), names


def build_graph_data(g, *, embedder=None, registry=None, retrievable_only: bool = True) -> GraphData:
    ids = sorted(n.artifact_id for n in g.nodes("CHUNK", retrievable_only=retrievable_only))
    index = {c: i for i, c in enumerate(ids)}
    el = relation_edges(g, ids, index)
    adj = {r: _sym(rows, cols, vals, len(ids)) for r, (rows, cols, vals) in el.items()}
    degrees = {r: np.asarray((A > 0).sum(axis=1)).ravel().astype(np.float32) for r, A in adj.items()}
    X, names = node_features(g, ids, embedder=embedder, registry=registry, degrees=degrees)
    return GraphData(ids, X, adj, names, index)


def normalized(A: csr_matrix, self_loops: bool = True) -> csr_matrix:
    """D^-1/2 (A + I) D^-1/2 — the propagation operator of GCN / SGC."""
    if self_loops:
        A = A + identity(A.shape[0], format="csr")
    d = np.asarray(A.sum(axis=1)).ravel()
    inv = np.divide(1.0, np.sqrt(d), out=np.zeros_like(d), where=d > 0)
    return (diags(inv) @ A @ diags(inv)).tocsr()


# ───────────────────────────── per-case extensions and examples ─────────────────────────────
@dataclass
class ImpactExample:
    case_id: str
    split: str
    attack: str
    changed: str
    candidates: List[str]
    labels: List[int]
    pair_features: List[List[float]]
    pair_feature_names: List[str]
    new_nodes: Dict[str, Dict[str, str]]                 # id -> {"text", "source_id"}
    new_edges: List[Tuple[str, str, str, float]]         # (src, dst, relation, weight)

    def to_json(self) -> dict:
        return self.__dict__


def case_extension(g_case, base_ids: Iterable[str], new_ids: Sequence[str]):
    """New nodes and the link edges touching them, read from the case's (forked) graph."""
    nodes = {c: {"text": g_case.get_node(c).content, "source_id": g_case.get_node(c).source_id} for c in new_ids}
    all_ids = list(base_ids) + [c for c in new_ids if c not in set(base_ids)]
    index = {c: i for i, c in enumerate(all_ids)}
    el = relation_edges(g_case, all_ids, index, only=new_ids)
    edges = [(all_ids[a], all_ids[b], r, w) for r, (rows, cols, ws) in el.items() for a, b, w in zip(rows, cols, ws)]
    return nodes, edges


def case_view(data: GraphData, ex: ImpactExample, *, embedder=None, registry=None):
    """Materialise one case: (X, adj, changed_row, candidate_rows). Base rows are shared, planted rows appended."""
    from p1_data.graph_store import BiTemporalGraph
    from contracts.models import Node
    new = [c for c in ex.new_nodes if c not in data.index]
    ids = data.ids + new
    index = {**data.index, **{c: data.n + k for k, c in enumerate(new)}}
    if new:
        tmp = BiTemporalGraph()
        for c in new:
            tmp.add_node(Node(c, "CHUNK", ex.new_nodes[c]["source_id"], "", ex.new_nodes[c]["text"]))
        deg = {r: np.zeros(len(new), np.float32) for r in RELATIONS}
        pos = {c: k for k, c in enumerate(new)}
        for a, b, r, _ in ex.new_edges:
            for x in (a, b):
                if x in pos:
                    deg[r][pos[x]] += 1
        Xn, _ = node_features(tmp, new, embedder=embedder, registry=registry, degrees=deg)
        X = np.vstack([data.X, Xn])
    else:
        X = data.X
    adj = extend_adjacency(data.adj, len(ids), index, ex.new_edges)
    return X, adj, index[ex.changed], np.array([index[c] for c in ex.candidates], dtype=np.int64)


def extend_adjacency(base: Mapping[str, csr_matrix], n: int, index: Mapping[str, int],
                     new_edges: Sequence[Tuple[str, str, str, float]]) -> Dict[str, csr_matrix]:
    """Base adjacency padded to n nodes plus the case's new (symmetric) edges, entries capped at 1. O(nnz)."""
    out = {}
    for r, A in base.items():
        A = A.tocsr()
        k = n - A.shape[0]
        P = csr_matrix((A.data, A.indices, np.concatenate([A.indptr, np.full(k, A.indptr[-1])])), shape=(n, n))
        e = [(index[a], index[b], w) for a, b, rel, w in new_edges if rel == r and a in index and b in index]
        if e:
            rows, cols, vals = (list(t) for t in zip(*e))
            P = P + _sym(rows, cols, vals, n)
            P.data = np.minimum(P.data, 1.0)
        out[r] = P
    return out


def save_examples(examples: Sequence[ImpactExample], path: Path) -> None:
    with open(path, "w") as fh:
        for ex in examples:
            fh.write(json.dumps(ex.to_json()) + "\n")


def load_examples(path: Path) -> List[ImpactExample]:
    out = []
    with open(path) as fh:
        for line in fh:
            d = json.loads(line)
            d["new_edges"] = [tuple(e) for e in d["new_edges"]]
            out.append(ImpactExample(**d))
    return out
