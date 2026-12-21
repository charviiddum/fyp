"""
p2_estimation/embed_links.py — embedding-based semantic links across documents (Phase 2, module M3b).

Owner: P2. SIMILAR_TO edges join chunks of DIFFERENT documents whose embeddings are close. They complement
CONTAINS (exact reuse of wording) by catching paraphrased restatements, which is what EnterpriseRAG-Bench's
LLM-written near-duplicates are (increment-5 finding, edge_builder.build_semantic_duplicate_edges).

Difference from the Phase 1 semantic DUPLICATES builder: that one asserts "copy" at cosine >= 0.90 and feeds
copy-aware truth discovery. SIMILAR_TO asserts only "related" at a lower threshold, is excluded from
DEPENDENCE_EDGES (so CRH does not treat it as copying), and is used for candidate generation and graph features.

Selection: top-k neighbours per chunk above `threshold`, optionally MUTUAL (both are in each other's top-k),
which suppresses hub chunks (boilerplate, FAQs) that are close to everything — the hubness problem of
k-NN graphs in high dimension (Radovanović et al., JMLR 2010).

Embedder: anything with .encode(texts) -> row-normalised float32 matrix (serving.dense.STEmbedder for
BAAI/bge-small-en-v1.5; serving.dense.HashEmbedder offline — never report numbers from the hashing stand-in).

Same circularity rule as every inferred edge: gold labels never come from these edges.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from contracts.models import Edge


@dataclass
class EmbedLinkStats:
    chunks: int = 0
    edges: int = 0
    pairs_above_threshold: int = 0
    seconds: float = 0.0


def _doc_of(g, chunk_id: str) -> str:
    for e in g.neighbors(chunk_id, edge_types=["PARENT_OF"], direction="in"):
        return e.src
    return chunk_id.split("#c")[0]


def _eid(a: str, b: str) -> str:
    x, y = sorted((a, b))
    return f"sim:{x}<->{y}"


def _add_similar(g, a: str, b: str, w: float, at: Optional[datetime]) -> bool:
    x, y = sorted((a, b))
    eid = _eid(x, y)
    try:
        g.get_edge(eid)
        return False
    except KeyError:
        g.add_edge(Edge(eid, x, y, "SIMILAR_TO", round(float(min(1.0, max(0.0, w))), 4), t_created=at))
        return True


def topk_neighbours(ids: Sequence[str], M: np.ndarray, docs: Sequence[str], *, k: int = 5,
                    block: int = 1024) -> Dict[int, List[Tuple[int, float]]]:
    """Row i -> its k most similar rows in OTHER documents, (row, cosine), best first."""
    M = np.asarray(M, dtype=np.float32)
    doc = np.array(docs, dtype=object)
    out: Dict[int, List[Tuple[int, float]]] = {}
    n = len(ids)
    kk = min(k, n - 1)
    if kk <= 0:
        return out
    for b0 in range(0, n, block):
        S = M[b0:b0 + block] @ M.T
        for r in range(S.shape[0]):
            i = b0 + r
            row = S[r].copy()
            row[doc == doc[i]] = -np.inf
            top = np.argpartition(-row, kk - 1)[:kk]
            top = top[np.argsort(-row[top], kind="stable")]
            out[i] = [(int(j), float(row[j])) for j in top if np.isfinite(row[j])]
    return out


def build_similarity_edges(g, ids: Sequence[str], M: np.ndarray, *, threshold: float = 0.80, k: int = 5,
                           mutual: bool = True, at: Optional[datetime] = None) -> EmbedLinkStats:
    """SIMILAR_TO edges from a precomputed embedding matrix (rows aligned with ids, row-normalised).

    threshold is a [DESIGN] default for bge-small (its cosines run high: unrelated enterprise text is often
    0.5–0.7). Sweep it on DEV seeds and freeze it before held-out runs; report edges/chunk at each value."""
    t0 = time.perf_counter()
    st = EmbedLinkStats(chunks=len(ids))
    ids = list(ids)
    docs = [_doc_of(g, c) if g.has_node(c) else c for c in ids]
    nn = topk_neighbours(ids, M, docs, k=k)
    sets: Dict[int, Set[int]] = {i: {j for j, _ in lst} for i, lst in nn.items()}
    for i, lst in nn.items():
        for j, s in lst:
            if s < threshold:
                continue
            st.pairs_above_threshold += 1
            if mutual and i not in sets.get(j, set()):
                continue
            st.edges += _add_similar(g, ids[i], ids[j], s, at)
    st.seconds = round(time.perf_counter() - t0, 3)
    return st


def build_similarity_edges_from_index(g, dense_index, **kw) -> EmbedLinkStats:
    """Convenience: reuse a serving.dense.DenseIndex (its ids / M), skipping removed rows."""
    keep = [i for i, c in enumerate(dense_index.ids) if dense_index.live[i] and g.has_node(c)]
    return build_similarity_edges(g, [dense_index.ids[i] for i in keep], dense_index.M[keep], **kw)


def link_new_chunk(g, dense_index, cid: str, *, threshold: float = 0.80, k: int = 5,
                   at: Optional[datetime] = None) -> int:
    """Online linking for a chunk that arrived after the batch pass (adds it to the dense index too).
    Mutuality is not enforced online (the neighbours' lists are not recomputed); this is the documented
    difference between the batch and online graphs."""
    text = g.get_node(cid).content
    dense_index.update(cid, text)
    v = dense_index.M[dense_index.row[cid]]
    scores = dense_index.M @ v
    own = _doc_of(g, cid)
    order = np.argsort(-scores, kind="stable")
    added = 0
    for j in order:
        if added >= k or scores[j] < threshold:
            break
        other = dense_index.ids[j]
        if other == cid or not dense_index.live[j] or not g.has_node(other) or _doc_of(g, other) == own:
            continue
        added += _add_similar(g, cid, other, float(scores[j]), at)
    return added


class SimilarityLinkEstimator:
    """Impact estimator over SIMILAR_TO / CONTAINS edges of the changed chunk (1 hop), score = edge weight.
    A graph-only estimator: unlike serving.dense.SemanticEstimator it proposes nothing the linkers did not link,
    so 'candidate-pool recall with links' measures the LINKS, not a fresh k-NN query."""
    name = "LINKS"

    def __init__(self, graph, edge_types: Sequence[str] = ("CONTAINS", "SIMILAR_TO"), confidence: float = 0.8):
        self.g, self.types, self.confidence = graph, tuple(edge_types), confidence

    def estimate(self, event_id: str, changed: str, as_of=None):
        from contracts.models import ImpactEstimate
        best: Dict[str, Tuple[float, str]] = {}
        for e in self.g.neighbors(changed, edge_types=self.types, as_of=as_of):
            other = e.dst if e.src == changed else e.src
            if e.weight > best.get(other, (0.0, ""))[0]:
                best[other] = (e.weight, e.edge_type)
        out = []
        for other, (w, t) in sorted(best.items()):
            n = self.g.get_node(other)
            if n.artifact_type == "CHUNK" and n.retrievable:
                out.append(ImpactEstimate(event_id, other, "CHUNK", round(min(1.0, w), 6), self.confidence,
                                          self.name, {"edge_" + t.lower(): 1.0}))
        return out
