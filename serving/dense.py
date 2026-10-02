"""
serving/dense.py — dense retrieval for the frozen baseline (handoff §8.2).

Embedder: BAAI/bge-small-en-v1.5 through sentence-transformers when installed
(`python -m pip install sentence-transformers`), with bge's query instruction prefix.
Otherwise the offline HashingEmbedder — a stand-in that must not be used for
reported numbers.

Index: exact inner-product search. The handoff specifies FAISS IndexFlatIP to remove ANN
recall as a confound; a normalised numpy matrix product is the same exact computation,
supports in-place row updates (needed to re-embed single chunks during maintenance), and
avoids a platform-specific dependency. FAISS is therefore NOT used; state "exact
inner-product search (equivalent to FAISS IndexFlatIP)" in the report.

Embeddings are cached to disk (keyed by a hash of ids + texts + model name), so the
~22k-chunk corpus is embedded once per subset.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from p1_data.executor import HashingEmbedder

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class HashEmbedder:
    name = "hashing-256"

    def __init__(self, dim: int = 256):
        self._h = HashingEmbedder(dim)

    def encode(self, texts: Sequence[str], is_query: bool = False) -> np.ndarray:
        return np.stack([self._h(t) for t in texts]) if texts else np.zeros((0, self._h.dim), np.float32)


class STEmbedder:
    """sentence-transformers wrapper; bge models get the query instruction prefix."""

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5", batch_size: int = 64):
        from sentence_transformers import SentenceTransformer
        self.name = model
        self.model = SentenceTransformer(model)
        self.batch_size = batch_size
        self.query_prefix = BGE_QUERY_PREFIX if "bge" in model.lower() else ""

    def encode(self, texts: Sequence[str], is_query: bool = False) -> np.ndarray:
        texts = [self.query_prefix + t for t in texts] if is_query else list(texts)
        v = self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                              show_progress_bar=len(texts) > 1000)
        return np.asarray(v, dtype=np.float32)


def best_available_embedder(prefer: str = "BAAI/bge-small-en-v1.5"):
    try:
        return STEmbedder(prefer)
    except Exception:
        return HashEmbedder()


class DenseIndex:
    def __init__(self, embedder, ids: Sequence[str], matrix: np.ndarray):
        self.embedder = embedder
        self.ids: List[str] = list(ids)
        self.row: Dict[str, int] = {d: i for i, d in enumerate(self.ids)}
        self.M = np.asarray(matrix, dtype=np.float32)
        self.live = np.ones(len(self.ids), dtype=bool)

    @classmethod
    def build(cls, docs: Mapping[str, str], embedder, cache_dir: Optional[Path] = None) -> "DenseIndex":
        ids = sorted(docs)
        key = hashlib.sha1((embedder.name + "\x00" + "\x00".join(f"{d}\x01{docs[d]}" for d in ids))
                           .encode()).hexdigest()[:16]
        path = Path(cache_dir) / f"dense_{key}.npy" if cache_dir else None
        if path is not None and path.exists():
            return cls(embedder, ids, np.load(path))
        M = embedder.encode([docs[d] for d in ids])
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, M)
        return cls(embedder, ids, M)

    def __contains__(self, doc_id: str) -> bool:
        i = self.row.get(doc_id)
        return i is not None and bool(self.live[i])

    def update(self, doc_id: str, text: str) -> None:
        v = self.embedder.encode([text])[0]
        i = self.row.get(doc_id)
        if i is None:
            self.row[doc_id] = len(self.ids)
            self.ids.append(doc_id)
            self.M = np.vstack([self.M, v[None, :]])
            self.live = np.append(self.live, True)
        else:
            self.M[i] = v
            self.live[i] = True

    def remove(self, doc_id: str) -> None:
        i = self.row.get(doc_id)
        if i is not None:
            self.live[i] = False

    def search(self, query: str, k: int = 5) -> List[Tuple[str, float]]:
        q = self.embedder.encode([query], is_query=True)[0]
        scores = self.M @ q
        scores = np.where(self.live, scores, -np.inf)
        k = min(k, int(self.live.sum()))
        if k <= 0:
            return []
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.lexsort((np.array(self.ids, dtype=object)[top], -scores[top]))]
        return [(self.ids[i], float(scores[i])) for i in top]


class SemanticEstimator:
    """Impact estimator 'Semantic similarity' (handoff L5 box): chunks whose embedding is
    closest to the changed chunk's NEW text (document-to-document, no query prefix).
    Max-normalised scores; confidence between BM25 and TRACE."""
    name = "SEMANTIC"

    def __init__(self, index: "DenseIndex", graph, k: int = 20, confidence: float = 0.7):
        self.index, self.g, self.k, self.confidence = index, graph, k, confidence

    def estimate(self, event_id: str, changed: str, as_of=None):
        from contracts.models import ImpactEstimate
        v = self.index.embedder.encode([self.g.get_node(changed).content])[0]
        scores = np.where(self.index.live, self.index.M @ v, -np.inf)
        kk = min(self.k + 1, int(self.index.live.sum()))
        if kk <= 0:
            return []
        top = np.argpartition(-scores, kk - 1)[:kk]
        hits = [(self.index.ids[i], float(scores[i])) for i in top if self.index.ids[i] != changed]
        hits = [(d, s) for d, s in hits if s > 0 and self.g.has_node(d)]
        best = max((s for _, s in hits), default=0.0)
        out = []
        for d, s in sorted(hits, key=lambda t: (-t[1], t[0]))[: self.k]:
            node = self.g.get_node(d)
            if best > 0 and node.artifact_type in ("CHUNK", "GENERATED"):
                out.append(ImpactEstimate(event_id, d, node.artifact_type, round(s / best, 6), self.confidence,
                                          self.name, {"cosine": round(s, 4)}))
        return out
