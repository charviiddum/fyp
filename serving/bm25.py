"""
serving/bm25.py — Okapi BM25 (Robertson & Zaragoza, 2009), incremental, pure Python.

Uses:
  1. Retriever for the frozen baseline RAG and the maintenance evaluation. The
     EnterpriseRAG-Bench authors report BM25 as a strong baseline on this corpus.
  2. Retrieval log for exposure(c) / KII (exposure half of the question split only —
     VALIDITY_REVIEW §B7).
  3. Impact estimator B4 (`BM25Estimator`): chunks lexically closest to the changed
     chunk. Best estimator for cross-document copies in the E1 smoke run.

Incremental: `update(doc_id, text)` / `remove(doc_id)` keep postings consistent, so a
maintenance strategy can re-index a handful of chunks and be reverted without a rebuild.
IDF and average length are recomputed from live counts at query time.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

from contracts.models import ImpactEstimate
from p3_optimization.conflict_graph import RetrievalRecord

_TOK = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")
STOP = frozenset("a an the and or of to in on for with is are was were be by at as it this that from what which "
                 "who how when where why do does did our we you your their they i".split())


def tokenize(text: str) -> List[str]:
    return [t for t in _TOK.findall(text.lower()) if t not in STOP]


class BM25:
    def __init__(self, docs: Mapping[str, str], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.len: Dict[str, int] = {}
        self.tf: Dict[str, Counter] = {}
        self.postings: Dict[str, Dict[str, int]] = defaultdict(dict)
        self._total_len = 0
        for d in sorted(docs):
            self.update(d, docs[d])

    @property
    def ids(self) -> List[str]:
        return sorted(self.len)

    def __contains__(self, doc_id: str) -> bool:
        return doc_id in self.len

    def remove(self, doc_id: str) -> None:
        tf = self.tf.pop(doc_id, None)
        if tf is None:
            return
        for term in tf:
            p = self.postings.get(term)
            if p is not None:
                p.pop(doc_id, None)
                if not p:
                    del self.postings[term]
        self._total_len -= self.len.pop(doc_id)

    def update(self, doc_id: str, text: str) -> None:
        self.remove(doc_id)
        tf = Counter(tokenize(text))
        self.tf[doc_id] = tf
        self.len[doc_id] = sum(tf.values())
        self._total_len += self.len[doc_id]
        for term, c in tf.items():
            self.postings[term][doc_id] = c

    def search(self, query: str, k: int = 5, allowed=None) -> List[Tuple[str, float]]:
        """allowed: optional predicate doc_id -> bool, applied BEFORE ranking (access-control pre-filter).
        Post-filtering a top-k instead returns fewer than k results whenever forbidden documents rank high."""
        n = len(self.len)
        if n == 0:
            return []
        avgdl = self._total_len / n or 1.0
        scores: Dict[str, float] = defaultdict(float)
        for t in set(tokenize(query)):
            p = self.postings.get(t)
            if not p:
                continue
            idf = math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5))
            for d, tf in p.items():
                if allowed is not None and not allowed(d):
                    continue
                denom = tf + self.k1 * (1 - self.b + self.b * self.len[d] / avgdl)
                scores[d] += idf * tf * (self.k1 + 1) / denom
        return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]


def retrieval_log(index: BM25, queries: Iterable[Tuple[str, str]], k: int = 5,
                  weight: float = 1.0) -> List[RetrievalRecord]:
    """queries: (query_id, text). Uniform weights unless a real query log provides frequencies."""
    return [RetrievalRecord(qid, weight, tuple(d for d, _ in index.search(text, k))) for qid, text in queries]


class BM25Estimator:
    """Impact estimator B4: chunks most lexically similar to the changed chunk's new text.
    Scores max-normalised; confidence below TRACE because lexical overlap is weaker evidence
    of a copy than an explicit edge."""
    name = "BM25"

    def __init__(self, index: BM25, graph, k: int = 20, confidence: float = 0.6):
        self.index, self.g, self.k, self.confidence = index, graph, k, confidence

    def estimate(self, event_id: str, changed: str, as_of=None) -> List[ImpactEstimate]:
        text = self.g.get_node(changed).content
        hits = [(d, s) for d, s in self.index.search(text, self.k + 1) if d != changed and self.g.has_node(d)]
        top = max((s for _, s in hits), default=0.0)
        out = []
        for d, s in hits[: self.k]:
            node = self.g.get_node(d)
            if top > 0 and node.artifact_type in ("CHUNK", "GENERATED"):
                out.append(ImpactEstimate(event_id, d, node.artifact_type, round(s / top, 6), self.confidence,
                                          self.name, {"bm25": round(s, 4)}))
        return out
