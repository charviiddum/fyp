"""
p2_estimation/containment.py — structural containment links across documents (Phase 2, module M3a).

Owner: P2. Phase 1 found that two-thirds of the planted INJECTED copies are never proposed by any estimator
(candidate-pool recall 0.33, VALIDITY_REVIEW §E1). The reason is structural: a pasted copy is ONE sentence of
a ~256-token chunk, so its 3-shingle Jaccard with the origin is ~0.05 and MinHash-LSH (tuned to Jaccard ≈ 0.5)
never pairs them. Jaccard is the wrong measure for "A was copied out of B". Broder (1997, 'On the resemblance
and containment of documents') defines the asymmetric containment

        c(A, B) = |S(A) ∩ S(B)| / |S(A)|          (share of A's shingles that also occur in B)

which is ≈ 1 for a sentence pasted out of B whatever B's length. This module computes it exactly with an
inverted shingle index:

  * batch     build_containment_edges(g, reg)     sparse chunk × shingle product, one pass over the corpus
  * online    ContainmentIndex.add / query          a chunk that arrives later (CREATE event, planted copy) is
                                                    linked on arrival, exactly as in deployment
  * estimator ContainmentEstimator                 impact-estimator interface (estimate(event, changed, as_of))

Edges: CONTAINS  container -> contained, other documents only, weight = c(contained, container).

Boilerplate control: a shingle that occurs in more than `max_df` chunks (signatures, legal footers, template
headers) carries no copy evidence and would make the product quadratic; it is dropped from the index and from
the denominator. `min_shingles` stops 3-word chunks from being "contained" in everything.

METHODOLOGY WARNING (same rule as edge_builder.py, VALIDITY_REVIEW §F1): these edges are inferred. Gold impact
labels come only from the mutation engine. And: the mutation engine's planted copies are VERBATIM sentence
copies, so containment recall on INJECTED is an upper bound; report it next to the paraphrased-copy setting
(eval/link_eval.py --copy-style paraphrased).
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Iterable, List, Mapping, Optional, Set, Tuple

import numpy as np

from contracts.models import Edge, ImpactEstimate

_TOK = re.compile(r"[a-z0-9$%]+")


def shingles(text: str, k: int = 3) -> Set[str]:
    """Word k-shingles over lower-cased alphanumeric tokens (numbers kept: '$1,500' -> '$1', '500')."""
    toks = _TOK.findall((text or "").lower())
    if len(toks) < k:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i:i + k]) for i in range(len(toks) - k + 1)}


def containment(a: str, b: str, k: int = 3) -> float:
    """c(a, b): share of a's shingles found in b. Asymmetric."""
    sa, sb = shingles(a, k), shingles(b, k)
    return len(sa & sb) / len(sa) if sa else 0.0


def _doc_of(g, chunk_id: str) -> str:
    for e in g.neighbors(chunk_id, edge_types=["PARENT_OF"], direction="in"):
        return e.src
    return chunk_id.split("#c")[0]


@dataclass
class ContainmentStats:
    chunks: int = 0
    vocabulary: int = 0
    dropped_shingles: int = 0
    candidate_pairs: int = 0
    edges: int = 0
    seconds: float = 0.0


class ContainmentIndex:
    """Inverted index shingle -> chunk ids, with incremental add/remove.

    query(text) returns, for every indexed chunk sharing ≥1 informative shingle with text,
    (c(chunk, text), c(text, chunk)) — "chunk is inside text" and "text is inside chunk"."""

    def __init__(self, k: int = 3, max_df: int = 50, min_shingles: int = 5, weighting: str = "binary"):
        if weighting not in ("binary", "idf"):
            raise ValueError(weighting)
        self.k, self.max_df, self.min_shingles, self.weighting = k, max_df, min_shingles, weighting
        self.post: Dict[str, Set[str]] = defaultdict(set)
        self.sh: Dict[str, Set[str]] = {}

    def __len__(self) -> int:
        return len(self.sh)

    def __contains__(self, cid: str) -> bool:
        return cid in self.sh

    def add(self, cid: str, text: str) -> None:
        if cid in self.sh:
            self.remove(cid)
        s = shingles(text, self.k)
        self.sh[cid] = s
        for x in s:
            self.post[x].add(cid)

    def remove(self, cid: str) -> None:
        for x in self.sh.pop(cid, ()):
            p = self.post.get(x)
            if p is not None:
                p.discard(cid)
                if not p:
                    del self.post[x]

    def _informative(self, s: Iterable[str]) -> Set[str]:
        return {x for x in s if len(self.post.get(x, ())) <= self.max_df}

    def _w(self, x: str) -> float:
        """Shingle weight: 1 (binary containment) or smoothed idf, so rare tokens (codenames, numbers) dominate."""
        if self.weighting == "binary":
            return 1.0
        return math.log((len(self.sh) + 1) / (len(self.post.get(x, ())) + 1)) + 1.0

    def query(self, text: str, *, exclude: Iterable[str] = ()) -> Dict[str, Tuple[float, float]]:
        q = self._informative(shingles(text, self.k))
        if len(q) < self.min_shingles:
            return {}
        overlap: Dict[str, float] = defaultdict(float)
        wq = {x: self._w(x) for x in q}
        for x in q:
            for cid in self.post.get(x, ()):
                overlap[cid] += wq[x]
        tq = sum(wq.values())
        skip = set(exclude)
        out = {}
        for cid, n in overlap.items():
            if cid in skip:
                continue
            sc = self._informative(self.sh[cid])
            if len(sc) < self.min_shingles:
                continue
            tc = sum(self._w(x) for x in sc)
            # overlap is accumulated with weights from the query side; both use the same idf table
            out[cid] = (min(1.0, n / tc), min(1.0, n / tq))      # (cid inside text, text inside cid)
        return out

    @classmethod
    def from_graph(cls, g, *, retrievable_only: bool = True, **kw) -> "ContainmentIndex":
        idx = cls(**kw)
        for n in g.nodes("CHUNK", retrievable_only=retrievable_only):
            idx.add(n.artifact_id, n.content)
        return idx


def _edge_id(container: str, contained: str) -> str:
    return f"cont:{container}->{contained}"


def _add_contains(g, container: str, contained: str, w: float, at: Optional[datetime]) -> bool:
    eid = _edge_id(container, contained)
    try:
        g.get_edge(eid)
        return False
    except KeyError:
        g.add_edge(Edge(eid, container, contained, "CONTAINS", round(min(1.0, w), 4), t_created=at))
        return True


def build_containment_edges(g, reg=None, *, threshold: float = 0.6, k: int = 3, max_df: int = 50,
                            min_shingles: int = 5, max_per_chunk: int = 10, at: Optional[datetime] = None,
                            block: int = 2048) -> ContainmentStats:
    """Batch pass: CONTAINS edges for every cross-document pair with c(contained, container) >= threshold.

    Vectorised as a sparse product X·Xᵀ over a binary chunk × shingle matrix (boilerplate shingles removed),
    in row blocks so memory stays O(block × candidates). `reg` is accepted for signature symmetry with the other
    edge builders; direction is by containment, not authority (the copy is the contained side)."""
    import time
    from scipy.sparse import csr_matrix

    t0 = time.perf_counter()
    st = ContainmentStats()
    chunks = [n for n in g.nodes("CHUNK", retrievable_only=True)]
    ids = sorted(n.artifact_id for n in chunks)
    text = {n.artifact_id: n.content for n in chunks}
    sh = {c: shingles(text[c], k) for c in ids}
    df = Counter(x for s in sh.values() for x in s)
    vocab = {x: i for i, x in enumerate(sorted(x for x, n in df.items() if n <= max_df))}
    st.chunks, st.vocabulary = len(ids), len(vocab)
    st.dropped_shingles = sum(1 for n in df.values() if n > max_df)
    rows, cols = [], []
    for r, c in enumerate(ids):
        for x in sh[c]:
            j = vocab.get(x)
            if j is not None:
                rows.append(r)
                cols.append(j)
    if not ids:
        return st
    X = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(ids), len(vocab)))
    size = np.asarray(X.sum(axis=1)).ravel()
    doc = np.array([_doc_of(g, c) for c in ids], dtype=object)
    XT = X.T.tocsc()
    per_chunk: Dict[int, List[Tuple[float, int]]] = defaultdict(list)    # contained row -> [(c, container row)]
    for b0 in range(0, len(ids), block):
        O = (X[b0:b0 + block] @ XT).tocoo()                              # overlap counts
        for r, j, n in zip(O.row, O.col, O.data):
            i = b0 + int(r)
            j = int(j)
            if i == j or size[i] < min_shingles or size[j] < min_shingles or doc[i] == doc[j]:
                continue
            st.candidate_pairs += 1
            c_ij = float(n) / size[i]                                    # i inside j
            if c_ij >= threshold and (size[i] < size[j] or (size[i] == size[j] and ids[i] > ids[j])):
                per_chunk[i].append((c_ij, j))
    st.candidate_pairs //= 2
    for i, lst in per_chunk.items():
        for c_ij, j in sorted(lst, key=lambda t: (-t[0], ids[t[1]]))[:max_per_chunk]:
            if _add_contains(g, ids[j], ids[i], c_ij, at):
                st.edges += 1
    st.seconds = round(time.perf_counter() - t0, 3)
    return st


def link_new_chunk(g, index: ContainmentIndex, cid: str, *, threshold: float = 0.6, max_links: int = 10,
                   at: Optional[datetime] = None) -> int:
    """Online linking of a chunk that arrived after the batch pass. Adds it to the index too."""
    text = g.get_node(cid).content
    hits = index.query(text, exclude=(cid,))
    own = _doc_of(g, cid)
    scored = []
    for other, (other_in_new, new_in_other) in hits.items():
        if not g.has_node(other) or _doc_of(g, other) == own:
            continue
        if new_in_other >= threshold and new_in_other >= other_in_new:
            scored.append((new_in_other, other, cid))             # new chunk is the copy
        elif other_in_new >= threshold:
            scored.append((other_in_new, cid, other))             # new chunk contains an older one
    added = 0
    for w, container, contained in sorted(scored, key=lambda t: (-t[0], t[1], t[2]))[:max_links]:
        added += _add_contains(g, container, contained, w, at)
    index.add(cid, text)
    return added


class ContainmentEstimator:
    """Impact estimator: chunks in other documents that contain, or are contained in, the changed chunk.

    Reads the index directly, so links are found even for chunks indexed after the last batch pass.
    score = max(c(cand, changed), c(changed, cand)); returns only scores >= threshold."""
    name = "CONTAINMENT"

    def __init__(self, index: ContainmentIndex, graph, *, threshold: float = 0.5, confidence: float = 0.9,
                 cross_document_only: bool = True):
        self.index, self.g, self.threshold = index, graph, threshold
        self.confidence, self.cross = confidence, cross_document_only

    def estimate(self, event_id: str, changed: str, as_of=None) -> List[ImpactEstimate]:
        node = self.g.get_node(changed)
        own = _doc_of(self.g, changed)
        out = []
        for cid, (cand_in_changed, changed_in_cand) in sorted(self.index.query(node.content,
                                                                                exclude=(changed,)).items()):
            s = max(cand_in_changed, changed_in_cand)
            if s < self.threshold or not self.g.has_node(cid):
                continue
            n = self.g.get_node(cid)
            if n.artifact_type != "CHUNK" or not n.retrievable or (self.cross and _doc_of(self.g, cid) == own):
                continue
            out.append(ImpactEstimate(event_id, cid, "CHUNK", round(min(1.0, s), 6), self.confidence, self.name,
                                      {"cand_in_changed": round(cand_in_changed, 4),
                                       "changed_in_cand": round(changed_in_cand, 4)}))
        return out


class SentenceAnchorEstimator:
    """Paraphrase-tolerant variant: query with the CHANGED SENTENCE (the edit's focus), not the whole chunk, over
    a unigram, idf-weighted index. Motivation (Review 1 offline run): 3-shingle containment finds verbatim pasted
    copies but collapses when the copy is reworded, and chunk-level embeddings dilute a one-sentence copy inside a
    256-token chunk. Rare tokens — the codename, the number, its unit — survive paraphrase and carry the idf mass.

    The focus sentence comes from the edit itself (diff of old vs new content), never from gold. score =
    idf-weighted share of the focus sentence's tokens present in the candidate."""
    name = "ANCHOR"

    def __init__(self, index: ContainmentIndex, graph, *, threshold: float = 0.6, confidence: float = 0.7,
                 cross_document_only: bool = True):
        if index.k != 1 or index.weighting != "idf":
            raise ValueError("SentenceAnchorEstimator expects ContainmentIndex(k=1, weighting='idf')")
        self.index, self.g, self.threshold = index, graph, threshold
        self.confidence, self.cross = confidence, cross_document_only

    def estimate(self, event_id: str, changed: str, as_of=None, *, focus: Optional[str] = None) -> List[ImpactEstimate]:
        text = focus or self.g.get_node(changed).content
        own = _doc_of(self.g, changed)
        out = []
        for cid, (_, focus_in_cand) in sorted(self.index.query(text, exclude=(changed,)).items()):
            if focus_in_cand < self.threshold or not self.g.has_node(cid):
                continue
            n = self.g.get_node(cid)
            if n.artifact_type != "CHUNK" or not n.retrievable or (self.cross and _doc_of(self.g, cid) == own):
                continue
            out.append(ImpactEstimate(event_id, cid, "CHUNK", round(min(1.0, focus_in_cand), 6), self.confidence,
                                      self.name, {"focus_in_cand": round(focus_in_cand, 4)}))
        return out


def changed_sentence(old: str, new: str) -> str:
    """The sentence(s) of `old` that the edit touched — the deployment-side focus for SentenceAnchorEstimator."""
    import difflib
    sm = difflib.SequenceMatcher(None, old, new, autojunk=False)
    spans = [(i1, i2) for tag, i1, i2, _, _ in sm.get_opcodes() if tag != "equal"]
    if not spans:
        return ""
    lo, hi = min(a for a, _ in spans), max(b for _, b in spans)
    dot, nl = old.rfind(". ", 0, lo), old.rfind("\n", 0, lo)
    start = max(dot + 2 if dot != -1 else 0, nl + 1 if nl != -1 else 0)
    ends = [i for i in (old.find(". ", hi), old.find("\n", hi)) if i != -1]
    end = (min(ends) + 1) if ends else len(old)
    return old[start:end].strip()


class EditFocusEstimator:
    """Edit-focused retrieval: BM25 queried with the EDITED SENTENCE, not the whole changed chunk.

    The ERB Review 1 run (150 Phase 1 E1 INJECTED test cases) is why this is the main generator: whole-chunk queries
    capped candidate-pool recall at 0.33, because a one-sentence copy is buried under the other ~250 tokens of the
    query. BM25 on the edited sentence alone recovered 0.965 of gold chunks on reworded copies — more than 3-shingle
    containment (0.76) or SentenceAnchorEstimator (0.50), which is kept only as an ablation.

    focus = changed_sentence(old, new) for an UPDATE (from the edit itself, never from gold); for a newly created
    chunk, its own text. Scores are max-normalised; top-k only."""
    name = "EDIT_FOCUS"

    def __init__(self, bm25, graph, *, k: int = 10, confidence: float = 0.8, cross_document_only: bool = True):
        self.bm25, self.g, self.k, self.confidence, self.cross = bm25, graph, k, confidence, cross_document_only

    def estimate(self, event_id: str, changed: str, as_of=None, *, focus: Optional[str] = None) -> List[ImpactEstimate]:
        text = focus or self.g.get_node(changed).content
        own = _doc_of(self.g, changed)
        hits = []
        for d, sc in self.bm25.search(text, self.k + 1):
            if d == changed or not self.g.has_node(d) or sc <= 0:
                continue
            n = self.g.get_node(d)
            if n.artifact_type != "CHUNK" or not n.retrievable or (self.cross and _doc_of(self.g, d) == own):
                continue
            hits.append((d, sc))
        top = max((sc for _, sc in hits), default=0.0) or 1.0
        return [ImpactEstimate(event_id, d, "CHUNK", round(sc / top, 6), self.confidence, self.name,
                               {"bm25_focus": round(sc, 4)}) for d, sc in hits[: self.k]]
