"""
p2_estimation/edge_builder.py — construct dependence edges for a corpus that has none.

Owner: P2. EnterpriseRAG-Bench documents carry only doc_id/source_type/title/content,
so the DUPLICATES / CITES edges that TRACE, PPR and copy-aware CRH rely on must be
inferred. The corpus card says near-duplicates with updated or conflicting facts were
injected deliberately — those are exactly what DUPLICATES should capture.

  DUPLICATES  chunk↔chunk across documents, MinHash-LSH candidates (Broder, 1997)
              verified by exact 3-shingle Jaccard ≥ threshold; weight = Jaccard.
              Direction: lower-authority -> higher-authority (copy -> original);
              copy-aware CRH treats it as undirected anyway.
  CITES       chunk -> document when the chunk mentions another document's full
              title (≥ 4 words) or its doc_id.

METHODOLOGY WARNING (VALIDITY_REVIEW §F1): these edges are *inferred* by the same
similarity signal as estimator B3 (MinHash). Do NOT derive gold impact labels from
them — E1 would be circular. Gold comes from the mutation engine (fact-level or
injected-lineage), never from this module.
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from contracts.models import Edge
from p1_data.graph_store import BiTemporalGraph
from p1_data.source_registry import Registry
from p2_estimation.conflict_detector import MinHashLSH, _shingles


@dataclass
class EdgeStats:
    duplicate_candidates: int = 0
    duplicates: int = 0
    cites: int = 0
    semantic_duplicates: int = 0


def _parent_doc(g: BiTemporalGraph, chunk_id: str) -> Optional[str]:
    for e in g.neighbors(chunk_id, edge_types=["PARENT_OF"], direction="in"):
        return e.src
    return None


def build_duplicate_edges(g: BiTemporalGraph, reg: Registry, *, threshold: float = 0.5,
                          at: Optional[datetime] = None, lsh: Optional[MinHashLSH] = None) -> EdgeStats:
    stats = EdgeStats()
    chunks = {n.artifact_id: n for n in g.nodes("CHUNK")}
    parent = {c: _parent_doc(g, c) for c in chunks}
    pairs = (lsh or MinHashLSH()).candidate_pairs({c: n.content for c, n in chunks.items()})
    stats.duplicate_candidates = len(pairs)
    sh: Dict[str, set] = {}

    def shingles(c: str) -> set:                       # each chunk shingled once, not once per pair
        if c not in sh:
            sh[c] = _shingles(chunks[c].content)
        return sh[c]
    for a, b in sorted(pairs):
        if parent[a] is not None and parent[a] == parent[b]:
            continue                                    # same document: overlap windows, not copies
        sa, sb = shingles(a), shingles(b)
        j = len(sa & sb) / len(sa | sb) if sa | sb else 0.0
        if j < threshold:
            continue
        ta = reg.source(chunks[a].source_id).authority_tier if reg.source(chunks[a].source_id) else 9
        tb = reg.source(chunks[b].source_id).authority_tier if reg.source(chunks[b].source_id) else 9
        copy, orig = (a, b) if (ta, a) > (tb, b) else (b, a)
        eid = f"dup:{copy}->{orig}"
        if eid not in {e.edge_id for e in g.neighbors(copy, edge_types=["DUPLICATES"])}:
            g.add_edge(Edge(eid, copy, orig, "DUPLICATES", round(min(1.0, j), 4), t_created=at))
            stats.duplicates += 1
    return stats


_TOK = re.compile(r"[a-z0-9]+")
_DSID = re.compile(r"dsid_[0-9a-f]{8,}")


def build_cite_edges(g: BiTemporalGraph, titles: Dict[str, str], *, min_words: int = 4,
                     at: Optional[datetime] = None, stats: Optional[EdgeStats] = None) -> EdgeStats:
    """titles: doc node id -> raw title. Linear-time: index titles by their first 4
    tokens, slide a 4-gram window over each chunk, verify the full title on a hit."""
    stats = stats or EdgeStats()
    index: Dict[Tuple[str, ...], List[Tuple[Tuple[str, ...], str]]] = defaultdict(list)
    for doc, t in titles.items():
        toks = tuple(_TOK.findall((t or "").lower()))
        if len(toks) >= min_words:
            index[toks[:4]].append((toks, doc))
    docs = set(titles)
    for n in g.nodes("CHUNK"):
        own = _parent_doc(g, n.artifact_id)
        text = n.content.lower()
        hits = {m.group(0) for m in _DSID.finditer(text)} & docs
        toks = _TOK.findall(text)
        for i in range(len(toks) - 3):
            for full, doc in index.get(tuple(toks[i:i + 4]), ()):
                if tuple(toks[i:i + len(full)]) == full:
                    hits.add(doc)
        for doc in sorted(hits - {own}):
            g.add_edge(Edge(f"cite:{n.artifact_id}->{doc}", n.artifact_id, doc, "CITES", 0.8, t_created=at))
            stats.cites += 1
    return stats


def build_semantic_duplicate_edges(g: BiTemporalGraph, reg: Registry, ids, M, *, threshold: float = 0.90,
                                   k: int = 5, at: Optional[datetime] = None, stats: Optional[EdgeStats] = None,
                                   block: int = 1024) -> EdgeStats:
    """DUPLICATES edges from embedding similarity (cosine >= threshold, top-k per chunk, other
    documents only). Increment-5 finding: EnterpriseRAG-Bench near-duplicates are LLM
    PARAPHRASES, so 3-shingle Jaccard found 2 links in 5,000 docs and starved TRACE/PPR.
    ids/M: chunk ids and a row-normalised embedding matrix (serving.dense). The threshold is a
    [DESIGN] default for bge-small — sweep it and report link counts; bge cosines run high.
    Same circularity rule as the MinHash links: gold labels never come from these edges."""
    import numpy as np
    stats = stats or EdgeStats()
    ids = list(ids)
    M = np.asarray(M, dtype=np.float32)
    parent = [(_parent_doc(g, c) or c) for c in ids]
    src = [g.get_node(c).source_id if g.has_node(c) else "" for c in ids]
    tier = [reg.source(sid).authority_tier if reg.source(sid) else 9 for sid in src]
    par = np.array(parent, dtype=object)
    seen = set()
    added = 0
    for b0 in range(0, len(ids), block):
        S = M[b0:b0 + block] @ M.T
        for r in range(S.shape[0]):
            i = b0 + r
            row = S[r]
            row[par == parent[i]] = -1.0                      # same document (incl. itself)
            kk = min(k, len(ids) - 1)
            if kk <= 0:
                continue
            top = np.argpartition(-row, kk - 1)[:kk]
            for j in top:
                sim = float(row[j])
                if sim < threshold:
                    continue
                a, c = (ids[i], ids[j]) if (tier[i], ids[i]) > (tier[j], ids[j]) else (ids[j], ids[i])
                if (a, c) in seen:
                    continue
                seen.add((a, c))
                g.add_edge(Edge(f"sem:{a}->{c}", a, c, "DUPLICATES", round(min(1.0, sim), 4), t_created=at))
                added += 1
    stats.semantic_duplicates += added
    return stats


# ─────────────────────────────── Phase 2: cross-source links ───────────────────────────────
@dataclass
class LinkReport:
    """Evidence for Review 1 (template §4.2): edges by type, cross-document share, edges per chunk, runtime."""
    edges_by_type: Dict[str, int]
    cross_document: Dict[str, int]
    chunks: int
    edges_per_chunk: Dict[str, float]
    seconds: Dict[str, float]


def build_link_edges(g: BiTemporalGraph, reg: Optional[Registry] = None, *, containment: bool = True,
                     containment_threshold: float = 0.6, dense_index=None, similarity_threshold: float = 0.80,
                     similarity_k: int = 5, resolution=None, at: Optional[datetime] = None) -> LinkReport:
    """One entry point for the Phase 2 linkers; each is opt-in so the Phase 1 graph is untouched by default.
      containment=True        CONTAINS edges   (p2_estimation.containment)
      dense_index=DenseIndex  SIMILAR_TO edges (p2_estimation.embed_links)
      resolution=EntityResolution  SAME_ENTITY edges (p2_estimation.entity_resolver)"""
    seconds: Dict[str, float] = {}
    if containment:
        from p2_estimation.containment import build_containment_edges
        seconds["CONTAINS"] = build_containment_edges(g, reg, threshold=containment_threshold, at=at).seconds
    if dense_index is not None:
        from p2_estimation.embed_links import build_similarity_edges_from_index
        seconds["SIMILAR_TO"] = build_similarity_edges_from_index(g, dense_index, threshold=similarity_threshold,
                                                                  k=similarity_k, at=at).seconds
    if resolution is not None:
        import time
        from p2_estimation.entity_resolver import build_same_entity_edges
        t0 = time.perf_counter()
        build_same_entity_edges(g, resolution, at=at)
        seconds["SAME_ENTITY"] = round(time.perf_counter() - t0, 3)
    return link_report(g, seconds)


def link_report(g: BiTemporalGraph, seconds: Optional[Dict[str, float]] = None) -> LinkReport:
    chunks = [n.artifact_id for n in g.nodes("CHUNK")]
    parent = {c: (_parent_doc(g, c) or c.split("#c")[0]) for c in chunks}
    by_type: Dict[str, int] = defaultdict(int)
    cross: Dict[str, int] = defaultdict(int)
    for e in g.edges():
        by_type[e.edge_type] += 1
        if e.src in parent and e.dst in parent and parent[e.src] != parent[e.dst]:
            cross[e.edge_type] += 1
    n = max(1, len(chunks))
    per = {t: round(2 * cross[t] / n, 4) for t in ("DUPLICATES", "CITES", "CONTAINS", "SIMILAR_TO", "SAME_ENTITY")}
    return LinkReport(dict(sorted(by_type.items())), dict(sorted(cross.items())), len(chunks), per, dict(seconds or {}))
