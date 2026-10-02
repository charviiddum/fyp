"""
serving/view.py — what the retriever indexed vs what the reader sees, with undo.

A maintenance action changes one of two things:
  * content      — what a reader gets back (UPDATE rewrites it)
  * index state  — what retrieval matches against (RE_EMBED refreshes it, INVALIDATE
                   removes the chunk from retrieval entirely)
Keeping them separate is what makes the closure rule measurable: UPDATE without RE_EMBED
leaves retrieval matching the OLD text while the reader sees the NEW text.

Checkpoints let one post-change graph be evaluated under several strategies: each
strategy's changes are applied, scored, then reverted. The graph itself is never mutated
by the view.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

_MISSING = object()


class EvalView:
    def __init__(self, graph, index, base_text=None):
        """graph: post-change graph (content source of truth unless overridden).
        index: BM25 or DenseIndex supporting update/remove/search/__contains__.
        base_text(cid) -> text the index held for cid when the view was created."""
        self.g, self.index = graph, index
        self._base_text = base_text or (lambda cid: graph.get_node(cid).content if graph.has_node(cid) else None)
        self._content: Dict[str, str] = {}
        self._index_text: Dict[str, Optional[str]] = {}          # overrides; None = not indexed
        self._undo: List[List[Tuple[str, str, object]]] = []
        self._virtual: Dict[str, str] = {}                        # id -> source_id (not in the graph)

    # ───────────────────────────── state ─────────────────────────────
    def content(self, cid: str) -> str:
        return self._content.get(cid, self.g.get_node(cid).content)

    def indexed_text(self, cid: str) -> Optional[str]:
        if cid in self._index_text:
            return self._index_text[cid]
        if cid in self._virtual:
            return None
        return self._base_text(cid) if cid in self.index else None

    # ───────────────────────────── mutations ─────────────────────────────
    def checkpoint(self) -> None:
        self._undo.append([])

    def _log(self, kind: str, cid: str, prev) -> None:
        if self._undo:
            self._undo[-1].append((kind, cid, prev))

    def set_content(self, cid: str, text: str) -> None:
        self._log("content", cid, self._content.get(cid, _MISSING))
        self._content[cid] = text

    def _log_index(self, cid: str) -> None:
        # Record the previous override AND the previous effective index text. Deriving the latter at
        # revert time from index membership is wrong: membership is exactly what was just changed.
        self._log("index", cid, (self._index_text.get(cid, _MISSING), self.indexed_text(cid)))

    def reindex(self, cid: str, text: str) -> None:
        self._log_index(cid)
        self._index_text[cid] = text
        self.index.update(cid, text)

    def set_retrievable(self, cid: str, flag: bool) -> None:
        if flag:
            self.reindex(cid, self.content(cid))
        else:
            self._log_index(cid)
            self._index_text[cid] = None
            self.index.remove(cid)

    def revert(self) -> None:
        for kind, cid, prev in reversed(self._undo.pop()):
            if kind == "virtual":
                if prev is _MISSING:
                    self._virtual.pop(cid, None)
                else:
                    self._virtual[cid] = prev
            elif kind == "content":
                if prev is _MISSING:
                    self._content.pop(cid, None)
                else:
                    self._content[cid] = prev
            else:
                prev_override, prev_text = prev
                if prev_override is _MISSING:
                    self._index_text.pop(cid, None)
                else:
                    self._index_text[cid] = prev_override
                if prev_text is None:
                    self.index.remove(cid)
                else:
                    self.index.update(cid, prev_text)

    def add_virtual(self, cid: str, text: str, source_id: str) -> None:
        """A retrievable document that is NOT in the graph — e.g. the old version of a chunk that an
        append-only index (M3, LightRAG-style) never removes. Reverted like any other change."""
        self._log("virtual", cid, self._virtual.get(cid, _MISSING))
        self._virtual[cid] = source_id
        self.set_content(cid, text)
        self.reindex(cid, text)

    # ───────────────────────────── retrieval ─────────────────────────────
    def search(self, query: str, k: int = 5) -> List[Tuple[str, str, str]]:
        """Top-k (chunk_id, reader content, source_id). The reader always gets CURRENT content."""
        out = []
        for cid, _ in self.index.search(query, k):
            if cid in self._virtual:
                out.append((cid, self._content[cid], self._virtual[cid]))
            elif self.g.has_node(cid):
                out.append((cid, self.content(cid), self.g.get_node(cid).source_id))
        return out
