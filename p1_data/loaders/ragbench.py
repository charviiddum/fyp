"""
p1_data/loaders/ragbench.py — RAGBench (Friel et al., 2024, arXiv:2407.11005; hf: rungalileo/ragbench, CC-BY-4.0).

12 subsets (covidqa, cuad, delucionqa, emanual, expertqa, finqa, hagrid, hotpotqa, msmarco, pubmedqa, tatqa,
techqa); each example has `id`, `question`, `documents` (list of strings), `response`, plus annotations.
The handoff's E4 uses the TechQA slice (technical support notes) as a REAL enterprise-style corpus for the
consistency (debt) audit.

Documents repeat across examples, so they are DEDUPLICATED by content hash. RAGBench has no source metadata;
every document is mapped to one documentation source (`--source`, default "confluence", i.e. official
documentation, tier 1) — a stated assumption. Titles are the first line (truncated).
"""
from __future__ import annotations

import hashlib
from typing import List, Optional

from p1_data.loaders.enterprise_rag_bench import ErbDocument


def _doc_id(text: str) -> str:
    return "rb_" + hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def documents_from_examples(examples, *, source: str = "confluence", max_docs: Optional[int] = None,
                            min_chars: int = 200) -> List[ErbDocument]:
    seen, out = set(), []
    for ex in examples:
        for text in ex.get("documents") or []:
            if not isinstance(text, str) or len(text.strip()) < min_chars:
                continue
            did = _doc_id(text)
            if did in seen:
                continue
            seen.add(did)
            first = text.strip().splitlines()[0][:120]
            out.append(ErbDocument(did, source, first, text))
            if max_docs and len(out) >= max_docs:
                return out
    return out


def load_ragbench_documents(subset: str = "techqa", split: str = "test", **kw) -> List[ErbDocument]:
    try:
        from datasets import load_dataset
    except ImportError as e:                              # pragma: no cover - environment dependent
        raise ImportError("RAGBench needs `python -m pip install datasets`") from e
    return documents_from_examples(load_dataset("rungalileo/ragbench", subset, split=split), **kw)
