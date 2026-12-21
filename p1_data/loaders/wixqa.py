"""
p1_data/loaders/wixqa.py — WixQA (Cohen et al., 2025, arXiv:2505.08643; hf: Wix/WixQA, MIT licence).

A second corpus made of REAL enterprise text: 6,221 English Wix Help Center articles (snapshot
2024-12-02) plus question sets whose gold answers cite KB article ids. It complements
EnterpriseRAG-Bench (LLM-generated) — it does NOT carry version history, so change events still come
from the mutation engine; real replacements come from the GitLab Handbook adapter.

Schema (dataset card):
  wix_kb_corpus       : id, url, contents, article_type ∈ {article, feature_request, known_issue}
  wixqa_expertwritten : question, answer, article_ids        (200 rows, human-written)
  wixqa_simulated     : question, answer, article_ids        (200 rows, from real support dialogues)
  wixqa_synthetic     : question, answer, article_ids        (6,221 rows, LLM-generated; off by default)

Mapping onto the existing pipeline (a DECLARED ASSUMPTION, like ragbench.py): every downstream script
uses config/erb, so KB article types are mapped onto ERB source ids with the matching authority tier:
  article         -> confluence  (tier 1, curated documentation, the system of record)
  known_issue     -> jira        (tier 3, ticket: authoritative for its own state, not for policy)
  feature_request -> linear      (tier 3, ticket)
The mutation engine's INJECTED mode plants Slack/Gmail copies, which the ERB registry already has.

The output is a cache folder with the same files as run_erb_audit writes (subset_docs.jsonl,
questions.jsonl, subset_plan.json), so every `--cache-from` script runs on WixQA unchanged.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlparse

from p1_data.loaders.enterprise_rag_bench import ErbDocument, ErbQuestion, _as_tuple

HF_REPO = "Wix/WixQA"
KB_CONFIG = "wix_kb_corpus"
QA_CONFIGS: Tuple[str, ...] = ("wixqa_expertwritten", "wixqa_simulated")
ALL_QA_CONFIGS: Tuple[str, ...] = QA_CONFIGS + ("wixqa_synthetic",)

SOURCE_OF_TYPE: Dict[str, str] = {"article": "confluence", "known_issue": "jira", "feature_request": "linear"}
_WS = re.compile(r"\s+")


def _clean_type(t: object) -> str:
    return str(t or "article").strip().lower().replace(" ", "_").replace("-", "_")


def title_from(url: str, contents: str) -> str:
    """The KB has no title field. Articles open with their title on the first line
    ("Wix Events: About the Event Details …"); if that line is missing or too long to be a title, fall back
    to the Help Center URL slug (support.wix.com/en/article/<slug>)."""
    text = (contents or "").strip()
    first = _WS.sub(" ", text.splitlines()[0].lstrip("#* ").strip()) if text else ""
    if first and len(first) <= 150:
        return first
    path = urlparse(url or "").path.rstrip("/")
    slug = path.rsplit("/", 1)[-1] if path else ""
    if slug and not slug.isdigit() and slug not in ("article", "en"):
        words = slug.replace("-", " ").replace("_", " ").strip()
        return words[:1].upper() + words[1:]
    return first[:120]


def parse_kb(rows: Iterable[Mapping], *, min_chars: int = 40) -> List[ErbDocument]:
    seen, out = set(), []
    for r in rows:
        did = str(r.get("id") or "").strip()
        text = str(r.get("contents") or "")
        if not did or did in seen or len(text.strip()) < min_chars:
            continue
        seen.add(did)
        src = SOURCE_OF_TYPE.get(_clean_type(r.get("article_type")), "confluence")
        out.append(ErbDocument(f"wix_{did}", src, title_from(str(r.get("url") or ""), text), text))
    return out


def parse_qa(rows: Iterable[Mapping], config: str, *, known_ids: Optional[set] = None) -> List[ErbQuestion]:
    """Questions get stable ids `<config>_<row>`; question_type is the config's short name so results can be
    reported per set. Gold article ids missing from the KB are dropped (reported by `summary`)."""
    qtype = config.replace("wixqa_", "")
    out = []
    for i, r in enumerate(rows):
        q = str(r.get("question") or "").strip()
        if not q:
            continue
        gold = tuple(f"wix_{a}" for a in _as_tuple(r.get("article_ids")))
        if known_ids is not None:
            gold = tuple(g for g in gold if g in known_ids)
        out.append(ErbQuestion(f"{qtype}_{i:05d}", qtype, (), q, gold, str(r.get("answer") or ""), ()))
    return out


def summary(docs: Sequence[ErbDocument], questions: Sequence[ErbQuestion]) -> Dict[str, object]:
    return {"n_docs": len(docs), "by_source": dict(Counter(d.source_type for d in docs)),
            "n_questions": len(questions), "by_question_type": dict(Counter(q.question_type for q in questions)),
            "questions_without_gold_in_kb": sum(1 for q in questions if not q.expected_doc_ids),
            "source_mapping": SOURCE_OF_TYPE, "licence": "MIT (Wix.com AI Research)", "hf_repo": HF_REPO}


def _rows(config: str, cache_dir: Optional[str]):
    """All splits of one config, concatenated (the card shows only `train`)."""
    from datasets import load_dataset
    dd = load_dataset(HF_REPO, config, cache_dir=cache_dir)
    for split in sorted(dd.keys()):
        yield from dd[split]


def load_wixqa(qa_configs: Sequence[str] = QA_CONFIGS, cache_dir: Optional[str] = None
               ) -> Tuple[List[ErbDocument], List[ErbQuestion]]:
    try:
        import datasets  # noqa: F401
    except ImportError as e:                              # pragma: no cover - environment dependent
        raise ImportError("WixQA needs `python -m pip install datasets`") from e
    docs = parse_kb(_rows(KB_CONFIG, cache_dir))
    ids = {d.doc_id for d in docs}
    questions: List[ErbQuestion] = []
    for c in qa_configs:
        questions.extend(parse_qa(_rows(c, cache_dir), c, known_ids=ids))
    return docs, questions
