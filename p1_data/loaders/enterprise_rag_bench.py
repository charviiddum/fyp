"""
p1_data/loaders/enterprise_rag_bench.py — EnterpriseRAG-Bench (Sun et al., 2026, arXiv:2605.05253).

Owner: P1. Schema (dataset card, huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench):
  documents : doc_id, source_type, title, content          (~511k rows, split "test")
  questions : question_id, question_type, source_types, question,
              expected_doc_ids, gold_answer, answer_facts   (500 rows,  split "test")

What the schema does NOT have, and what we do about it:
  * No timestamps -> world-time proxy: the first "effective / as of / last updated
    <date>" in the text sets t_valid; otherwise t_valid is None (unbounded). Report the
    share of documents with a date: SUPERSEDES detection is only possible for those.
  * No links     -> DUPLICATES / CITES edges are inferred (p2_estimation/edge_builder.py).
  * No domains   -> keyword classifier (p2_estimation/erb_lexicon.DomainClassifier).
  * No authority -> declared tiers in config/erb/sources.yaml.

Subset (handoff §5.2: 5k–20k docs, never the full corpus on a laptop):
  1. every doc a question depends on (all 500 questions, so QA stays answerable);
  2. each gold doc's TITLE SIBLINGS (same normalised title) — the corpus card says
     near-duplicates with updated or conflicting facts were injected, and siblings
     are where they are most likely to live;
  3. stratified fill by source_type with QUOTAS that oversample fact-dense sources.
     Proportional sampling would be ~56 % Slack. This biases the sample; the quotas
     are recorded in the plan and must be reported.
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from contracts.models import Edge, Node
from p1_data.graph_store import BiTemporalGraph, content_hash
from p1_data.source_registry import Registry
from p2_estimation.chunker import chunk_text, normalise
from p2_estimation.erb_lexicon import DomainClassifier, normalise_title

HF_REPO = "onyx-dot-app/EnterpriseRAG-Bench"

DEFAULT_QUOTAS: Dict[str, float] = {
    "confluence": 0.20, "google_drive": 0.20, "jira": 0.10, "linear": 0.10, "gmail": 0.10,
    "slack": 0.15, "hubspot": 0.05, "github": 0.05, "fireflies": 0.05,
}


@dataclass(frozen=True)
class ErbDocument:
    doc_id: str
    source_type: str
    title: str
    content: str


@dataclass(frozen=True)
class ErbQuestion:
    question_id: str
    question_type: str
    source_types: Tuple[str, ...]
    question: str
    expected_doc_ids: Tuple[str, ...]
    gold_answer: str
    answer_facts: Tuple[str, ...]


@dataclass
class SubsetPlan:
    doc_ids: List[str]
    reasons: Dict[str, str]
    quotas: Dict[str, float]
    seed: int
    counts_by_source: Dict[str, int] = field(default_factory=dict)
    counts_by_reason: Dict[str, int] = field(default_factory=dict)


@dataclass
class IngestStats:
    documents: int = 0
    chunks: int = 0
    dated_documents: int = 0
    by_domain: Dict[str, int] = field(default_factory=dict)
    by_source: Dict[str, int] = field(default_factory=dict)


# ─────────────────────────────── Hugging Face access ───────────────────────────────
def load_hf(config: str, cache_dir: Optional[str] = None):
    """Lazy import so the rest of the package works without `datasets` installed."""
    from datasets import load_dataset
    return load_dataset(HF_REPO, config, split="test", cache_dir=cache_dir)


def _as_tuple(v) -> Tuple[str, ...]:
    if v is None:
        return ()
    if isinstance(v, str):
        try:
            parsed = json.loads(v)
            return tuple(str(x) for x in parsed) if isinstance(parsed, list) else (v,)
        except json.JSONDecodeError:
            return (v,)
    return tuple(str(x) for x in v)


def parse_questions(rows: Iterable[Mapping]) -> List[ErbQuestion]:
    return [ErbQuestion(str(r["question_id"]), str(r["question_type"]), _as_tuple(r.get("source_types")),
                        str(r["question"]), _as_tuple(r.get("expected_doc_ids")), str(r.get("gold_answer") or ""),
                        _as_tuple(r.get("answer_facts"))) for r in rows]


def parse_documents(rows: Iterable[Mapping]) -> Iterator[ErbDocument]:
    for r in rows:
        yield ErbDocument(str(r["doc_id"]), str(r["source_type"]).lower(), str(r.get("title") or ""),
                          str(r.get("content") or ""))


# ─────────────────────────────── subset selection ───────────────────────────────
def select_subset(meta: Iterable[Tuple[str, str, str]], questions: Sequence[ErbQuestion], n_docs: int = 5000,
                  seed: int = 42, quotas: Optional[Mapping[str, float]] = None,
                  max_siblings_per_title: int = 10) -> SubsetPlan:
    """meta: (doc_id, source_type, title) for the whole corpus — titles only, no content."""
    quotas = dict(quotas or DEFAULT_QUOTAS)
    rng = random.Random(seed)
    by_source: Dict[str, List[str]] = defaultdict(list)
    title_of: Dict[str, str] = {}
    src_of: Dict[str, str] = {}
    by_title: Dict[str, List[str]] = defaultdict(list)
    for doc_id, src, title in meta:
        src = src.lower()
        by_source[src].append(doc_id)
        nt = normalise_title(title)
        title_of[doc_id], src_of[doc_id] = nt, src
        by_title[nt].append(doc_id)
    reasons: Dict[str, str] = {}
    for q in questions:
        for d in q.expected_doc_ids:
            if d in src_of:
                reasons.setdefault(d, "gold_conflicting" if q.question_type.lower().startswith("conflict") else "gold")
    for d in sorted(list(reasons)):
        sibs = sorted(x for x in by_title[title_of[d]] if x != d and title_of[d] != "_untitled")
        for x in sibs[:max_siblings_per_title]:
            reasons.setdefault(x, "title_sibling")
    remaining = max(0, n_docs - len(reasons))
    have = Counter(src_of[d] for d in reasons)
    total_q = sum(quotas.values()) or 1.0
    for src in sorted(by_source):
        target = int(round(n_docs * quotas.get(src, 0.0) / total_q))
        need = max(0, min(target - have[src], remaining))
        pool = sorted(d for d in by_source[src] if d not in reasons)
        for d in rng.sample(pool, min(need, len(pool))):
            reasons[d] = "stratified"
        remaining = max(0, n_docs - len(reasons))
    ids = sorted(reasons)
    return SubsetPlan(ids, reasons, quotas, seed, dict(Counter(src_of[d] for d in ids)),
                      dict(Counter(reasons.values())))


def fetch_documents(ds, doc_ids: Sequence[str]) -> List[ErbDocument]:
    """Pull full rows for the chosen ids from an HF Dataset without materialising all content."""
    want = set(doc_ids)
    idx = [i for i, d in enumerate(ds["doc_id"]) if d in want]
    return list(parse_documents(ds.select(idx)))


# ─────────────────────────────── cache ───────────────────────────────
def save_jsonl(path: Path, records: Iterable) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w") as fh:
        for r in records:
            fh.write(json.dumps(asdict(r) if hasattr(r, "__dataclass_fields__") else r) + "\n")
            n += 1
    return n


def load_documents_jsonl(path: Path) -> List[ErbDocument]:
    activate_cache_profile(Path(path).parent)
    return [ErbDocument(**json.loads(l)) for l in Path(path).read_text().splitlines() if l.strip()]


def cache_profile(folder: Path) -> Optional[str]:
    """The extraction profile a cache folder was built for (subset_plan.json), None for EnterpriseRAG-Bench."""
    plan_path = Path(folder) / "subset_plan.json"
    if not plan_path.exists():
        return None
    try:
        plan = json.loads(plan_path.read_text())
    except (json.JSONDecodeError, OSError):
        return None
    if plan.get("profile"):
        return str(plan["profile"])
    if plan.get("hf_repo") == "Wix/WixQA":          # WixQA caches written before the profile was recorded
        return "wixqa"
    return None


def activate_cache_profile(folder: Path) -> Optional[str]:
    """Every --cache-from script loads documents through load_documents_jsonl, so the corpus profile is switched
    on here: running a WixQA or Handbook cache with the ERB vocabulary by accident silently finds ~10x fewer facts.
    An explicit KGEVO_CORPUS that disagrees with the cache is an error."""
    import os
    prof = cache_profile(folder)
    if prof is None:
        return None
    cur = os.environ.get("KGEVO_CORPUS", "").strip().lower()
    if cur and cur != prof:
        raise SystemExit(f"KGEVO_CORPUS={cur!r} but the cache in {folder} was built for profile {prof!r}; "
                         f"unset KGEVO_CORPUS or set it to {prof!r}")
    if not cur:
        os.environ["KGEVO_CORPUS"] = prof
        print(f"[corpus profile] {prof} (from {folder / 'subset_plan.json'})")
    return prof


def load_questions_jsonl(path: Path) -> List[ErbQuestion]:
    out = []
    for l in Path(path).read_text().splitlines():
        if l.strip():
            d = json.loads(l)
            out.append(ErbQuestion(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()}))
    return out


# ─────────────────────────────── world-time proxy ───────────────────────────────
_EFFECTIVE = re.compile(
    r"\b(?:effective|as of|last updated|updated on|updated|revised|valid from|starting)\s*[:\-]?\s*"
    r"(20\d{2}-\d{2}-\d{2}|(?:January|February|March|April|May|June|July|August|September|October|November|"
    r"December)\s+\d{1,2},\s*20\d{2})", re.I)
_MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                       "september", "october", "november", "december"], 1)}


def world_time_proxy(text: str) -> Optional[datetime]:
    m = _EFFECTIVE.search(text or "")
    if not m:
        return None
    s = m.group(1)
    try:
        if s[:2] == "20":
            return datetime.fromisoformat(s)
        mon, rest = s.split(None, 1)
        day, year = rest.replace(",", " ").split()
        return datetime(int(year), _MONTHS[mon.lower()], int(day))
    except (ValueError, KeyError):
        return None


# ─────────────────────────────── ingestion ───────────────────────────────
def chunk_id(doc_id: str, i: int) -> str:
    return f"{doc_id}#c{i}"


def ingest(docs: Iterable[ErbDocument], g: BiTemporalGraph, reg: Registry, classifier: DomainClassifier, *,
           ingest_time: datetime, embed: Optional[Callable[[str], np.ndarray]] = None,
           max_tokens: int = 256, overlap: int = 32) -> Tuple[IngestStats, Dict[str, datetime], Dict[str, str]]:
    """Returns (stats, t_valid per chunk, raw title per doc)."""
    stats = IngestStats()
    t_valid: Dict[str, datetime] = {}
    titles: Dict[str, str] = {}
    dom_c, src_c = Counter(), Counter()
    for d in docs:
        if g.has_node(d.doc_id):
            continue
        if reg.source(d.source_type) is None:
            raise ValueError(f"source_type {d.source_type!r} missing from registry")
        text = normalise(d.content)
        domain = classifier.classify(d.title, text)
        tv = world_time_proxy(text)
        g.add_node(Node(d.doc_id, "DOCUMENT", d.source_type, domain, d.title, content_hash(d.title + text),
                        t_created=ingest_time))
        titles[d.doc_id] = d.title
        stats.documents += 1
        stats.dated_documents += int(tv is not None)
        dom_c[domain] += 1
        src_c[d.source_type] += 1
        for ch in chunk_text(text, max_tokens, overlap):
            cid = chunk_id(d.doc_id, ch.index)
            g.add_node(Node(cid, "CHUNK", d.source_type, domain, ch.text, content_hash(ch.text), t_created=ingest_time))
            g.add_edge(Edge(f"po:{cid}", d.doc_id, cid, "PARENT_OF", 1.0, t_created=ingest_time))
            eid = f"emb:{cid}"
            g.add_node(Node(eid, "EMBEDDING", d.source_type, domain, "", t_created=ingest_time))
            g.add_edge(Edge(f"em:{cid}", cid, eid, "EMBEDS", 1.0, t_created=ingest_time))
            if embed is not None:
                g.set_embedding(eid, embed(ch.text))
            if tv is not None:
                t_valid[cid] = tv
            stats.chunks += 1
    stats.by_domain, stats.by_source = dict(dom_c), dict(src_c)
    return stats, t_valid, titles
