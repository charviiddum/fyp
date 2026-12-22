"""
p3_optimization/claim_ledger.py — the claim ledger: one row per claimed value, copies counted once (Phase 2, P2-7).

Owner: P3. A page is pasted into five chats. Five artifacts now state its value, but only one source does. Counting
artifacts lets whoever re-posts most decide what is true (Dong, Berti-Equille & Srivastava, PVLDB 2009). The ledger
groups the statements of each value by descent and counts the groups.

  row (contracts.models.Claim)   (subject, attribute, value) -> independent origins + copies, each with its origin.
                                 Stored in the bi-temporal graph next to the facts: rows are versioned, never deleted.
  lineage                        who copied whom. Four interchangeable ways to tell:
      RecordedLineage   from edit records (p1_data.provenance). The upper bound: most tools keep no such record.
      WordingLineage    inferred: two statements of one value descend from one text if their SENTENCES are worded alike.
                        The value is masked and the subject's own words are left out: anyone who states the fact has
                        to use them, so sharing them is not evidence of copying.
      LinkLineage       inferred from the store's CONTAINS / DUPLICATES edges, which compare whole chunks.
      NoLineage         every document is its own source: plain counting, the control.
  disputes(...)                  the rule the maintenance loop uses. An edit replaces a value. How many independent
                        sources, other than the edited page and everything copied from it, still state the old value,
                        minus those that state the new one? If at least `min_independent`, the edit is disputed.
                        A source outside the page's line counts only if it NAMES the object: a sentence that does not
                        ("the limit is 30 days") may be about anything.
  witnesses(...)                 finds such sources. The links are built to find copies and miss them.

What the rule cannot do. Copies of a page say nothing about whether the page's new value is right: a correct update and
a wrong edit leave exactly the same store behind. The ledger only helps where somebody ELSE stated the value.

All statements in one document count as one source, whatever the lineage says.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import datetime
from difflib import SequenceMatcher
from typing import Dict, Iterable, List, Optional, Protocol, Sequence, Set, Tuple

from contracts.models import Claim, Fact
from p2_estimation.link_impact import same_value

_TOK = re.compile(r"[a-z0-9]+")
_VALUE = "\x00"                                  # stands for the masked value; no text token can equal it
WORDING_THRESHOLD = 0.5                           # learned on DEV by scripts.run_claim_ledger


def document_of(artifact_id: str) -> str:
    """'doc#c3' -> 'doc'. Only a trailing chunk number counts: 'xs:doc#c3:1' is a planted copy, not a part of doc."""
    return re.sub(r"#c\d+$", "", artifact_id)


def claim_value(f: Fact) -> str:
    if f.value_type == "NUMERIC" and f.numeric_value is not None:
        return f"{f.numeric_value:.10g} {f.unit or ''}".strip()
    return f.value.strip().lower()


NAMED_SHARE = 2 / 3                              # share of the subject's words a source has to use to name it
WITNESS_K = 20


# ─────────────────────────────── statements ───────────────────────────────
def statement_tokens(text: str, span: Tuple[int, int], subject: str = "") -> List[str]:
    """The sentence (or line) around a value, tokenised, with the value masked and the subject's words removed."""
    lo, hi = span
    dot, nl = text.rfind(". ", 0, lo), text.rfind("\n", 0, lo)
    start = max(dot + 2 if dot != -1 else 0, nl + 1 if nl != -1 else 0)
    ends = [i for i in (text.find(". ", hi), text.find("\n", hi)) if i != -1]
    end = min(ends) if ends else len(text)
    named = set(_TOK.findall(subject.lower().replace("_", " ")))
    words = lambda t: [w for w in _TOK.findall(t.lower()) if w not in named]  # noqa: E731
    return words(text[start:lo]) + [_VALUE] + words(text[hi:end])


def statement(g, f: Fact) -> List[str]:
    """The fact's sentence, from the text it was read in: an ended fact comes from an earlier version."""
    from p2_estimation.fact_extractor import extract_values
    versions = g.content_versions(f.artifact_id)
    text = versions[-1]
    if f.t_invalid is not None and len(versions) > 1:
        lo, hi = f.span
        text = next((t for t in reversed(versions[:-1]) if any(v.value == f.value for v in extract_values(t[lo:hi]))),
                    versions[-2])
    return statement_tokens(text, f.span, f.subject)


def wording_similarity(a: Sequence[str], b: Sequence[str]) -> float:
    """Share of the shorter statement's words that the other one repeats in the same order (the value excluded).
    Normalising by the shorter one keeps a copy recognisable after 'Reminder for the team' is put in front of it."""
    n = min(len(a), len(b)) - 1
    if n <= 0:
        return 0.0
    m = sum(x.size for x in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks())
    return max(0.0, min(1.0, (m - 1) / n))


# ─────────────────────────────── lineage ───────────────────────────────
class Lineage(Protocol):
    name: str

    def same_origin(self, a: Fact, b: Fact) -> bool: ...


class NoLineage:
    name = "none"

    def same_origin(self, a: Fact, b: Fact) -> bool:
        return False


class RecordedLineage:
    name = "recorded"

    def __init__(self, log):
        self.log = log

    def same_origin(self, a: Fact, b: Fact) -> bool:
        return self.log.origin_of(a.artifact_id) == self.log.origin_of(b.artifact_id)


class LinkLineage:
    name = "links"
    EDGES = ("CONTAINS", "DUPLICATES", "DERIVED_FROM")

    def __init__(self, graph):
        self.g = graph

    def same_origin(self, a: Fact, b: Fact) -> bool:
        return any(b.artifact_id in (e.src, e.dst) for e in self.g.neighbors(a.artifact_id, edge_types=self.EDGES))


class WordingLineage:
    name = "wording"

    def __init__(self, graph, threshold: float = WORDING_THRESHOLD):
        self.g, self.threshold = graph, threshold

    def score(self, a: Fact, b: Fact) -> float:
        return wording_similarity(statement(self.g, a), statement(self.g, b))

    def same_origin(self, a: Fact, b: Fact) -> bool:
        return self.score(a, b) >= self.threshold


# ─────────────────────────────── ledger ───────────────────────────────
@dataclass(frozen=True)
class Dispute:
    """An edit whose old value independent sources still state."""
    key: Tuple[str, str]
    old: Claim
    new: Claim
    against: Tuple[str, ...]            # independent origins of the old value, the edited page's own line excluded
    supporting: Tuple[str, ...]         # the same for the new value


class ClaimLedger:
    def __init__(self, graph, lineage: Optional[Lineage] = None, *, min_independent: int = 1, registry=None,
                 require_name: bool = True):
        """require_name=False only to measure what the naming rule prevents."""
        if min_independent < 1:
            raise ValueError("min_independent must be at least 1")
        self.g, self.reg = graph, registry
        self.lineage = lineage or WordingLineage(graph)
        self.min_independent, self.require_name = min_independent, require_name

    # ───────────────────────────── rows ─────────────────────────────
    def groups(self, facts: Sequence[Fact], first: Optional[str] = None) -> List[Tuple[str, Set[str]]]:
        """(origin, holders) per independent source among statements of ONE value. The origin is `first` if it is in
        the group, else the most authoritative holder, else the oldest: a label, since inferred lineage has no
        direction."""
        by_art: Dict[str, Fact] = {}
        for f in sorted(facts, key=lambda f: f.fact_id):
            by_art.setdefault(f.artifact_id, f)
        arts = sorted(by_art)
        parent = {a: a for a in arts}

        def find(x: str) -> str:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for i, a in enumerate(arts):
            for b in arts[i + 1:]:
                ra, rb = find(a), find(b)
                if ra != rb and (document_of(a) == document_of(b)
                                 or self.lineage.same_origin(by_art[a], by_art[b])):
                    parent[max(ra, rb)] = min(ra, rb)
        out: Dict[str, Set[str]] = {}
        for a in arts:
            out.setdefault(find(a), set()).add(a)

        def rank(a: str):
            f = by_art[a]
            src = self.reg.source(f.source_id) if self.reg is not None else None
            return (a != first, src.authority_tier if src else 9, f.t_created or datetime.max, a)
        return sorted((min(g, key=rank), g) for g in out.values())

    def claim(self, facts: Sequence[Fact]) -> Claim:
        """The ledger row for statements of one value."""
        return self._row(facts[0], self.groups(facts))

    def _row(self, like: Fact, gs: Sequence[Tuple[str, Set[str]]]) -> Claim:
        return Claim(like.subject, like.attribute, claim_value(like), like.value_type, tuple(o for o, _ in gs),
                     tuple(sorted((a, o) for o, g in gs for a in g if a != o)), self.lineage.name)

    # ───────────────────────────── table ─────────────────────────────
    def refresh(self, keys: Iterable[Tuple[str, str]], at: datetime) -> int:
        """Rewrite the rows of these objects from the facts the store holds now. Returns the number of changed rows.
        This also closes a dispute about them."""
        want = set(keys)
        by_value: Dict[Tuple[str, str, str], List[Fact]] = {}
        for f in self.g.all_facts():
            if f.key in want and f.value_type != "TEXT" and self.g.get_node(f.artifact_id).retrievable:
                by_value.setdefault((*f.key, claim_value(f)), []).append(f)
        n = sum(self.g.put_claim(self.claim(fs), at) for _, fs in sorted(by_value.items()))
        for c in self.g.claims():
            if c.key in want and (*c.key, c.value) not in by_value:
                self.g.expire_claim(c.claim_id, at)
                n += 1
        return n

    def build(self, at: datetime) -> int:
        """First pass over the whole store."""
        return self.refresh({f.key for f in self.g.all_facts() if f.value_type != "TEXT"}, at)

    # ───────────────────────────── independent sources ─────────────────────────────
    def names(self, artifact_id: str, subject: str) -> bool:
        """Does the chunk, or the title of its document, name the subject?"""
        want = set(_TOK.findall(subject.lower().replace("_", " ")))
        text = self.g.get_node(artifact_id).content
        doc = document_of(artifact_id)
        if doc != artifact_id and self.g.has_node(doc):
            text += " " + self.g.get_node(doc).content
        return bool(want) and len(want & set(_TOK.findall(text.lower()))) >= NAMED_SHARE * len(want)

    def witnesses(self, f: Fact, index, extractor, k: int = WITNESS_K) -> List[Fact]:
        """Chunks that name the subject of `f` and state its value, wherever they are. `index`: the serving BM25 index,
        queried with the subject and the statement itself. Read-only; facts the store already holds are not repeated."""
        said = " ".join(t for t in statement(self.g, f) if t != _VALUE)
        out = []
        for cid, _ in index.search(f"{f.subject.replace('_', ' ')} {said} {f.value}", k=k):
            if document_of(cid) == document_of(f.artifact_id) or not self.g.has_node(cid) \
                    or any(x.key == f.key for x in self.g.facts_for(cid)) or not self.names(cid, f.subject):
                continue
            n = self.g.get_node(cid)
            hit = next((x for x in extractor.extract(n.content, artifact_id=cid, source_id=n.source_id, domain=n.domain,
                                                     t_created=n.t_created, subject_hint=f.subject)
                        if x.key == f.key and same_value(x, f)), None)
            if hit is not None:
                out.append(replace(hit, fact_id=f"{hit.fact_id}@witness"))
        return out

    # ───────────────────────────── the rule ─────────────────────────────
    def disputes(self, changed: str, replaced: Sequence[Fact], current: Sequence[Fact],
                 others: Sequence[Fact]) -> List[Dispute]:
        """`replaced`: the facts the edit ended. `current`: what the page states now. `others`: statements elsewhere,
        read through links included. Read-only."""
        now = {f.key: f for f in current if f.value_type != "TEXT"}
        own = document_of(changed)
        others = [f for f in others if document_of(f.artifact_id) != own and self.g.get_node(f.artifact_id).retrievable]
        out = []
        for old in replaced:
            new = now.get(old.key)
            if new is None or old.value_type == "TEXT":
                continue
            rows, outside = [], []
            for page in (old, new):
                held = [f for f in others if f.key == page.key and same_value(f, page)]
                gs = self.groups([page, *held], first=page.artifact_id)
                known = {f.artifact_id for f in held if self.g.has_fact(f.fact_id)}     # the extractor saw the name
                gs = [(o, g) for o, g in gs if page.artifact_id in g or not self.require_name or g & known
                      or any(self.names(a, page.subject) for a in g)]
                outside.append(tuple(o for o, g in gs if page.artifact_id not in g))
                if page is old:           # the page has moved on: its copies remain, still as ONE source
                    gs = [(min(rest), rest) if o == page.artifact_id else (o, g) for o, g in gs
                          for rest in [g - {page.artifact_id}] if rest]
                rows.append(self._row(page, gs))
            if len(outside[0]) - len(outside[1]) >= self.min_independent:
                out.append(Dispute(old.key, rows[0], rows[1], *outside))
        return out

    def commit(self, touched: Iterable[str], replaced: Sequence[Fact], disputes: Sequence[Dispute],
               at: datetime) -> int:
        """Bring the table up to date after a change was planned and executed. touched: the changed chunk and every
        chunk the plan acted on. Objects in dispute keep both rows, marked, until the page is edited again or
        `refresh` is called for them (a reviewer decided)."""
        touched, fresh = set(touched), {f.key for f in replaced}
        waiting = {c.key for c in self.g.claims() if c.disputed} - fresh
        keys = fresh | {f.key for f in self.g.all_facts(include_invalid=True)
                        if f.artifact_id in touched and f.value_type != "TEXT"}
        n = self.refresh(keys - waiting - {d.key for d in disputes}, at)
        for d in disputes:
            rows = [replace(c, disputed=True) for c in (d.old, d.new)]
            for c in self.g.claims(d.key):
                if c.claim_id not in {r.claim_id for r in rows}:
                    self.g.expire_claim(c.claim_id, at)
                    n += 1
            n += sum(self.g.put_claim(c, at) for c in rows)
        return n
