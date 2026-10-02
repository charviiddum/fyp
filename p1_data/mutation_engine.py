"""
p1_data/mutation_engine.py — controlled change stream with gold impact labels (handoff §5.2, §9).

Owner: P1. The ONLY source of (change, artifact) -> impacted? labels. Edit types follow
the spirit of RippleEdits (Cohen et al., TACL 2024, arXiv:2307.12976): a single fact is
edited and every artifact that restates it should change.

Two gold modes — report them separately:

  FACT_LEVEL  gold = other chunks currently asserting the SAME (subject, attribute) with the
              SAME value as the mutated fact (+ their embeddings). Natural copies, but the gold
              inherits extractor errors (a copy the extractor misses is a silent false negative).
  INJECTED    k copies of the fact's sentence are planted in lower-authority sources with
              paraphrase templates; gold = the planted copies (+ embeddings), exact by
              construction. Lineage is recorded here, NOT added as graph edges unless
              expose_edges=True ("oracle-edge" upper-bound setting). By default estimators
              must discover the copies themselves, exactly as in deployment.

Never build gold from edge_builder output: those edges come from the same MinHash signal
as baseline B3, which would make E1 circular (VALIDITY_REVIEW §F1).
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

from contracts.models import ChangeEvent, Edge, Fact, Node
from p1_data.graph_store import BiTemporalGraph, content_hash

NUMERIC_FACTORS = (0.5, 0.75, 1.25, 1.5, 2.0)
DATE_SHIFTS_DAYS = (-90, -30, -14, 14, 30, 90)
PARAPHRASES = (
    "FYI: {s}",
    "Reminder for the team — {s}",
    "Per the {title} page: {s}",
    "Quick note from the last sync: {s}",
    "As documented, {s_lower}",
)
_NUM_IN_SPAN = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")
_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
           "November", "December"]


@dataclass(frozen=True)
class MutationCase:
    case_id: str
    mode: str                         # FACT_LEVEL | INJECTED
    op: str                           # NUMERIC_SCALE | DATE_SHIFT
    event: ChangeEvent
    artifact_id: str
    fact_id: str
    key: Tuple[str, str]
    old_value: str
    new_value: str
    new_content: str
    effective: datetime
    gold_impacted: FrozenSet[str]
    injected: Tuple[str, ...] = ()


def _fmt_number(orig: str, value: float) -> str:
    decimals = len(orig.split(".")[1]) if "." in orig else 0
    if decimals == 0 and abs(value - round(value)) > 1e-9 and abs(value) < 10:
        decimals = 1                              # 1.5x of '3' -> '4.5', not '4'
    s = f"{value:,.{decimals}f}" if "," in orig else f"{value:.{decimals}f}"
    return s


def _nice(v: float) -> float:
    """Round mutated magnitudes to values a human would write (avoid 187.5 ms)."""
    if v >= 100:
        return float(round(v / 5) * 5)
    if v >= 10:
        return float(round(v))
    return round(v, 1)


class MutationEngine:
    def __init__(self, graph: BiTemporalGraph, *, seed: int = 42, extractor=None):
        self.g = graph
        self.rng = random.Random(seed)
        self.extractor = extractor
        self.lineage: Dict[str, Tuple[str, ...]] = {}         # original chunk -> injected copies
        self._n = 0
        self._index: Optional[Dict[Tuple[str, str, str], set]] = None

    def _value_index(self) -> Dict[Tuple[str, str, str], set]:
        """(subject, attribute, value) -> artifacts. Rebuilt lazily after injections."""
        if self._index is None:
            idx: Dict[Tuple[str, str, str], set] = {}
            for o in self.g.all_facts():
                if o.value_type != "TEXT":
                    idx.setdefault((o.subject, o.attribute, o.value.strip().lower()), set()).add(o.artifact_id)
            self._index = idx
        return self._index

    # ───────────────────────────── candidates ─────────────────────────────
    def candidates(self, *, require_copies: bool = False) -> List[Fact]:
        facts = [f for f in self.g.all_facts() if f.value_type in ("NUMERIC", "DATE")
                 and self.g.has_node(f.artifact_id) and self.g.get_node(f.artifact_id).artifact_type == "CHUNK"
                 and self.g.get_node(f.artifact_id).retrievable]
        if require_copies:
            facts = [f for f in facts if self.fact_level_gold(f)]
        return sorted(facts, key=lambda f: f.fact_id)

    def fact_level_gold(self, f: Fact) -> FrozenSet[str]:
        arts = self._value_index().get((f.subject, f.attribute, f.value.strip().lower()), set())
        gold = {a for a in arts if a != f.artifact_id}
        return frozenset(gold | self._embeddings_of(gold))

    def _embeddings_of(self, chunks) -> set:
        out = set()
        for c in chunks:
            for e in self.g.neighbors(c, edge_types=["EMBEDS"], direction="out"):
                out.add(e.dst)
        return out

    # ───────────────────────────── value edits ─────────────────────────────
    def mutate_value(self, f: Fact, content: str) -> Tuple[str, str, str]:
        """Returns (op, new_surface_text_for_span, new canonical value)."""
        lo, hi = f.span
        surface = content[lo:hi]
        if f.value_type == "NUMERIC":
            m = _NUM_IN_SPAN.search(surface)
            if not m:
                raise ValueError(f"no number in span {surface!r} of {f.fact_id}")
            orig = m.group(0)
            old = float(orig.replace(",", ""))
            ratio = f.numeric_value / old if old else 1.0     # canonical value may be unit-scaled (s -> ms)
            factor = self.rng.choice(NUMERIC_FACTORS)
            new_num = _nice(old * factor)
            if new_num == old:
                new_num = _nice(old * 2.0)
            new_surface = surface[:m.start()] + _fmt_number(orig, new_num) + surface[m.end():]
            return "NUMERIC_SCALE", new_surface, f"{new_num * ratio:g} {f.unit}"
        d = datetime.fromisoformat(f.value) + timedelta(days=self.rng.choice(DATE_SHIFTS_DAYS))
        if re.fullmatch(r"20\d{2}-\d{2}-\d{2}", surface.strip()):
            new_surface = d.date().isoformat()
        else:
            new_surface = f"{_MONTHS[d.month - 1]} {d.day}, {d.year}"
        return "DATE_SHIFT", new_surface, d.date().isoformat()

    # ───────────────────────────── injection ─────────────────────────────
    def _sentence_of(self, f: Fact, content: str) -> str:
        lo, hi = f.span
        start = max(content.rfind(". ", 0, lo) + 2, content.rfind("\n", 0, lo) + 1, 0)
        end_candidates = [i for i in (content.find(". ", hi), content.find("\n", hi)) if i != -1]
        end = (min(end_candidates) + 1) if end_candidates else len(content)
        return content[start:end].strip()

    def inject_copies(self, f: Fact, k: int, sources: Sequence[str], at: datetime,
                      expose_edges: bool = False, inherit_subject: bool = False,
                      templates: Optional[Sequence[str]] = None) -> Tuple[str, ...]:
        """inherit_subject=False (default): a planted chat/email copy gets a subject only if its
        own text names an entity — as in deployment. True would hand the detector the answer."""
        src_node = self.g.get_node(f.artifact_id)
        title = next((e.src for e in self.g.neighbors(f.artifact_id, edge_types=["PARENT_OF"], direction="in")), "")
        title = self.g.get_node(title).content if title else "policy"
        sent = self._sentence_of(f, src_node.content)
        made = []
        for i in range(k):
            tpl = self.rng.choice(list(templates or PARAPHRASES))
            text = tpl.format(s=sent, s_lower=sent[:1].lower() + sent[1:], title=title[:60])
            cid = f"inj:{f.artifact_id}:{self._n}:{i}"
            src = sources[i % len(sources)]
            self.g.add_node(Node(cid, "CHUNK", src, src_node.domain, text, content_hash(text), t_created=at))
            eid = f"emb:{cid}"
            self.g.add_node(Node(eid, "EMBEDDING", src, src_node.domain, "", t_created=at))
            self.g.add_edge(Edge(f"em:{cid}", cid, eid, "EMBEDS", 1.0, t_created=at))
            if expose_edges:
                self.g.add_edge(Edge(f"dup:{cid}->{f.artifact_id}", cid, f.artifact_id, "DUPLICATES", 1.0, t_created=at))
            if self.extractor is not None:
                for nf in self.extractor.extract(text, artifact_id=cid, source_id=src, domain=src_node.domain,
                                                 t_created=at, t_valid=f.t_valid,
                                                 subject_hint=f.subject if inherit_subject else None):
                    self.g.add_fact(nf)
            made.append(cid)
        self._index = None
        self.lineage[f.artifact_id] = tuple(made) + self.lineage.get(f.artifact_id, ())
        return tuple(made)

    # ───────────────────────────── cases ─────────────────────────────
    def make_case(self, f: Fact, *, mode: str = "FACT_LEVEL", at: datetime, effective: datetime,
                  k_inject: int = 2, inject_sources: Sequence[str] = ("slack", "gmail"),
                  expose_edges: bool = False) -> MutationCase:
        self._n += 1
        node = self.g.get_node(f.artifact_id)
        injected: Tuple[str, ...] = ()
        if mode == "INJECTED":
            injected = self.inject_copies(f, k_inject, inject_sources, at, expose_edges)
            # planted copies are exact gold; natural copies are impacted too, so include them
            gold = frozenset(set(injected) | self._embeddings_of(injected)) | self.fact_level_gold(f)
        elif mode == "FACT_LEVEL":
            gold = self.fact_level_gold(f)
        else:
            raise ValueError(mode)
        op, new_surface, new_value = self.mutate_value(f, node.content)
        lo, hi = f.span
        new_content = node.content[:lo] + new_surface + node.content[hi:]
        ev = ChangeEvent(f"mut_{self._n:05d}", f.artifact_id, "UPDATE", content_hash(new_content), at)
        return MutationCase(ev.event_id, mode, op, ev, f.artifact_id, f.fact_id, f.key, f.value, new_value,
                            new_content, effective, gold, injected)

    def generate(self, n: int, *, mode: str = "FACT_LEVEL", at: datetime, effective: datetime,
                 require_gold: bool = True, **kw) -> List[MutationCase]:
        pool = self.candidates(require_copies=(mode == "FACT_LEVEL" and require_gold))
        picked = self.rng.sample(pool, min(n, len(pool)))
        return [self.make_case(f, mode=mode, at=at, effective=effective, **kw) for f in picked]


def make_poison_case(engine: MutationEngine, f: Fact, source: str, *, at: datetime,
                     effective: datetime) -> MutationCase:
    """ADVERSARIAL (planted): copy fact `f` into a lower-authority `source`, then EDIT that copy to a
    wrong value. The edit is the change event — the newest, dated claim. The truth stays f's value,
    which the authoritative holder still states. The copy inherits f's subject, i.e. detection is
    ASSUMED, so the experiment isolates the trust decision (VALIDITY_REVIEW §L)."""
    # neutral wording: a title in the copy (one PARAPHRASES template) can hand the entity resolver a
    # DIFFERENT subject, and the planted copy would no longer state the same fact
    (cid,) = engine.inject_copies(f, 1, [source], at, inherit_subject=True, templates=("FYI: {s}",))
    copy_fact = next((x for x in engine.g.facts_for(cid) if x.key == f.key and x.value_type == f.value_type), None)
    if copy_fact is None:
        raise ValueError(f"planted copy of {f.fact_id} yielded no matching fact")
    case = engine.make_case(copy_fact, mode="FACT_LEVEL", at=at, effective=effective)
    return replace(case, injected=(cid,), mode="ADVERSARIAL")
