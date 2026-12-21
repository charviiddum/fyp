"""
p2_estimation/conflict_detector.py — blocking + pairwise conflict test (handoff §7 L3).

Owner: P2.

1. Blocking. Typed facts are already canonicalised to (subject, attribute), so
   exact key blocking is complete for them. TEXT facts use MinHash-LSH over
   word shingles (Broder, 1997, 'On the resemblance and containment of
   documents'); see Papadakis et al. (2020, ACM CSUR) for why blocking recall
   must be measured — a pair missed here is invisible forever.
2. Typed test. A value difference is a conflict ONLY if the facts' world-time
   validity intervals overlap. Disjoint intervals are a succession and yield a
   Supersession (-> SUPERSEDES edge), per the bi-temporal model of Zep/Graphiti
   (arXiv:2501.13956).
3. TEXT facts go to an NLI scorer (pluggable). Following WikiContradiction
   (Hsu et al., 2021, arXiv:2111.08543) only top-K pairs per artifact pair are
   scored; the threshold is calibrated on ContraDoc (arXiv:2311.09182) to
   precision >= 0.85. The reference scorer below is a deterministic lexical
   stand-in so tests run offline — it is NOT a research baseline.

Fixes vs. the handoff draft:
  * relative numeric difference is symmetric: |a-b| / max(|a|,|b|). The draft
    divided by |a| only, so conflict(a,b) != conflict(b,a).
  * validity-overlap check is implemented, not just described.
"""
from __future__ import annotations

import hashlib
import itertools
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from contracts.models import Conflict, Fact, Supersession

NUM_TOL = 0.01          # handoff §14 Q3: calibrate on the adjudicated sample in week 12


# ─────────────────────────────── blocking ───────────────────────────────
def _shingles(text: str, k: int = 3) -> Set[str]:
    toks = re.findall(r"[a-z0-9$]+", text.lower())
    return {" ".join(toks[i:i + k]) for i in range(max(1, len(toks) - k + 1))} if toks else set()


class MinHashLSH:
    """MinHash-LSH (Broder, 1997), vectorised with numpy. Each shingle is hashed once
    (blake2b -> uint64 mod 2^61-1); the num_perm permutations are universal hashes
    (a·x + b) mod p computed as one matrix op. bands*rows = num_perm;
    candidate threshold ≈ (1/bands)^(1/rows) (default 16x4 -> ≈0.50 Jaccard)."""

    _P = np.uint64((1 << 61) - 1)

    def __init__(self, num_perm: int = 64, bands: int = 16, seed: int = 13):
        if num_perm % bands:
            raise ValueError("num_perm must be divisible by bands")
        self.num_perm, self.bands, self.rows = num_perm, bands, num_perm // bands
        rng = np.random.default_rng(seed)
        # keep a, b < 2^30 so a*x (x < 2^61 reduced to < 2^32 below) never overflows uint64
        self._a = rng.integers(1, 1 << 30, size=num_perm, dtype=np.uint64)
        self._b = rng.integers(0, 1 << 30, size=num_perm, dtype=np.uint64)

    @staticmethod
    def _base_hashes(shingles: Set[str]) -> np.ndarray:
        return np.fromiter((int.from_bytes(hashlib.blake2b(x.encode(), digest_size=4).digest(), "big")
                            for x in shingles), dtype=np.uint64, count=len(shingles))

    def signature(self, shingles: Set[str]) -> Tuple[int, ...]:
        if not shingles:
            return tuple([int(self._P)] * self.num_perm)
        x = self._base_hashes(shingles)                               # < 2^32
        h = (np.outer(x, self._a) + self._b) % self._P               # (n_shingles, num_perm)
        return tuple(int(v) for v in h.min(axis=0))

    def candidate_pairs(self, items: Dict[str, str], k: int = 3) -> Set[Tuple[str, str]]:
        buckets: Dict[Tuple[int, Tuple[int, ...]], List[str]] = defaultdict(list)
        for iid in sorted(items):
            sig = self.signature(_shingles(items[iid], k))
            for b in range(self.bands):
                buckets[(b, sig[b * self.rows:(b + 1) * self.rows])].append(iid)
        pairs: Set[Tuple[str, str]] = set()
        for ids in buckets.values():
            if len(ids) > 200:        # degenerate bucket (boilerplate); skip rather than go quadratic
                continue
            for a, c in itertools.combinations(sorted(set(ids)), 2):
                pairs.add((a, c))
        return pairs


def jaccard(a: str, b: str, k: int = 3) -> float:
    sa, sb = _shingles(a, k), _shingles(b, k)
    return len(sa & sb) / len(sa | sb) if sa | sb else 0.0


def block(facts: Sequence[Fact], lsh: Optional[MinHashLSH] = None) -> Set[Tuple[str, str]]:
    """Union of exact-key blocks (typed) and LSH blocks (TEXT). Pairs are (fact_id, fact_id), sorted."""
    pairs: Set[Tuple[str, str]] = set()
    by_key: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for f in facts:
        if f.value_type != "TEXT":
            by_key[f.key].append(f.fact_id)
    for ids in by_key.values():
        pairs.update(tuple(sorted(p)) for p in itertools.combinations(ids, 2))
    text = {f.fact_id: f.value for f in facts if f.value_type == "TEXT"}
    if len(text) > 1:
        pairs |= (lsh or MinHashLSH()).candidate_pairs(text)
    # same artifact never conflicts with itself at the fact level we care about
    fmap = {f.fact_id: f for f in facts}
    return {p for p in pairs if fmap[p[0]].artifact_id != fmap[p[1]].artifact_id}


_CTX_TOK = re.compile(r"[a-z][a-z0-9\-]+")
_CTX_STOP = frozenset("""a an the and or of to in on for with is are was were be by at as it this that from
    per our we you your their they has have will should must can may not all any each than then when while
    target limit set sets currently now new value values up under over about""".split())


def _context_tokens(text: str, span: Tuple[int, int], window: int = 12) -> Set[str]:
    left = _CTX_TOK.findall(text[:span[0]].lower())[-window:]
    right = _CTX_TOK.findall(text[span[1]:].lower())[:window]
    return {t for t in left + right if t not in _CTX_STOP and len(t) > 2}


def context_blocking(facts: Sequence[Fact], text_of: Callable[[Fact], str], *, threshold: float = 0.3,
                     window: int = 12, max_group: int = 400) -> Set[Tuple[str, str]]:
    """Second blocking pass for facts whose SUBJECTS differ only because no entity was
    found (title fallback). Same attribute + unit, and context-window token Jaccard
    >= threshold. Groups larger than max_group are skipped (report how many)."""
    groups: Dict[Tuple[str, Optional[str], str], List[Fact]] = defaultdict(list)
    for f in facts:
        if f.value_type != "TEXT":
            groups[(f.attribute, f.unit, f.value_type)].append(f)
    pairs: Set[Tuple[str, str]] = set()
    context_blocking.skipped_groups = 0
    for grp in groups.values():
        if len(grp) < 2:
            continue
        if len(grp) > max_group:
            context_blocking.skipped_groups += 1
            continue
        ctx = {f.fact_id: _context_tokens(text_of(f), f.span, window) for f in grp}
        for a, b in itertools.combinations(sorted(grp, key=lambda f: f.fact_id), 2):
            if a.subject == b.subject or a.artifact_id == b.artifact_id:
                continue                          # already covered by key blocking / same chunk
            ca, cb = ctx[a.fact_id], ctx[b.fact_id]
            if ca and cb and len(ca & cb) / len(ca | cb) >= threshold:
                pairs.add((a.fact_id, b.fact_id))
    return pairs


def blocking_recall(candidate_pairs: Set[Tuple[str, str]], gold_pairs: Iterable[Tuple[str, str]]) -> float:
    """Required honesty metric (handoff §7 L3 step 1): report on ~200 hand-labelled pairs."""
    gold = {tuple(sorted(p)) for p in gold_pairs}
    return 1.0 if not gold else len(gold & candidate_pairs) / len(gold)


# ─────────────────────────────── temporal logic ───────────────────────────────
def intervals_overlap(a: Fact, b: Fact) -> bool:
    """Half-open [t_valid, t_invalid). Missing bounds are unbounded."""
    a_lo, a_hi = a.t_valid or datetime.min, a.t_invalid or datetime.max
    b_lo, b_hi = b.t_valid or datetime.min, b.t_invalid or datetime.max
    return a_lo < b_hi and b_lo < a_hi


# ─────────────────────────────── pairwise tests ───────────────────────────────
@dataclass(frozen=True)
class PairVerdict:
    conflict: Optional[Conflict] = None
    supersession: Optional[Supersession] = None


def _cid(a: Fact, b: Fact) -> str:
    x, y = sorted((a.fact_id, b.fact_id))
    return "c:" + hashlib.sha1(f"{x}|{y}".encode()).hexdigest()[:12]


def _mk(a: Fact, b: Fact, kind: str, score: float, now: datetime) -> Conflict:
    x, y = sorted((a, b), key=lambda f: f.fact_id)
    return Conflict(conflict_id=_cid(a, b), fact_a=x.fact_id, fact_b=y.fact_id, artifact_a=x.artifact_id,
                    artifact_b=y.artifact_id, kind=kind, score=round(min(1.0, max(0.0, score)), 6),
                    detected_at=now, domain_a=x.domain, domain_b=y.domain)


def typed_conflict(a: Fact, b: Fact, now: datetime, num_tol: float = NUM_TOL,
                   check_subject: bool = True) -> PairVerdict:
    same_obj = a.key == b.key if check_subject else a.attribute == b.attribute
    if not same_obj or a.value_type != b.value_type or a.value_type == "TEXT":
        return PairVerdict()
    differs, kind, score = False, "", 0.0
    if a.value_type == "NUMERIC":
        if a.unit != b.unit:
            differs, kind, score = True, "UNIT_MISMATCH", 0.8
        else:
            denom = max(abs(a.numeric_value or 0.0), abs(b.numeric_value or 0.0), 1e-9)
            rel = abs((a.numeric_value or 0.0) - (b.numeric_value or 0.0)) / denom
            if rel > num_tol:
                differs, kind, score = True, "NUMERIC_MISMATCH", min(1.0, 0.5 + rel)
    elif a.value.strip().lower() != b.value.strip().lower():
        differs, kind, score = True, f"{a.value_type}_MISMATCH", 1.0
    if not differs:
        return PairVerdict()
    if not intervals_overlap(a, b):
        newer, older = (a, b) if (a.t_valid or datetime.min) > (b.t_valid or datetime.min) else (b, a)
        return PairVerdict(supersession=Supersession(newer.fact_id, older.fact_id,
                                                     newer.t_valid or now))
    return PairVerdict(conflict=_mk(a, b, kind, score, now))


# NLI scorer signature: (premise, hypothesis) -> P(contradiction)
NLIScorer = Callable[[str, str], float]


def lexical_negation_scorer(p: str, h: str) -> float:
    """Offline stand-in. Replace with a cross-encoder MNLI model
    (roberta-large-mnli or deberta-v3 fine-tuned on MNLI) — handoff §14 Q2."""
    neg = re.compile(r"\b(not|no|never|without|cannot|can't|isn't|aren't|don't|doesn't)\b", re.I)
    sp, sh = _shingles(p, 1), _shingles(h, 1)
    if not sp or not sh:
        return 0.0
    overlap = len(sp & sh) / len(sp | sh)
    polarity_flip = bool(neg.search(p)) != bool(neg.search(h))
    return round(overlap * (0.95 if polarity_flip else 0.1), 6)


class ConflictDetector:
    def __init__(self, nli: Optional[NLIScorer] = None, nli_threshold: float = 0.5,
                 top_k_per_artifact_pair: int = 3, num_tol: float = NUM_TOL,
                 multi_valued: Optional[set] = None):
        self.nli = nli or lexical_negation_scorer
        self.nli_threshold = nli_threshold
        # Attributes whose subjects legitimately hold SEVERAL values (characters, has part ...): differing values
        # are additions, not conflicts. Found on real TemporalWiki data (step 8); every earlier corpus held
        # single-valued configuration facts only.
        self.multi_valued = {a.lower() for a in (multi_valued or ())}
        self.top_k = top_k_per_artifact_pair
        self.num_tol = num_tol

    CONTEXT_PAIR_DISCOUNT = 0.8     # context-blocked pairs are less certain to be the same object

    def detect(self, facts: Sequence[Fact], now: datetime,
               pairs: Optional[Set[Tuple[str, str]]] = None,
               context_pairs: Optional[Set[Tuple[str, str]]] = None) -> Tuple[List[Conflict], List[Supersession]]:
        fmap = {f.fact_id: f for f in facts}
        pairs = set(pairs if pairs is not None else block(facts))
        context_pairs = {tuple(sorted(p)) for p in (context_pairs or set())} - pairs
        pairs |= context_pairs
        conflicts: Dict[str, Conflict] = {}
        sups: Dict[Tuple[str, str], Supersession] = {}
        text_scored: Dict[Tuple[str, str], List[Tuple[float, Fact, Fact]]] = defaultdict(list)
        for x, y in sorted(pairs):
            a, b = fmap[x], fmap[y]
            if a.value_type == "TEXT" and b.value_type == "TEXT":
                s = self.nli(a.value, b.value)
                if s >= self.nli_threshold and intervals_overlap(a, b):
                    text_scored[tuple(sorted((a.artifact_id, b.artifact_id)))].append((s, a, b))
                continue
            via_ctx = (x, y) in context_pairs
            if a.attribute.lower() in self.multi_valued:
                continue                                   # set-valued attribute: a different value is an addition
            v = typed_conflict(a, b, now, self.num_tol, check_subject=not via_ctx)
            if v.conflict:
                c = v.conflict
                if via_ctx:
                    c = Conflict(**{**c.__dict__, "score": round(c.score * self.CONTEXT_PAIR_DISCOUNT, 6)})
                conflicts[c.conflict_id] = c
            elif v.supersession:
                sups[(v.supersession.newer_fact, v.supersession.older_fact)] = v.supersession
        for _, scored in sorted(text_scored.items()):
            for s, a, b in sorted(scored, key=lambda t: (-t[0], t[1].fact_id))[: self.top_k]:
                c = _mk(a, b, "NLI_CONTRADICTION", s, now)
                conflicts[c.conflict_id] = c
        return sorted(conflicts.values(), key=lambda c: c.conflict_id), list(sups.values())


def precision_at_threshold(scores_labels: Sequence[Tuple[float, int]], threshold: float) -> float:
    pred = [(s >= threshold, y) for s, y in scores_labels]
    tp = sum(1 for p, y in pred if p and y)
    fp = sum(1 for p, y in pred if p and not y)
    return 1.0 if tp + fp == 0 else tp / (tp + fp)


def calibrate_threshold(scores_labels: Sequence[Tuple[float, int]], min_precision: float = 0.85) -> float:
    """Lowest threshold whose precision >= min_precision (maximises recall under the precision floor).
    Run on the ContraDoc dev split; freeze before touching test data."""
    for t in sorted({s for s, _ in scores_labels}):
        if precision_at_threshold(scores_labels, t) >= min_precision:
            return t
    return 1.0


# ─────────────────────────────── Phase 2: link-aware candidate generation ───────────────────────────────
def linked_fact_pairs(facts: Sequence[Fact], graph, *, edge_types: Sequence[str] = ("CONTAINS", "SIMILAR_TO"),
                      min_weight: float = 0.0, as_of: Optional[datetime] = None) -> Set[Tuple[str, str]]:
    """Fact pairs whose chunks are joined by a cross-source link edge and that share attribute and value type but
    NOT the exact subject (identical subjects are already exact-key blocked). Intended as ConflictDetector.detect
    `context_pairs`: subject check relaxed, score discounted. Cost is O(link edges × facts per chunk), not
    O(facts²), which is the point — the links pick the few pairs worth an NLI / typed test."""
    by_art: Dict[str, List[Fact]] = defaultdict(list)
    for f in facts:
        if f.value_type != "TEXT":
            by_art[f.artifact_id].append(f)
    pairs: Set[Tuple[str, str]] = set()
    seen: Set[Tuple[str, str]] = set()
    for t in edge_types:
        for e in graph.edges(t, as_of=as_of):
            if e.weight < min_weight:
                continue
            key = tuple(sorted((e.src, e.dst)))
            if key in seen:
                continue
            seen.add(key)
            for a in by_art.get(e.src, ()):
                for b in by_art.get(e.dst, ()):
                    if a.attribute == b.attribute and a.value_type == b.value_type and a.subject != b.subject:
                        pairs.add(tuple(sorted((a.fact_id, b.fact_id))))
    return pairs
