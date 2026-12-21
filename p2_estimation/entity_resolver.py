"""
p2_estimation/entity_resolver.py — cross-document entity resolution (Phase 2, module M4).

Owner: P2. Phase 1 keys every typed fact by (subject, attribute) with an EXACT subject string, so the same
service written "Orion", "Project Orion" and "orion-api" in three sources is three objects: their facts are never
blocked together and their conflicts are invisible (context_blocking only rescues facts whose subject was the
title fallback). This module decides which subject strings name the same real-world entity.

Pipeline (the classic ER decomposition; Christen 2012; Papadakis et al., ACM CSUR 2020):
  1. normalise   lower-case, unify '&'/'and', strip punctuation, corporate suffixes and generic head words
                 ('project', 'team', 'service', ...) — the generic list is configurable.
  2. block       candidate pairs share a rare informative token, an acronym key, or a 4-char prefix key;
                 blocks larger than `max_block` are skipped (and counted) instead of going quadratic.
  3. compare     feature vector per pair: token Jaccard, char-trigram Jaccard, token containment,
                 edit ratio, acronym match, number/version mismatch, attribute-context Jaccard,
                 optional embedding cosine.
  4. decide      score = logistic(w·x); default weights are a [DESIGN] prior. fit() learns them by logistic
                 regression on construction-derived pairs (eval/entity_resolution_eval.py) — a lightweight
                 stand-in for a supervised matcher such as Ditto (Li et al., PVLDB 2020).
  5. cluster     union-find over accepted pairs, with a guard: a merge is refused if it would join two
                 clusters containing a known hard-negative (different numbers/versions).

Outputs: EntityResolution (mention -> entity id, canonical name), SAME_ENTITY chunk edges, and extra fact pairs
for conflict blocking (resolved_fact_pairs). Same-entity is deliberately NOT an impact-propagation path
(TRACE weight 0): for FACT_LEVEL it would approximate the gold definition (VALIDITY_REVIEW: same_key leak).
"""
from __future__ import annotations

import difflib
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from itertools import combinations
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from contracts.models import Edge, Fact

CORP_SUFFIXES = frozenset("inc incorporated ltd limited llc corp corporation co plc gmbh pvt".split())
GENERIC_HEADS = frozenset("""the project projects team service services system platform program initiative
    app application api tool module product""".split())
_SPLIT = re.compile(r"[^a-z0-9]+")
_NUM = re.compile(r"\d+")

FEATURES = ("tok_jacc_idf", "residual_tri_jacc", "tok_cont_idf", "residual_edit", "acronym", "num_mismatch", "ctx_jacc", "emb_cos")
# [DESIGN] prior — weights before fitting. Number mismatch is a strong negative (v2 vs v3). Attribute context is
# weak (many entities share attribute TYPES: every service has a latency target) — smoke run merged two services on it.
DEFAULT_WEIGHTS = np.array([2.5, 2.0, 1.5, 1.5, 2.5, -6.0, 0.3, 1.0], dtype=np.float64)
DEFAULT_BIAS = -3.2


def raw_tokens(s: str) -> List[str]:
    s = (s or "").lower().replace("&", " and ")
    s = re.sub(r"([a-z])([0-9])", r"\1 \2", s)
    return [t for t in _SPLIT.split(s) if t]


def normalise(s: str, generic: Iterable[str] = GENERIC_HEADS) -> str:
    """Canonical surface form. Generic heads are dropped only if something informative remains."""
    toks = [t for t in raw_tokens(s) if t not in CORP_SUFFIXES]
    gen = set(generic)
    core = [t for t in toks if t not in gen]
    return " ".join(core or toks)


def acronym(s: str) -> str:
    toks = [t for t in raw_tokens(s) if t not in CORP_SUFFIXES and t not in GENERIC_HEADS and t != "and"]
    return "".join(t[0] for t in toks) if len(toks) >= 2 else ""


def _trigrams(s: str) -> Set[str]:
    s = f"  {s} "
    return {s[i:i + 3] for i in range(len(s) - 2)}


def _jacc(a: Set, b: Set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def mention_kind(text: str) -> str:
    """'title' for document-title subjects (the extractor's title fallback: underscore-joined, 4+ informative
    tokens; or 5+ informative tokens however written), else 'term' (product, component, company or concept names).
    The two kinds are never merged with each other: a runbook ABOUT inference-api is not inference-api."""
    n = len(normalise(text.replace("_", " ")).split())
    return "title" if n >= 5 or ("_" in text and n >= 4) else "term"


@dataclass(frozen=True)
class Mention:
    """One distinct subject string, with the attributes it is used with (context) and where it occurs."""
    text: str
    norm: str
    attributes: frozenset = frozenset()
    artifacts: frozenset = frozenset()


def mentions_from_facts(facts: Sequence[Fact], *, skip: Iterable[str] = ("_unknown",)) -> List[Mention]:
    attrs: Dict[str, Set[str]] = defaultdict(set)
    arts: Dict[str, Set[str]] = defaultdict(set)
    skip = set(skip)
    for f in facts:
        if f.subject in skip or f.attribute == "_text":
            continue
        attrs[f.subject].add(f.attribute)
        arts[f.subject].add(f.artifact_id)
    return [Mention(s, normalise(s.replace("_", " ")), frozenset(attrs[s]), frozenset(arts[s])) for s in sorted(attrs)]


def token_idf(mentions: Sequence[Mention]) -> Dict[str, float]:
    """idf of normalised tokens over the mention collection. Title-fallback subjects share boilerplate tokens
    ('operations guide part 1'); unweighted overlap merged 'atlas_batch_operations_guide_part_1' with
    'lyra_cache_operations_guide_part_1' in the Review 1 smoke run. Weighting by idf removes that."""
    df = Counter(t for m in mentions for t in set(m.norm.split()))
    n = max(1, len(mentions))
    return {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}


def _wjacc(a: Set[str], b: Set[str], idf: Optional[Mapping[str, float]]) -> Tuple[float, float]:
    """(weighted Jaccard, weighted containment of the smaller side)."""
    if not a or not b:
        return 0.0, 0.0
    w = (lambda t: idf.get(t, max(idf.values(), default=1.0))) if idf else (lambda t: 1.0)
    inter = sum(w(t) for t in a & b)
    union = sum(w(t) for t in a | b)
    small = min(sum(w(t) for t in a), sum(w(t) for t in b))
    return (inter / union if union else 0.0), (inter / small if small else 0.0)


def pair_features(a: Mention, b: Mention, emb: Optional[Callable[[str], np.ndarray]] = None,
                  idf: Optional[Mapping[str, float]] = None) -> np.ndarray:
    ta, tb = set(a.norm.split()), set(b.norm.split())
    wj, wc = _wjacc(ta, tb, idf)
    na, nb = set(_NUM.findall(a.text)), set(_NUM.findall(b.text))
    ac_a, ac_b = acronym(a.text.replace("_", " ")), acronym(b.text.replace("_", " "))
    acr = float(bool((ac_a and ac_a == b.norm.replace(" ", "")) or (ac_b and ac_b == a.norm.replace(" ", ""))))
    cos = 0.0
    if emb is not None:
        va, vb = emb(a.norm), emb(b.norm)
        cos = float(np.dot(va, vb))
    # character evidence on the RESIDUAL tokens (what the two names do not share): a typo ('gatewya' vs 'gateway')
    # has similar residuals, two different names sharing boilerplate ('atlas batch …' vs 'lyra cache …') do not
    ra, rb = " ".join(sorted(ta - tb)), " ".join(sorted(tb - ta))
    if not ra and not rb:
        tri, edit = 1.0, 1.0
    elif not ra or not rb:
        # one name extends the other with INFORMATIVE tokens (generic heads and corporate suffixes are already gone
        # from norm): 'inference' vs 'inference runtime', or a product term inside a document title. That is a
        # more specific, different thing, not an alias — real-corpus adjudication found 52 of 80 accepted merges of
        # this shape (docs/annotations/er_adjudication_labelled.csv). Was 0.5, which let containment carry them.
        tri, edit = 0.0, 0.0
    else:
        tri, edit = _jacc(_trigrams(ra), _trigrams(rb)), difflib.SequenceMatcher(None, ra, rb).ratio()
    return np.array([
        wj,
        tri,
        wc,
        edit,
        acr,
        float(bool(na or nb) and na != nb),
        _jacc(set(a.attributes), set(b.attributes)) if a.attributes and b.attributes else 0.0,
        cos,
    ], dtype=np.float64)


@dataclass
class BlockingStats:
    mentions: int = 0
    candidate_pairs: int = 0
    skipped_blocks: int = 0


def candidate_pairs(mentions: Sequence[Mention], *, max_block: int = 200, prefix: int = 4,
                    stats: Optional[BlockingStats] = None) -> Set[Tuple[int, int]]:
    """Index pairs (i < j) sharing a blocking key: informative token, acronym, or norm prefix."""
    stats = stats if stats is not None else BlockingStats()
    stats.mentions = len(mentions)
    blocks: Dict[str, List[int]] = defaultdict(list)
    for i, m in enumerate(mentions):
        keys = {f"t:{t}" for t in m.norm.split() if len(t) >= 3 and not t.isdigit()}
        compact = m.norm.replace(" ", "")
        if len(compact) >= prefix:
            keys.add(f"p:{compact[:prefix]}")
        ac = acronym(m.text.replace("_", " "))
        if ac:
            keys.add(f"a:{ac}")
        if len(compact) <= 6:
            keys.add(f"a:{compact}")                    # a short mention may itself be an acronym
        for k in keys:
            blocks[k].append(i)
    pairs: Set[Tuple[int, int]] = set()
    for ids in blocks.values():
        if len(ids) > max_block:
            stats.skipped_blocks += 1
            continue
        pairs.update(combinations(sorted(set(ids)), 2))
    stats.candidate_pairs = len(pairs)
    return pairs


@dataclass
class EntityResolution:
    entity_of: Dict[str, str]                    # mention text -> entity id
    canonical: Dict[str, str]                    # entity id -> canonical mention
    members: Dict[str, List[str]]                # entity id -> mention texts
    scores: Dict[Tuple[str, str], float] = field(default_factory=dict)   # accepted pairs
    blocking: BlockingStats = field(default_factory=BlockingStats)
    candidates: Dict[Tuple[str, str], float] = field(default_factory=dict)  # every scored pair >= record_floor

    def resolve(self, subject: str) -> str:
        return self.entity_of.get(subject, subject)

    def same(self, a: str, b: str) -> bool:
        return self.resolve(a) == self.resolve(b)

    def multi_mention_entities(self) -> Dict[str, List[str]]:
        return {e: m for e, m in self.members.items() if len(m) > 1}


class _UF:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x


class EntityResolver:
    def __init__(self, threshold: float = 0.5, *, weights: Optional[np.ndarray] = None, bias: float = DEFAULT_BIAS,
                 embed: Optional[Callable[[str], np.ndarray]] = None, max_block: int = 200,
                 record_floor: float = 0.2):
        self.threshold = threshold
        self.record_floor = record_floor      # scored pairs at or above this are kept for adjudication sampling
        self.w = np.array(DEFAULT_WEIGHTS if weights is None else weights, dtype=np.float64)
        self.b = bias
        self.embed = embed
        self.max_block = max_block
        self.fitted = False

    def score(self, a: Mention, b: Mention, idf: Optional[Mapping[str, float]] = None) -> float:
        if a.norm == b.norm:
            return 1.0
        z = float(self.w @ pair_features(a, b, self.embed, idf) + self.b)
        return 1.0 / (1.0 + math.exp(-z))

    def fit(self, pairs: Sequence[Tuple[Mention, Mention]], labels: Sequence[int]) -> "EntityResolver":
        """Logistic regression on labelled pairs (construction-derived; never ERB test entities)."""
        from sklearn.linear_model import LogisticRegression
        ms = {m.text: m for p in pairs for m in p}
        idf = token_idf(list(ms.values()))
        X = np.stack([pair_features(a, b, self.embed, idf) for a, b in pairs])
        y = np.asarray(labels)
        if y.min() == y.max():
            raise ValueError("need both matching and non-matching pairs to fit")
        lr = LogisticRegression(class_weight="balanced", max_iter=1000).fit(X, y)
        self.w, self.b, self.fitted = lr.coef_[0].astype(np.float64), float(lr.intercept_[0]), True
        return self

    def resolve(self, mentions: Sequence[Mention]) -> EntityResolution:
        bs = BlockingStats()
        pairs = candidate_pairs(mentions, max_block=self.max_block, stats=bs)
        # exact normalised duplicates are always the same entity
        by_norm: Dict[str, List[int]] = defaultdict(list)
        for i, m in enumerate(mentions):
            by_norm[m.norm].append(i)
        for ids in by_norm.values():
            pairs.update(combinations(sorted(ids), 2))
        idf = token_idf(mentions)
        kind = [mention_kind(m.text) for m in mentions]
        scored = []
        candidates: Dict[Tuple[str, str], float] = {}
        for i, j in pairs:
            if kind[i] != kind[j] and mentions[i].norm != mentions[j].norm:
                continue                                 # a term and a document title are never one entity
            s = self.score(mentions[i], mentions[j], idf)
            if s >= self.record_floor:
                candidates[(mentions[i].text, mentions[j].text)] = round(s, 4)
            if s >= self.threshold:
                scored.append((s, i, j))
        uf = _UF(len(mentions))
        nums: Dict[int, Set[frozenset]] = {i: {frozenset(_NUM.findall(m.text))} for i, m in enumerate(mentions)}
        accepted: Dict[Tuple[str, str], float] = {}
        for s, i, j in sorted(scored, key=lambda t: (-t[0], t[1], t[2])):     # best pairs merge first
            ri, rj = uf.find(i), uf.find(j)
            if ri == rj:
                accepted[(mentions[i].text, mentions[j].text)] = round(s, 4)
                continue
            # guard against transitive chaining across versions: refuse if the clusters carry different numbers
            ni = {x for x in nums[ri] if x}
            nj = {x for x in nums[rj] if x}
            if ni and nj and ni != nj:
                continue
            uf.p[rj] = ri
            nums[ri] |= nums.pop(rj)
            accepted[(mentions[i].text, mentions[j].text)] = round(s, 4)
        groups: Dict[int, List[int]] = defaultdict(list)
        for i in range(len(mentions)):
            groups[uf.find(i)].append(i)
        entity_of, canonical, members = {}, {}, {}
        for root, ids in groups.items():
            texts = sorted(mentions[i].text for i in ids)
            # canonical = mention seen in most artifacts, ties -> shortest, then alphabetical
            best = min(ids, key=lambda i: (-len(mentions[i].artifacts), len(mentions[i].text), mentions[i].text))
            eid = "ent:" + normalise(mentions[best].text.replace("_", " ")).replace(" ", "_")
            while eid in members:
                eid += "'"
            canonical[eid], members[eid] = mentions[best].text, texts
            for t in texts:
                entity_of[t] = eid
        return EntityResolution(entity_of, canonical, members, accepted, bs, candidates)


def resolve_facts(facts: Sequence[Fact], resolver: Optional[EntityResolver] = None) -> EntityResolution:
    return (resolver or EntityResolver()).resolve(mentions_from_facts(facts))


def resolved_fact_pairs(facts: Sequence[Fact], res: EntityResolution, *, max_group: int = 400) -> Set[Tuple[str, str]]:
    """Extra conflict-blocking pairs: typed facts with the same RESOLVED subject and attribute but different raw
    subjects (exact-key blocking already covers identical subjects). Pass to ConflictDetector.detect as
    context_pairs, so the subject check is relaxed and the score discounted."""
    groups: Dict[Tuple[str, str, str], List[Fact]] = defaultdict(list)
    for f in facts:
        if f.value_type == "TEXT":
            continue
        groups[(res.resolve(f.subject), f.attribute, f.value_type)].append(f)
    out: Set[Tuple[str, str]] = set()
    for grp in groups.values():
        if len(grp) < 2 or len(grp) > max_group:
            continue
        for a, b in combinations(sorted(grp, key=lambda f: f.fact_id), 2):
            if a.subject != b.subject and a.artifact_id != b.artifact_id:
                out.add((a.fact_id, b.fact_id))
    return out


def build_same_entity_edges(g, res: EntityResolution, *, facts: Optional[Sequence[Fact]] = None,
                            max_group: int = 50, at: Optional[datetime] = None) -> int:
    """SAME_ENTITY chunk<->chunk edges for chunks in different documents whose facts share a resolved entity and
    attribute under different surface subjects. Groups above max_group are skipped (generic entities)."""
    facts = list(facts if facts is not None else g.all_facts())
    pairs = resolved_fact_pairs(facts, res, max_group=max_group)
    fmap = {f.fact_id: f for f in facts}

    def doc(c):
        for e in g.neighbors(c, edge_types=["PARENT_OF"], direction="in"):
            return e.src
        return c.split("#c")[0]
    added, seen = 0, set()
    for x, y in sorted(pairs):
        a, b = sorted((fmap[x].artifact_id, fmap[y].artifact_id))
        if (a, b) in seen or not (g.has_node(a) and g.has_node(b)) or doc(a) == doc(b):
            continue
        seen.add((a, b))
        eid = f"ent:{a}<->{b}"
        try:
            g.get_edge(eid)
        except KeyError:
            g.add_edge(Edge(eid, a, b, "SAME_ENTITY", 1.0, t_created=at))
            added += 1
    return added


def pairwise_prf(predicted: EntityResolution, gold: Mapping[str, str]) -> Dict[str, float]:
    """Pairwise precision / recall / F1 over mentions present in gold (mention -> gold cluster)."""
    ms = sorted(m for m in gold if m in predicted.entity_of)
    tp = fp = fn = 0
    for a, b in combinations(ms, 2):
        p = predicted.entity_of[a] == predicted.entity_of[b]
        t = gold[a] == gold[b]
        tp += p and t
        fp += p and not t
        fn += t and not p
    prec = tp / (tp + fp) if tp + fp else 1.0
    rec = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn,
            "mentions": len(ms)}
