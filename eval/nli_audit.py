"""
eval/nli_audit.py — free-text conflict audit with an NLI model (roadmap step 7).

The typed audit only sees numbers with units. This path compares SENTENCES:
  1. candidate document pairs = title siblings (title similarity >= `min_title_sim`) — the same-object rule
     under which every true conflict found so far was a near-duplicate document. Built from an inverted index
     on rare title tokens. GOLD-BLIND: the Conflicting Info questions are never used to choose candidates.
  2. within each candidate pair, sentence pairs that share >= `min_shared` content tokens with token
     Jaccard >= `min_jaccard` (same topic) and are not identical
  3. NLI P(contradiction) >= threshold (calibrated on ContraDoc) -> an NLI_CONTRADICTION conflict
Capped at `max_pairs` sentence pairs (most-overlapping first) to bound CPU time.
Scored with the SAME conflict-question recall as the typed audit; an adjudication sheet of the top flagged pairs
is exported for precision labelling.
"""
from __future__ import annotations

import csv
import hashlib
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from contracts.models import Conflict
from p2_estimation.chunker import split_sentences
from p2_estimation.erb_lexicon import title_similarity, title_tokens

_STOP = set("a an the of to in on for and or is are was were be been with by at as from that this it its we our "
            "you your they their there what which who how when where why does do did has have had can could should "
            "would will not no all any each per via into over under than then also more most".split())


def _content(s: str) -> set:
    return {t for t in re.findall(r"[a-z0-9][a-z0-9\-]*", s.lower()) if t not in _STOP and len(t) > 2}


def sibling_doc_pairs(titles: Dict[str, str], min_title_sim: float = 0.5, max_df: int = 50) -> List[Tuple[str, str, float]]:
    inv = defaultdict(set)
    for d, t in titles.items():
        for tok in title_tokens(t):
            inv[tok].add(d)
    cand = set()
    for tok, ds in inv.items():
        if 2 <= len(ds) <= max_df:
            ds = sorted(ds)
            for i, a in enumerate(ds):
                for b in ds[i + 1:]:
                    cand.add((a, b))
    out = []
    for a, b in sorted(cand):
        s = title_similarity(titles[a], titles[b])
        if s >= min_title_sim:
            out.append((a, b, round(s, 3)))
    return out


def candidate_sentence_pairs(setup, doc_pairs, *, min_shared: int = 3, min_jaccard: float = 0.2,
                             min_tokens: int = 5, max_pairs: int = 5000):
    chunks_by_doc = defaultdict(list)
    for n in setup.graph.nodes("CHUNK", retrievable_only=True):
        chunks_by_doc[n.artifact_id.split("#c")[0]].append(n)
    sents = {}
    for d in {x for p in doc_pairs for x in p[:2]}:
        sents[d] = [(n.artifact_id, s, _content(s)) for n in chunks_by_doc.get(d, [])
                    for s in split_sentences(n.content) if len(s.split()) >= min_tokens]
    scored = []
    for a, b, _ in doc_pairs:
        for ca, sa, ta in sents.get(a, []):
            for cb, sb, tb in sents.get(b, []):
                if sa == sb:
                    continue
                shared = len(ta & tb)
                if shared < min_shared:
                    continue
                jac = shared / len(ta | tb)
                if jac >= min_jaccard and jac < 0.95:            # near-identical sentences cannot contradict
                    scored.append((jac, ca, sa, cb, sb))
    scored.sort(key=lambda t: (-t[0], t[1], t[3]))
    return scored[:max_pairs], len(scored)


def run_nli_audit(setup, scorer, *, threshold: float, at: datetime, min_title_sim: float = 0.5,
                  max_pairs: int = 5000, sheet_path: Optional[Path] = None, top_n: int = 50) -> Dict[str, object]:
    from eval.erb_setup import conflict_question_recall
    doc_pairs = sibling_doc_pairs(setup.titles, min_title_sim)
    cands, total = candidate_sentence_pairs(setup, doc_pairs, max_pairs=max_pairs)
    probs = scorer.score_pairs([(sa, sb) for _, _, sa, _, sb in cands]) if cands else []
    conflicts, flagged = [], []
    for (jac, ca, sa, cb, sb), p in zip(cands, probs):
        if p >= threshold:
            h = hashlib.sha1(f"{ca}|{sa}|{cb}|{sb}".encode()).hexdigest()[:12]
            na, nb = setup.graph.get_node(ca), setup.graph.get_node(cb)
            conflicts.append(Conflict(f"nli:{h}", f"sent:{ca}:{h}", f"sent:{cb}:{h}", ca, cb, "NLI_CONTRADICTION",
                                      round(min(1.0, float(p)), 6), at, na.domain, nb.domain))
            flagged.append((float(p), jac, ca, sa, cb, sb))
    rec = conflict_question_recall(conflicts, setup.questions)
    # LIFT (evaluation only — gold never chooses candidates): the Conflicting Info questions were built from
    # near-duplicate documents, the very pairs compared here. If NLI flags most sibling pairs anyway, it "finds"
    # those questions by chance. Compare the flag rate of ALL sibling document pairs with candidates against the
    # flag rate of the conflicting questions' document pairs with candidates.
    dp = lambda a, b: frozenset((a.split("#c")[0], b.split("#c")[0]))  # noqa: E731
    with_cands = {dp(ca, cb) for _, ca, _, cb, _ in cands}
    flagged_pairs = {dp(c.artifact_a, c.artifact_b) for c in conflicts}
    cq_pairs = set()
    for q in setup.questions:
        if q.question_type.lower().startswith("conflict"):
            ex = list(q.expected_doc_ids)
            cq_pairs |= {frozenset((a, b)) for i, a in enumerate(ex) for b in ex[i + 1:] if a != b}
    cq_cand = cq_pairs & with_cands
    rate_all = len(flagged_pairs & with_cands) / len(with_cands) if with_cands else float("nan")
    rate_cq = len(flagged_pairs & cq_cand) / len(cq_cand) if cq_cand else float("nan")
    lift = {"doc_pairs_with_candidates": len(with_cands), "flag_rate_all_doc_pairs": round(rate_all, 4),
            "conflicting_question_doc_pairs_with_candidates": len(cq_cand),
            "flag_rate_conflicting_question_doc_pairs": round(rate_cq, 4),
            "lift": round(rate_cq / rate_all, 3) if rate_all and rate_all == rate_all and rate_cq == rate_cq else None}
    if sheet_path is not None:
        flagged.sort(key=lambda t: -t[0])
        with Path(sheet_path).open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["p_contradiction", "jaccard", "chunk_a", "sentence_a", "chunk_b", "sentence_b",
                        "label (1 = real contradiction, 0 = not)"])
            for p, jac, ca, sa, cb, sb in flagged[:top_n]:
                w.writerow([round(p, 4), round(jac, 3), ca, sa, cb, sb, ""])
    return {"scorer": getattr(scorer, "name", "?"), "threshold": threshold, "sibling_doc_pairs": len(doc_pairs),
            "candidate_sentence_pairs": total, "scored_pairs": len(cands), "flagged": len(conflicts),
            "documents_in_flagged_pairs": len({c.artifact_a.split('#c')[0] for c in conflicts}
                                              | {c.artifact_b.split('#c')[0] for c in conflicts}),
            "conflict_question_recall": {k: v for k, v in rec.items() if k != "hit_ids"},
            "hit_question_ids": rec.get("hit_ids", []), "lift": lift, "conflicts": conflicts}
