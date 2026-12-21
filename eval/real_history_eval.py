"""
eval/real_history_eval.py — REAL_HISTORY: maintenance evaluated on real value replacements from git history.

Input: a snapshot graph at T0 (eval.erb_setup.build on the GitLab Handbook pages at T0) and the RealChange
list for (T0, T1] (p1_data/loaders/gitlab_handbook.real_changes).

1. cases_from_changes: each real replacement becomes a MutationCase against the T0 graph. The chunk that
   holds the old line receives the commit's own edit (the smallest differing span, with context), so the
   change event is the author's real edit, not a synthetic multiplier. Gold impacted artifacts are the
   FACT_LEVEL copies (other chunks stating the same subject/attribute/old value at T0), exactly as on
   EnterpriseRAG-Bench, so the strategies and scoring are unchanged (eval.maintenance_eval.run(cases=…)).
2. staleness_labels: what REALLY happened to each gold copy in (change date, T1], from the same history:
     propagated_same_commit  the author updated the copy in the same commit (the copy needed the change)
     fixed_later             a later commit replaced the old value with the new one (lag in days recorded)
     still_old_at_T1         the copy still states the old value at T1 (stale for the whole window, or a
                             false copy: needs manual adjudication; `adjudication rows` export them)
     other                   the copy's page no longer states the old value, but not via the same edit
   The first two are confirmed real staleness; they are the strongest evidence a synthetic corpus cannot give.
"""
from __future__ import annotations

import difflib
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Callable, Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

from contracts.models import ChangeEvent
from p1_data.graph_store import content_hash
from p1_data.loaders.gitlab_handbook import RealChange
from p1_data.mutation_engine import MutationCase, MutationEngine
from p2_estimation.chunker import normalise

MODE = "REAL_HISTORY"


def edit_context(old_line: str, new_line: str, pad: int = 24) -> Tuple[str, str]:
    """The differing span of a line edit with `pad` characters of shared context on each side."""
    sm = difflib.SequenceMatcher(a=old_line, b=new_line, autojunk=False)
    ops = [op for op in sm.get_opcodes() if op[0] != "equal"]
    if not ops:
        return old_line, new_line
    i1, j1 = ops[0][1], ops[0][3]
    i2, j2 = ops[-1][2], ops[-1][4]
    lo, hi_a = max(0, i1 - pad), min(len(old_line), i2 + pad)
    lo_b, hi_b = max(0, j1 - (i1 - lo)), min(len(new_line), j2 + (hi_a - i2))
    return old_line[lo:hi_a], new_line[lo_b:hi_b]


def _chunks_by_doc(g) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = defaultdict(list)
    for n in g.nodes("CHUNK", retrievable_only=True):
        out[n.artifact_id.split("#c")[0]].append(n.artifact_id)
    return out


def _same(a: str, b: str) -> bool:
    return a.strip().lower() == b.strip().lower()


def history_copies(g, by_doc: Dict[str, List[str]], own: RealChange, changes: Sequence[RealChange]) -> FrozenSet[str]:
    """Copies the HISTORY says needed this change: chunks (at T0) of OTHER pages in which the same attribute
    was replaced by the same old -> new values, in the same commit or later. Independent of subject resolution,
    so it also finds copies whose page title (the extractor's subject) differs. Same-page repeats are left to the
    FACT_LEVEL rule: inside one page an equal old -> new pair on another line is often a different fact
    (e.g. transit and parking allowances both raised from $325 to $340)."""
    out = set()
    for c in changes:
        if (c is own or c.doc_id == own.doc_id or c.attribute != own.attribute or c.date < own.date
                or not _same(c.old_value, own.old_value) or not _same(c.new_value, own.new_value)):
            continue
        ctx = normalise(edit_context(c.old_line, c.new_line)[0])
        hit = {cid for cid in by_doc.get(c.doc_id, []) if ctx in g.get_node(cid).content}
        if not hit:      # line reworded since T0: the chunk that states this attribute with the old value
            hit = {cid for cid in by_doc.get(c.doc_id, []) if any(
                f.attribute == c.attribute and _same(f.value, c.old_value) for f in g.facts_for(cid))}
        out.update(hit)
    return frozenset(out)


def cases_from_changes(setup, changes: Sequence[RealChange], *, at: datetime, require_copies: bool = True
                       ) -> Tuple[List[MutationCase], Counter, Dict[str, RealChange]]:
    """Real replacements -> cases. When the edited line is not in the T0 text (reworded earlier in the window)
    but T0 states the same old value as the same fact, the commit's value edit is applied at that fact's span
    (op REAL_EDIT_REBASED). Skips (counted): page not in the snapshot, old fact not extracted at T0, old value
    not at T0 at all, duplicates, or (require_copies) no copy for maintenance to repair."""
    g = setup.graph
    by_doc = _chunks_by_doc(g)
    eng = MutationEngine(g)
    cases, skipped, seen, origin = [], Counter(), set(), {}
    for n, c in enumerate(changes):
        chunks = by_doc.get(c.doc_id)
        if not chunks:
            skipped["page_not_in_snapshot"] += 1
            continue
        ctx_old, ctx_new = (normalise(x) for x in edit_context(c.old_line, c.new_line))
        op, cid, fact, new_content = "REAL_EDIT", None, None, None
        hit = [x for x in chunks if g.get_node(x).content.count(ctx_old) == 1]
        if hit:
            cid = hit[0]
            fact = next((f for f in g.facts_for(cid) if f.subject == c.subject and f.attribute == c.attribute
                         and _same(f.value, c.old_value)), None)
            if fact is None:
                skipped["old_fact_not_extracted_at_t0"] += 1
                continue
            new_content = g.get_node(cid).content.replace(ctx_old, ctx_new, 1)
        else:
            # The line was reworded between T0 and this commit, but T0 may still state the same old value:
            # apply the commit's value edit (its smallest differing span) at that fact's span ("rebased").
            mid_old, mid_new = edit_context(c.old_line, c.new_line, pad=0)
            for x in chunks:
                f = next((f for f in g.facts_for(x) if f.subject == c.subject and f.attribute == c.attribute
                          and _same(f.value, c.old_value)), None)
                if f is None:
                    continue
                text = g.get_node(x).content
                lo, hi = f.span
                if mid_old and mid_old in text[lo:hi]:
                    cid, fact, op = x, f, "REAL_EDIT_REBASED"
                    new_content = text[:lo] + text[lo:hi].replace(mid_old, mid_new, 1) + text[hi:]
                    break
            if cid is None:
                skipped["old_value_not_at_t0"] += 1
                continue
        if (cid, fact.key, c.new_value) in seen:
            skipped["duplicate"] += 1
            continue
        hist = history_copies(g, by_doc, c, changes)
        gold = eng.fact_level_gold(fact) | hist | frozenset(eng._embeddings_of(hist))
        if require_copies and not gold:
            skipped["no_copy"] += 1
            continue
        seen.add((cid, fact.key, c.new_value))
        ev = ChangeEvent(f"real_{c.sha[:8]}_{n:04d}", cid, "UPDATE", content_hash(new_content), at)
        cases.append(MutationCase(ev.event_id, MODE, op, ev, cid, fact.fact_id, fact.key, fact.value,
                                  c.new_value, new_content, datetime.fromisoformat(c.date), gold, ()))
        origin[ev.event_id] = c
    return cases, skipped, origin


@dataclass(frozen=True)
class CopyLabel:
    case_id: str
    copy_chunk: str
    copy_doc: str
    same_document: bool
    label: str
    lag_days: Optional[float]
    by_commit: str


def staleness_labels(setup, cases: Sequence[MutationCase], changes: Sequence[RealChange],
                     origin: Dict[str, RealChange],
                     still_states_old_at_t1: Callable[[str, Tuple[str, str], str], Optional[bool]]
                     ) -> List[CopyLabel]:
    """origin: case_id -> the RealChange it was built from. still_states_old_at_t1(doc_id, key, old_value) ->
    True / False / None (page gone at T1). A fix counts for a copy only if its edited text is in that copy."""
    g = setup.graph
    by_doc: Dict[str, List[RealChange]] = defaultdict(list)
    for c in changes:
        by_doc[c.doc_id].append(c)
    out = []
    for case in cases:
        own = origin[case.case_id]
        for a in sorted(case.gold_impacted):
            if not g.has_node(a) or g.get_node(a).artifact_type != "CHUNK":
                continue
            doc, text = a.split("#c")[0], g.get_node(a).content
            fixes = [c for c in by_doc.get(doc, []) if c is not own and c.attribute == case.key[1]
                     and _same(c.old_value, case.old_value) and _same(c.new_value, case.new_value)
                     and datetime.fromisoformat(c.date) >= case.effective
                     and normalise(edit_context(c.old_line, c.new_line)[0]) in text]
            same_commit = [c for c in fixes if c.sha == own.sha]
            later = sorted((c for c in fixes if c.sha != own.sha), key=lambda c: c.date)
            same_doc = doc == own.doc_id
            if same_commit:
                out.append(CopyLabel(case.case_id, a, doc, same_doc, "propagated_same_commit", 0.0, own.sha[:10]))
            elif later:
                lag = (datetime.fromisoformat(later[0].date) - case.effective).total_seconds() / 86400
                out.append(CopyLabel(case.case_id, a, doc, same_doc, "fixed_later", round(lag, 1), later[0].sha[:10]))
            else:
                st = still_states_old_at_t1(doc, case.key, case.old_value)
                out.append(CopyLabel(case.case_id, a, doc, same_doc, "still_old_at_T1" if st else "other", None, ""))
    return out


def label_summary(labels: Sequence[CopyLabel]) -> Dict[str, object]:
    lags = sorted(l.lag_days for l in labels if l.label == "fixed_later" and l.lag_days is not None)
    return {"copies": len(labels), "by_label": dict(Counter(l.label for l in labels)),
            "cross_document_copies": sum(1 for l in labels if not l.same_document),
            "by_label_cross_document": dict(Counter(l.label for l in labels if not l.same_document)),
            "confirmed_stale": sum(1 for l in labels if l.label in ("propagated_same_commit", "fixed_later")),
            "median_fix_lag_days": lags[len(lags) // 2] if lags else None}


def case_rows(cases: Sequence[MutationCase], origin: Dict[str, RealChange]) -> List[Dict[str, object]]:
    rows = []
    for c in cases:
        rc = origin.get(c.case_id)
        rows.append({"case_id": c.case_id, "chunk": c.artifact_id, "subject": c.key[0], "attribute": c.key[1],
                     "old_value": c.old_value, "new_value": c.new_value, "effective": c.effective.isoformat(),
                     "copies": len([a for a in c.gold_impacted if "#c" in a and not a.startswith("emb:")]),
                     "commit": rc.sha[:10] if rc else "", "commit_subject": rc.commit_subject if rc else "",
                     "old_line": rc.old_line if rc else "", "new_line": rc.new_line if rc else ""})
    return rows


def as_dicts(items: Iterable) -> List[Dict[str, object]]:
    return [asdict(x) for x in items]
