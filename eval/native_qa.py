"""
eval/native_qa.py — score EnterpriseRAG-Bench's own questions (handoff §7 L8 "gold queries + scoring").

Only the EVALUATION half of the question split is used (`setup.eval_question_ids`); the other half
weights exposure, so scoring it here would leak.

Metrics per question (averaged, also per question_type):
  doc_hit@k          any expected document in the top-k
  doc_recall@k       share of expected documents in the top-k
  ctx_fact_recall    share of the benchmark's `answer_facts` covered by the retrieved context
                     (content-token overlap >= FACT_COVERAGE) — needs no LLM
  with a generative reader (`--reader ollama`):
  em, f1             SQuAD-style exact match / token F1 against `gold_answer` (Rajpurkar et al., 2016)
  ans_fact_recall    share of answer_facts covered by the generated answer
  refused            reader said it does not know; for "not found" question types refusing is CORRECT

Collateral-damage experiment (`collateral`): apply a stream of mutation cases CUMULATIVELY — under M0
(changes only) and under M6 (changes + maintenance) — then rescore. Questions whose expected documents
were themselves changed are reported separately ("touched"): their gold answers may now be outdated.
"""
from __future__ import annotations

import re
import string
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Dict, List, Optional, Sequence

FACT_COVERAGE = 0.6
_STOP = set("a an the of to in on for and or is are was were be been with by at as from that this it its "
            "their there what which who whom how when where why does do did has have had can could should "
            "would will not no".split())


def normalize(text: str) -> str:
    """SQuAD answer normalisation: lower-case, strip punctuation, articles and extra whitespace."""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(pred: str, gold: str) -> float:
    return float(normalize(pred) == normalize(gold))


def token_f1(pred: str, gold: str) -> float:
    p, g = normalize(pred).split(), normalize(gold).split()
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


def _content(text: str) -> set:
    return {t for t in normalize(text).split() if t not in _STOP and len(t) > 1}


def fact_covered(fact: str, text: str, threshold: float = FACT_COVERAGE) -> bool:
    need = _content(fact)
    if not need:
        return False
    return len(need & _content(text)) / len(need) >= threshold


def expects_refusal(question_type: str) -> bool:
    """Question types whose correct behaviour is to say the answer is not in the corpus. Matched by meaning,
    not one spelling, so a naming difference in the dataset cannot silently score every refusal as wrong;
    the runner prints the type names it saw."""
    t = question_type.lower().replace("_", " ").replace("-", " ")
    return any(k in t for k in ("not found", "unanswerable", "no answer", "not answerable"))


def _doc(cid: str) -> str:
    return cid.split("#c")[0]


@dataclass
class QARecord:
    question_id: str
    question_type: str
    doc_hit: Optional[float]           # None = not applicable (question has no expected documents)
    doc_recall: Optional[float]
    ctx_fact_recall: Optional[float]   # None = not applicable (question has no answer facts)
    em: Optional[float] = None
    f1: Optional[float] = None
    ans_fact_recall: Optional[float] = None
    refused: Optional[bool] = None
    touched: bool = False


def score_questions(questions, search, *, k: int = 5, reader=None, touched_docs=frozenset()) -> List[QARecord]:
    """search(question, k) -> [(chunk_id, content, source_id)]. reader: OllamaReader or None."""
    from serving.readers import answer_question
    out = []
    for q in questions:
        hits = search(q.question, k)
        docs = {_doc(c) for c, _, _ in hits}
        exp = set(q.expected_doc_ids)
        ctx = " ".join(t for _, t, _ in hits)
        facts = list(q.answer_facts)
        # Questions without expected documents / answer facts (e.g. info_not_found) are NOT APPLICABLE for
        # those metrics. Scoring them 0 and averaging them in deflated 'all' (increment-11 corpus run).
        rec = QARecord(q.question_id, q.question_type,
                       float(bool(exp & docs)) if exp else None,
                       len(exp & docs) / len(exp) if exp else None,
                       sum(fact_covered(f, ctx) for f in facts) / len(facts) if facts else None,
                       touched=bool(exp & set(touched_docs)))
        if reader is not None:
            ans = answer_question(reader, q.question, hits)
            rec.refused = ans is None
            if expects_refusal(q.question_type):              # refusing is the correct behaviour
                rec.em = rec.f1 = float(ans is None)
                rec.ans_fact_recall = None
            else:
                a = ans or ""
                rec.em, rec.f1 = exact_match(a, q.gold_answer), token_f1(a, q.gold_answer)
                rec.ans_fact_recall = sum(fact_covered(f, a) for f in facts) / len(facts) if facts else 0.0
        out.append(rec)
    return out


def summarise_qa(records: Sequence[QARecord]) -> Dict[str, Dict[str, float]]:
    def agg(rs):
        out = {"n": len(rs)}
        for key in ("doc_hit", "doc_recall", "ctx_fact_recall", "em", "f1", "ans_fact_recall"):
            vals = [getattr(r, key) for r in rs if getattr(r, key) is not None]
            if vals:
                out[key] = round(sum(vals) / len(vals), 4)
                if len(vals) < len(rs):
                    out[f"{key}_n"] = len(vals)          # averaged over the applicable questions only
        refs = [r.refused for r in rs if r.refused is not None]
        if refs:
            out["refusal_rate"] = round(sum(refs) / len(refs), 4)
        return out
    by = defaultdict(list)
    for r in records:
        by[r.question_type].append(r)
    res = {"all": agg(list(records))}
    res.update({t: agg(rs) for t, rs in sorted(by.items())})
    return res


def collateral(setup, index, *, n_changes: int, mode: str, at: datetime, seed: int = 31, k: int = 5,
               reader=None, max_source_tier: int = 2, exposure_prior: float = 0.1) -> Dict[str, object]:
    """Apply `n_changes` mutation cases cumulatively, under M0 and under M6, then rescore native questions."""
    import random
    from p1_data.memory import EpisodicLog
    from p1_data.mutation_engine import MutationEngine
    from p2_estimation.erb_lexicon import erb_extractor, normalise_title
    from p3_optimization.pipeline import MaintenancePipeline
    from serving.bm25 import BM25Estimator
    from serving.view import EvalView
    from eval.maintenance_eval import apply_plans, authoritative_candidates, make_conflict_filter

    questions = [q for q in setup.questions if q.question_id in setup.eval_question_ids]
    base_text = lambda cid: setup.graph.get_node(cid).content if setup.graph.has_node(cid) else None  # noqa: E731
    before = score_questions(questions, EvalView(setup.graph, index, base_text=base_text).search, k=k, reader=reader)
    pool = authoritative_candidates(setup, MutationEngine(setup.graph, seed=seed), mode, max_source_tier)
    chosen = random.Random(seed).sample(pool, min(n_changes, len(pool)))
    results = {"before": summarise_qa(before)}
    totals = {}
    for strategy in ("M0", "M6"):
        g = setup.graph.fork()
        view = EvalView(g, index, base_text=base_text)
        view.checkpoint()
        pipe = MaintenancePipeline(g, setup.registry, extractor=erb_extractor(setup.whitelist), log=EpisodicLog())
        cf = make_conflict_filter(setup)
        touched, actions = set(), Counter()
        for i, f0 in enumerate(chosen):
            if not g.has_fact(f0.fact_id) or g.get_fact(f0.fact_id).t_invalid is not None:
                continue                                   # an earlier change already superseded this fact
            eng = MutationEngine(g, seed=seed * 1000 + i, extractor=erb_extractor(setup.whitelist))
            case = eng.make_case(g.get_fact(f0.fact_id), mode=mode, at=at, effective=at)
            for inj in case.injected:
                view.reindex(inj, g.get_node(inj).content)
            hint = normalise_title(setup.titles.get(_doc(case.artifact_id), ""))
            pipe.apply_change(case.event, case.new_content, case.effective, at, subject_hint=hint)
            view.reindex(case.artifact_id, case.new_content)
            touched.add(_doc(case.artifact_id))
            if strategy == "M6":
                out = pipe.plan_change(case.event, at, setup.exposure_log, typed_only=True, conflict_filter=cf,
                                       extra_estimators=[BM25Estimator(index, g)], invalidate_superseded=False,
                                       conflict_scope="change", fold_quality=True, exposure_prior=exposure_prior,
                                       quality_scope="conflicts")
                apply_plans(view, g, out.plans, out.new_values)
                for p in out.plans:
                    if p.action != "RETAIN":
                        actions[p.action] += 1
                        if g.has_node(p.artifact_id) and g.get_node(p.artifact_id).artifact_type == "CHUNK":
                            touched.add(_doc(p.artifact_id))
        recs = score_questions(questions, view.search, k=k, reader=reader, touched_docs=touched)
        untouched_ids = {r.question_id for r in recs if not r.touched}
        results[strategy] = {
            "untouched_after": summarise_qa([r for r in recs if not r.touched]),
            "untouched_before": summarise_qa([r for r in before if r.question_id in untouched_ids]),
            "touched_after": summarise_qa([r for r in recs if r.touched]),
            "touched_before": summarise_qa([r for r in before if r.question_id not in untouched_ids])}
        totals[strategy] = {"changes": len(chosen), "touched_docs": len(touched), "actions": dict(actions),
                            "questions_touched": len(recs) - len(untouched_ids)}
        view.revert()
    results["totals"] = totals
    return results


def access_eval(setup, policy, roles, *, k: int = 5) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Access control, PRE- vs POST-filter vs NONE, per role, on evaluation-split questions.
    returned   mean hits returned (post-filtering loses hits whenever forbidden documents rank high)
    leak_rate  share of returned hits the role may not see (must be 0 with access control)
    doc_hit / ctx_fact_recall  over questions whose expected documents include >= 1 the role MAY see
               (questions answerable only from forbidden documents are excluded — no correct system can
               answer them for this role)."""
    from serving.router import RoutedRetriever
    qs = [q for q in setup.questions if q.question_id in setup.eval_question_ids]
    rr = RoutedRetriever(setup.bm25, setup.graph, policy=policy)
    node = lambda c: setup.graph.get_node(c) if setup.graph.has_node(c) else None  # noqa: E731
    out = {}
    for role in roles:
        out[role] = {}
        ok_doc = lambda d: setup.graph.has_node(d) and policy.allowed(role, setup.graph.get_node(d))  # noqa: E731
        answerable = [q for q in qs if any(ok_doc(d) for d in q.expected_doc_ids)]
        for access in ("pre", "post", "none"):
            ret, leak, n_hits = [], 0, 0
            for q in qs:
                hits = rr.search(q.question, k, role=role, access=access)
                ret.append(len(hits))
                n_hits += len(hits)
                leak += sum(not policy.allowed(role, node(c)) for c, _, _ in hits)
            recs = score_questions(answerable, lambda qq, kk: rr.search(qq, kk, role=role, access=access), k=k)
            m = summarise_qa(recs)["all"]
            out[role][access] = {"questions": len(qs), "answerable": len(answerable),
                                 "returned": round(sum(ret) / len(ret), 3) if ret else 0.0,
                                 "leak_rate": round(leak / n_hits, 4) if n_hits else 0.0,
                                 "doc_hit": m.get("doc_hit"), "ctx_fact_recall": m.get("ctx_fact_recall")}
    return out


def router_eval(setup, router, *, k: int = 5) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Soft domain routing on vs off (no access control), overall and per question type."""
    from serving.router import RoutedRetriever
    qs = [q for q in setup.questions if q.question_id in setup.eval_question_ids]
    res = {}
    for name, rt in (("off", None), ("on", router)):
        rr = RoutedRetriever(setup.bm25, setup.graph, router=rt)
        res[name] = summarise_qa(score_questions(qs, lambda qq, kk: rr.search(qq, kk), k=k))
    return res
