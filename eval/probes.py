"""
eval/probes.py — probe questions from mutation cases, and the answer oracle.

A probe asks for exactly the fact the mutation engine changed:
    mutation: latency_p99 of <subject> 500 ms -> 450 ms
    probe   : "What is the p99 latency target for <subject>?"
    gold    : 450 ms        stale: 500 ms
This follows the TemporalWiki idea of probing changed vs unchanged facts (Jang et al., 2022,
arXiv:2204.14211) and the RippleEdits framing of testing an edit through the facts that
depend on it (Cohen et al., 2024, arXiv:2307.12976).

Scoring is exact (numbers + canonical units), so no LLM judge is needed:
    CORRECT  mentions the new value only          CRAG score +1
    STALE    mentions the old value only          CRAG score −1
    MIXED    mentions both                         CRAG score −1   (hedged is not correct)
    WRONG    some other value                      CRAG score −1
    REFUSED  no answer                             CRAG score  0
CRAG convention: a refusal scores better than a confident wrong answer (Yang et al., 2024,
arXiv:2406.04744), which is what makes INVALIDATE measurably useful.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from p2_estimation.fact_extractor import extract_values

PHRASE = {
    "latency": "latency target", "timeout": "timeout", "uptime_sla": "uptime SLA", "error_rate": "error rate target",
    "rate_limit": "rate limit", "throughput": "throughput target", "price": "price", "discount": "discount",
    "contract_value": "contract value", "gpu_quota": "GPU quota", "replicas": "replica count", "rto": "RTO",
    "rpo": "RPO", "retention": "retention period", "response_sla": "response SLA", "go_live_date": "go-live date",
    "deadline": "deadline",
}
LABELS = ("CORRECT", "STALE", "MIXED", "WRONG", "REFUSED")
CRAG = {"CORRECT": 1, "STALE": -1, "MIXED": -1, "WRONG": -1, "REFUSED": 0}


@dataclass(frozen=True)
class Probe:
    case_id: str
    question: str
    attribute: str
    subject: str
    gold: str
    stale: str


def _phrase(attribute: str) -> str:
    if attribute.startswith("ctx_"):             # line facts: the attribute IS the words around the value
        return attribute[4:].replace("_", " ")
    base, _, q = attribute.partition("_p")
    if attribute.startswith("latency_p") and q.isdigit():
        return f"p{q} latency target"
    for k in sorted(PHRASE, key=len, reverse=True):
        if attribute == k or attribute.startswith(k + "_"):
            qual = attribute[len(k) + 1:]
            return f"{qual} {PHRASE[k]}".strip() if qual else PHRASE[k]
    return attribute.replace("_", " ")


def make_probe(case) -> Probe:
    subject = case.key[0].replace("_", " ")
    return Probe(case.case_id, f"What is the {_phrase(case.key[1])} for {subject}?", case.key[1], case.key[0],
                 case.new_value, case.old_value)


_CANON = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s+(\S+)\s*$")
CANONICAL_UNITS = frozenset({"ms", "minutes", "hours", "days", "business_days", "months", "%", "USD", "EUR", "GBP",
                             "INR", "gpu", "replica", "node", "requests_per_second", "requests_per_minute",
                             "tokens_per_second", "tokens_per_minute"})


def parse_values(text: Optional[str]) -> List[Tuple[Optional[float], Optional[str], str]]:
    """(number, unit, raw). Canonical reader output ('450 ms') parsed directly; free text via
    the extractor's value patterns; ISO dates kept as raw strings."""
    if not text:
        return []
    m = _CANON.match(text)
    if m and m.group(2) in CANONICAL_UNITS:          # '0.19 s' is NOT canonical: goes through unit conversion
        return [(float(m.group(1)), m.group(2), text.strip())]
    out = []
    for v in extract_values(text):
        out.append((v.numeric, v.unit, v.value))
    return out


def _same(a: Tuple[Optional[float], Optional[str], str], b: Tuple[Optional[float], Optional[str], str],
          rel_tol: float = 0.01) -> bool:
    if a[0] is None or b[0] is None:
        return a[2].strip().lower() == b[2].strip().lower()
    if a[1] != b[1]:
        return False
    return abs(a[0] - b[0]) <= rel_tol * max(abs(a[0]), abs(b[0]), 1e-9)


def score(probe: Probe, answer: Optional[str]) -> str:
    if answer is None or not str(answer).strip():
        return "REFUSED"
    vals = parse_values(answer)
    gold, stale = parse_values(probe.gold), parse_values(probe.stale)
    if not vals or not gold or not stale:
        return "WRONG" if vals else "REFUSED"
    hit_gold = any(_same(v, gold[0]) for v in vals)
    hit_stale = any(_same(v, stale[0]) for v in vals)
    if hit_gold and hit_stale:
        return "MIXED"
    if hit_gold:
        return "CORRECT"
    if hit_stale:
        return "STALE"
    return "WRONG"


def context_values(probe: Probe, candidate_values: Sequence[str]) -> Dict[str, object]:
    """Contradiction-in-top-k for typed facts (handoff §7 L8 oracle). `candidate_values` are the values of
    the probed attribute found in the retrieved context. Returns whether the context holds the gold value,
    the stale value, BOTH (the contradiction maintenance should remove), and how many distinct values it
    holds (looser: can include other subjects' values for the same attribute)."""
    parsed = [v for text in candidate_values for v in parse_values(text)]
    gold = parse_values(probe.gold)
    stale = parse_values(probe.stale) if probe.stale else []
    has_gold = any(_same(v, g) for v in parsed for g in gold)
    has_stale = any(_same(v, s) for v in parsed for s in stale)
    distinct = []
    for v in parsed:
        if not any(_same(v, d) for d in distinct):
            distinct.append(v)
    return {"has_gold": has_gold, "has_stale": has_stale, "mixed": has_gold and has_stale,
            "distinct_values": len(distinct)}
