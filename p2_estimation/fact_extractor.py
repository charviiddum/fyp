"""
p2_estimation/fact_extractor.py — typed (subject, attribute, value, unit) extraction.

Owner: P2. Handoff §7 L0–L1. Deterministic by design: no LLM, so extraction is
reproducible and explainable. ContraDoc (Li et al., 2023, arXiv:2311.09182)
reports that LLMs perform poorly at document-level contradiction detection,
which is the main argument for keeping the typed path deterministic and
reserving the NLI model for residual TEXT facts.

Pipeline
  1. Sentence split.
  2. Attribute + subject located by a per-domain lexicon (canonicalisation:
     'limit|cap|maximum|exceeding' -> 'threshold').
  3. Typed value regexes: CURRENCY, PERCENT, DURATION, DATE, COUNT, ENUM.
  4. Unit canonicalisation ($ / USD / dollars -> USD; business days kept distinct
     from calendar days — they are NOT interconvertible without a calendar).
  5. Anything unmatched -> TEXT fact for the NLI path.

spaCy NER/dependency parsing (handoff spec) is an optional hook: pass
`subject_resolver=` to plug it in. It is not required for the typed path and
is not installed in the reference environment.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from contracts.models import Fact

# ─────────────────────────────── lexicons ───────────────────────────────
@dataclass
class DomainLexicon:
    # canonical attribute -> trigger phrases (lower-case, matched as whole words)
    attributes: Dict[str, Sequence[str]] = field(default_factory=dict)
    # canonical subject -> trigger phrases
    subjects: Dict[str, Sequence[str]] = field(default_factory=dict)
    # enum attribute -> allowed canonical values
    enums: Dict[str, Sequence[str]] = field(default_factory=dict)
    # attribute -> regex whose group(1) refines the attribute, e.g. latency + 'p99' -> latency_p99.
    # Keeps p95 and p99 (or prod vs staging) from being compared as the same object.
    qualifiers: Dict[str, str] = field(default_factory=dict)


DEFAULT_LEXICONS: Dict[str, DomainLexicon] = {
    "finance": DomainLexicon(
        attributes={
            "approval_threshold": ("exceeding", "above", "over", "threshold", "limit", "cap", "maximum",
                                   "more than", "greater than"),
            "reimbursement_deadline": ("within", "deadline", "no later than", "submit by"),
            "per_diem": ("per diem", "daily allowance"),
        },
        subjects={
            "expense_line_item": ("line item", "single expense", "expense item"),
            "travel_booking": ("travel booking", "flight", "hotel"),
            "expense_report": ("expense report", "expense claim", "receipts"),
        },
    ),
    "hr_leave": DomainLexicon(
        attributes={
            "annual_allowance": ("annual leave", "pto", "paid time off", "vacation days"),
            "notice_period": ("notice", "in advance"),
            "carryover_cap": ("carry over", "carryover", "roll over"),
        },
        subjects={"employee_leave": ("leave", "pto", "vacation", "time off")},
    ),
    "it_howto": DomainLexicon(
        attributes={
            "password_rotation": ("rotate", "expire", "expires", "change your password"),
            "min_password_length": ("at least", "minimum length", "characters"),
            "vpn_client": ("vpn client", "install"),
        },
        subjects={"password_policy": ("password",), "vpn_access": ("vpn",)},
        enums={"vpn_client": ("globalprotect", "anyconnect", "wireguard", "openvpn")},
    ),
}

# ─────────────────────────────── value patterns ───────────────────────────────
_NUM = r"(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?"
CURRENCY_RE = re.compile(rf"(?:(?P<sym>\$|USD\s?|US\$|€|EUR\s?|£|GBP\s?|₹|INR\s?)\s?{_NUM}(?P<k>\s?[kK]\b)?)"
                         rf"|(?:{_NUM}\s?(?P<word>dollars|usd|euros?|pounds|rupees|inr)\b)", re.I)
PERCENT_RE = re.compile(rf"{_NUM}\s?(?:%|percent\b)", re.I)
DURATION_RE = re.compile(rf"{_NUM}\s?(?P<unit>business days?|working days?|calendar days?|days?|weeks?|months?|hours?)\b", re.I)
LATENCY_RE = re.compile(rf"(?<![A-Za-z\d.]){_NUM}\s?(?P<unit>ms|milliseconds?|msec|seconds?|secs?|s)\b(?!\w)", re.I)
MINUTES_RE = re.compile(rf"(?<![A-Za-z\d.]){_NUM}\s?(?P<unit>minutes?|mins?)\b", re.I)
RATE_RE = re.compile(rf"(?<![A-Za-z\d.]){_NUM}(?P<k>[kKmM])?\s?(?P<unit>rps|qps|rpm|tpm|req/s|requests per second|requests per minute|"
                     rf"requests/sec|tokens per second|tokens/s|tok/s|tokens per minute)\b", re.I)
GPU_RE = re.compile(rf"(?<![A-Za-z\d.]){_NUM}\s?(?P<unit>GPUs?|H100s?|A100s?|H200s?|L40S?s?|nodes?|replicas?)\b", re.I)
COUNT_RE = re.compile(rf"(?:at least|minimum of|up to|maximum of)\s{_NUM}\s?(?P<noun>characters|items|devices|attempts)\b", re.I)
ISO_DATE_RE = re.compile(r"\b(20\d{2})-(\d{2})-(\d{2})\b")
LONG_DATE_RE = re.compile(r"\b(January|February|March|April|May|June|July|August|September|October|November|December)"
                          r"\s+(\d{1,2}),\s*(20\d{2})\b")
EFFECTIVE_RE = re.compile(r"\b(effective|as of|from|starting)\b", re.I)
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9$])")                       # increment-1/2 behaviour
CLAUSE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9$])|\n+|\s+-\s+(?=[A-Za-z(])|;\s+|\s\|\s?")  # with a policy

_CUR = {"$": "USD", "usd": "USD", "us$": "USD", "dollars": "USD", "€": "EUR", "eur": "EUR", "euro": "EUR",
        "euros": "EUR", "£": "GBP", "gbp": "GBP", "pounds": "GBP", "₹": "INR", "inr": "INR", "rupees": "INR"}
_MONTHS = {m: i for i, m in enumerate(["January", "February", "March", "April", "May", "June", "July",
                                       "August", "September", "October", "November", "December"], 1)}


def _to_float(intpart: str, frac: Optional[str]) -> float:
    return float(intpart.replace(",", "") + (f".{frac}" if frac else ""))


def _canon_duration(unit: str) -> Tuple[str, float]:
    u = unit.lower().rstrip("s")
    if u in ("business day", "working day"):
        return "business_days", 1.0
    if u in ("day", "calendar day"):
        return "days", 1.0
    if u == "week":
        return "days", 7.0
    if u == "month":
        return "months", 1.0          # not converted to days: months vary in length
    if u == "hour":
        return "hours", 1.0
    return u, 1.0


@dataclass(frozen=True)
class TypedValue:
    value_type: str
    value: str
    numeric: Optional[float]
    unit: Optional[str]
    span: Tuple[int, int]


def _valid_date(iso: str) -> bool:
    try:
        datetime.fromisoformat(iso)
        return True
    except ValueError:
        return False


def extract_values(sentence: str) -> List[TypedValue]:
    out: List[TypedValue] = []
    taken: List[Tuple[int, int]] = []

    def free(s: int, e: int) -> bool:
        return all(e <= a or s >= b for a, b in taken)

    for m in CURRENCY_RE.finditer(sentence):
        g = m.groupdict()
        if m.group(2) is not None:            # symbol form: groups 2,3
            num = _to_float(m.group(2), m.group(3))
            unit = _CUR.get((g["sym"] or "").strip().lower(), "USD")
            if g.get("k"):
                num *= 1000
        else:                                 # word form: groups 5,6
            num = _to_float(m.group(5), m.group(6))
            unit = _CUR.get((g["word"] or "").lower(), "USD")
        out.append(TypedValue("NUMERIC", f"{num:g} {unit}", num, unit, m.span()))
        taken.append(m.span())
    for m in PERCENT_RE.finditer(sentence):
        if free(*m.span()):
            num = _to_float(m.group(1), m.group(2))
            out.append(TypedValue("NUMERIC", f"{num:g} %", num, "%", m.span()))
            taken.append(m.span())
    for m in DURATION_RE.finditer(sentence):
        if free(*m.span()):
            unit, mult = _canon_duration(m.group("unit"))
            num = _to_float(m.group(1), m.group(2)) * mult
            out.append(TypedValue("NUMERIC", f"{num:g} {unit}", num, unit, m.span()))
            taken.append(m.span())
    for m in GPU_RE.finditer(sentence):
        if free(*m.span()):
            num = _to_float(m.group(1), m.group(2))
            unit = m.group("unit").lower().rstrip("s") or "gpu"
            unit = "gpu" if unit in ("gpu", "h100", "a100", "h200", "l40") else unit
            out.append(TypedValue("NUMERIC", f"{num:g} {unit}", num, unit, m.span()))
            taken.append(m.span())
    for m in RATE_RE.finditer(sentence):
        if free(*m.span()):
            num = _to_float(m.group(1), m.group(2))
            num *= {"k": 1e3, "m": 1e6}.get((m.group("k") or "").lower(), 1.0)
            u = m.group("unit").lower()
            unit = "per_second" if ("second" in u or "/s" in u or u in ("rps", "qps", "tok/s")) else "per_minute"
            unit = ("tokens_" if "tok" in u or u == "tpm" else "requests_") + unit
            out.append(TypedValue("NUMERIC", f"{num:g} {unit}", num, unit, m.span()))
            taken.append(m.span())
    for m in LATENCY_RE.finditer(sentence):
        if free(*m.span()):
            num = _to_float(m.group(1), m.group(2))
            u = m.group("unit").lower()
            if u.startswith("m"):             # ms / milliseconds / msec
                unit = "ms"
            else:                             # seconds -> ms, one canonical latency unit
                num, unit = num * 1000.0, "ms"
            out.append(TypedValue("NUMERIC", f"{num:g} {unit}", num, unit, m.span()))
            taken.append(m.span())
    for m in MINUTES_RE.finditer(sentence):
        if free(*m.span()):
            num = _to_float(m.group(1), m.group(2))
            out.append(TypedValue("NUMERIC", f"{num:g} minutes", num, "minutes", m.span()))
            taken.append(m.span())
    for m in COUNT_RE.finditer(sentence):
        if free(*m.span()):
            num = _to_float(m.group(1), m.group(2))
            unit = m.group("noun").lower()
            out.append(TypedValue("NUMERIC", f"{num:g} {unit}", num, unit, m.span()))
            taken.append(m.span())
    for m in ISO_DATE_RE.finditer(sentence):
        if _valid_date(m.group(0)):                       # '2025-02-30' in real text is a typo, not a date
            out.append(TypedValue("DATE", m.group(0), None, None, m.span()))
    for m in LONG_DATE_RE.finditer(sentence):
        iso = f"{int(m.group(3)):04d}-{_MONTHS[m.group(1)]:02d}-{int(m.group(2)):02d}"
        if _valid_date(iso):
            out.append(TypedValue("DATE", iso, None, None, m.span()))
    return sorted(out, key=lambda v: v.span)


_PHRASE_CACHE: Dict[int, List[Tuple["re.Pattern", str, int]]] = {}


def _compiled(table: Dict[str, Sequence[str]]) -> List[Tuple["re.Pattern", str, int]]:
    key = id(table)
    if key not in _PHRASE_CACHE:
        _PHRASE_CACHE[key] = [(re.compile(rf"\b{re.escape(p)}(?:s|es)?\b"), canon, len(p))   # tolerate plurals
                              for canon, phrases in table.items() for p in phrases]
    return _PHRASE_CACHE[key]


def _find_phrase(text_l: str, table: Dict[str, Sequence[str]]) -> Optional[Tuple[str, int]]:
    """Earliest-matching canonical key; ties broken by longest phrase (more specific)."""
    best: Optional[Tuple[int, int, str]] = None
    for pat, canon, plen in _compiled(table):
        m = pat.search(text_l)
        if m:
            cand = (m.start(), -plen, canon)
            if best is None or cand < best:
                best = cand
    return (best[2], best[0]) if best else None


def _effective_date(sentence: str, values: List[TypedValue]) -> Optional[datetime]:
    """A DATE preceded by 'effective/as of/from' sets world-time t_valid."""
    for v in values:
        if v.value_type == "DATE":
            prefix = sentence[max(0, v.span[0] - 20):v.span[0]]
            if EFFECTIVE_RE.search(prefix):
                return datetime.fromisoformat(v.value)
    return None



@dataclass
class InTextUpdate:
    """'450ms (was 500ms)', 'from 60s -> 300s', 'previously $500': the text itself says a
    value changed. On an undated corpus this is the only direct supersession evidence."""
    artifact_id: str
    subject: Optional[str]
    attribute: str
    old_value: str
    new_value: Optional[str]
    sentence: str


@dataclass
class ExtractionPolicy:
    """Precision controls for typed extraction (off unless passed to FactExtractor).

    Built from the failure analysis of the first real-data adjudication
    (tests/fixtures/erb_adjudication_v1.csv, 98/100 false positives)."""
    max_gap_tokens: int = 8
    allowed_units: Dict[str, Set[str]] = field(default_factory=dict)   # attribute base -> units
    date_attributes: Set[str] = field(default_factory=set)
    inherently_normative: Set[str] = field(default_factory=set)       # no cue word needed
    normative_cues: "re.Pattern" = re.compile(
        r"\b(target|slo|sla|limit|limits|cap|capped|max|maximum|min|minimum|at most|at least|must|should|shall|"
        r"default|defaults|policy|guarantee[ds]?|commit(?:ted|ment)?|budget|threshold|set to|configured|"
        r"required|requirement|objective|no more than|not exceed|up to|priced at|list price)\b"
        r"|<=|>=|≤|≥|(?<![-=])>|<(?![-=])", re.I)          # '>' inside '->' / '=>' is an arrow, not a comparator
    observational_cues: "re.Pattern" = re.compile(
        r"\b(observed|observing|seeing|saw|seen|measured|spiked?|spikes|dropped|drop|trending|reported|"
        r"reports|impact|currently at|went|rose|fell|degraded|degradation|regressed|shows?|showed|experienc\w+|"
        r"symptoms?|jump\w*|drift\w*|climb\w*|surg\w*|metrics:)\b", re.I)
    conditional_cues: "re.Pattern" = re.compile(
        r"\b(if|when|whenever|unless|for example|such as|examples?|abort|trigger(?:s|ed)?|alert if|"
        r"page|escalate|scenario|simulate[ds]?|load[- ]test\w*|benchmark\w*|synthetic|steps to reproduce|repro|"
        r"scale\s+(?:a|the|up|out|to))\b|\be\.g\.|\bi\.e\.", re.I)
    change_verbs: "re.Pattern" = re.compile(
        r"\b(updated|changed|raised|lowered|reduced?|increased?|decreased?|moved|bumped|shortened|extended|"
        r"lengthened|tightened|relaxed|revised|adjusted|now)\b|\(\s*was\b|\bpreviously\b|\bformerly\b", re.I)
    ladder: "re.Pattern" = re.compile(r"(->|→|=>).*?(->|→|=>)")
    relative_cues: "re.Pattern" = re.compile(
        r"\b(by|reduc\w*|increas\w*|improv\w*|drop\w*|delta|regress\w*|uplift|degrad\w*|lower|higher|faster|"
        r"slower|saving\w*|save|cut|relative|change|vs\.?|versus|of production|within|±|overhead|bump|"
        r"additional|extra|added)\b|[+±]\s?$", re.I)
    masks: Sequence["re.Pattern"] = (
        re.compile(r"\b[1-5]\d{2}s\b|\b[1-5]xx\b|\(\s*[1-5]\d{2}\s*\)|\b(?:HTTP|status)\s*[1-5]\d{2}\b", re.I),
        re.compile(r"\b\d+0s of\b", re.I),                      # '10s of GPUs' = tens of
        re.compile(r"\bv?\d+\.\d+\.\d+\b"),                     # semantic versions
    )
    transition_old: "re.Pattern" = re.compile(r"(\(\s*was|\bwas|\bpreviously|\bformerly|\bdown from|\bup from|"
                                              r"\bfrom)\s*[~≈]?\s*$", re.I)
    transition_next: "re.Pattern" = re.compile(r"^\s*(\)|)?\s*(->|→|=>|to)\s*[~≈$]?\d", re.I)
    stats: Counter = field(default_factory=Counter)
    updates: List[InTextUpdate] = field(default_factory=list)

    def unit_ok(self, attr_base: str, v: "TypedValue") -> bool:
        if v.value_type == "DATE":
            return attr_base in self.date_attributes
        if attr_base in self.date_attributes:
            return False
        allowed = self.allowed_units.get(attr_base)
        return allowed is None or v.unit in allowed


_RANGE_BEFORE = re.compile(r"\d\s?(?:–|—|-|to)\s?[$~]?$")
_RANGE_AFTER = re.compile(r"^\s?(?:–|—|-)\s?\d")


class FactExtractor:
    def __init__(self, lexicons: Optional[Dict[str, DomainLexicon]] = None,
                 subject_resolver: Optional[Callable[[str], Optional[str]]] = None,
                 policy: Optional[ExtractionPolicy] = None, emit_text: bool = True):
        self.lexicons = lexicons or DEFAULT_LEXICONS
        self.subject_resolver = subject_resolver
        self.policy = policy
        self.emit_text = emit_text      # False: skip TEXT facts (unused until a real NLI model exists)

    def extract(self, text: str, *, artifact_id: str, source_id: str, domain: str,
                t_created: Optional[datetime] = None, t_valid: Optional[datetime] = None,
                subject_hint: Optional[str] = None) -> List[Fact]:
        lex = self.lexicons.get(domain) or self.lexicons.get("*") or DomainLexicon()
        facts: List[Fact] = []
        offset = 0
        splitter = CLAUSE_SPLIT if self.policy else SENT_SPLIT
        for i, sent in enumerate(s for s in splitter.split(text) if s.strip()):
            start = text.find(sent, offset)
            offset = start + len(sent)
            sl = sent.lower()
            values = extract_values(self._masked(sent) if self.policy else sent)
            eff = _effective_date(sent, values) or t_valid
            typed = [v for v in values if v.value_type == "NUMERIC"] or \
                    [v for v in values if v.value_type == "DATE" and not (eff and v.value == eff.date().isoformat())]
            attr_hit = _find_phrase(sl, lex.attributes)
            subj = (self.subject_resolver(sent) if self.subject_resolver else None)
            subj = subj or ((_find_phrase(sl, lex.subjects) or (None,))[0]) or subject_hint
            # enums
            for attr, allowed in lex.enums.items():
                for val in allowed:
                    if re.search(rf"\b{re.escape(val)}(?:s)?\b", sl) and subj:
                        facts.append(self._mk(artifact_id, i, subj, attr, val, "ENUM", None, None,
                                              source_id, domain, eff, t_created, (start, start + len(sent))))
            typed_fact = None
            if typed and attr_hit and subj:
                typed_fact = (self._bind_with_policy(sent, sl, typed, attr_hit, lex, subj, artifact_id, i, source_id,
                                                     domain, eff, t_created, start)
                              if self.policy else
                              self._bind_default(sl, typed, attr_hit, lex, subj, artifact_id, i, source_id, domain,
                                                 eff, t_created, start))
            elif self.policy is not None and typed and attr_hit:
                self.policy.stats["no_subject"] += 1
            if typed_fact is not None:
                facts.append(typed_fact)
            elif self.emit_text and not any(f.span[0] >= start and f.span[1] <= start + len(sent) for f in facts):
                facts.append(self._mk(artifact_id, i, subj or subject_hint or "_unknown", "_text",
                                      sent.strip(), "TEXT", None, None, source_id, domain, eff,
                                      t_created, (start, start + len(sent))))
        return facts

    def _masked(self, sent: str) -> str:
        out = sent
        for m in self.policy.masks:
            out = m.sub(lambda mm: " " * len(mm.group(0)), out)
        return out

    @staticmethod
    def _qualify(attr: str, sl: str, lex: DomainLexicon) -> str:
        q = lex.qualifiers.get(attr)
        if q:
            qm = re.search(q, sl)
            if qm:
                g = next((x for x in qm.groups() if x), None)
                if g:
                    g = g.lower()
                    return f"{attr}_{'p' + g if g.isdigit() else g}"     # '99th-pct' -> latency_p99
        return attr

    def _bind_default(self, sl, typed, attr_hit, lex, subj, artifact_id, i, source_id, domain, eff, t_created, start):
        v = min(typed, key=lambda tv: abs(tv.span[0] - attr_hit[1]))
        return self._mk(artifact_id, i, subj, self._qualify(attr_hit[0], sl, lex), v.value, v.value_type, v.numeric,
                        v.unit, source_id, domain, eff, t_created, (start + v.span[0], start + v.span[1]))

    def _bind_with_policy(self, sent, sl, typed, attr_hit, lex, subj, artifact_id, i, source_id, domain, eff,
                          t_created, start):
        P = self.policy
        base, trig = attr_hit[0], attr_hit[1]
        attr = self._qualify(base, sl, lex)
        if P.ladder.search(sl):
            P.stats["ladder"] += 1                   # '5% -> 25% -> 100%': a schedule, not a fact
            return None
        if P.conditional_cues.search(sl):
            P.stats["conditional_clause"] += 1
            return None
        normative = bool(P.normative_cues.search(sl))
        if base not in P.inherently_normative and (not normative or P.observational_cues.search(sl)):
            P.stats["not_normative"] += 1
            return None
        kept, olds = [], []
        for v in typed:
            before, after = sent[max(0, v.span[0] - 40):v.span[0]], sent[v.span[1]:v.span[1] + 25]
            if P.transition_old.search(before) or P.transition_next.search(after):
                olds.append(v)                      # 'was X', 'from X', 'X -> Y'  => X is an old value
                continue
            if _RANGE_BEFORE.search(before) or _RANGE_AFTER.search(after):
                P.stats["range"] += 1
                continue
            if P.relative_cues.search(before[-30:]) or re.match(r"\s*(reduction|increase|improvement|lower|higher|"
                                                                 r"faster|slower|regression|uplift|drop|savings?)",
                                                                 after, re.I):
                P.stats["relative"] += 1
                continue
            if not P.unit_ok(base, v):
                P.stats["unit_not_allowed"] += 1
                continue
            kept.append(v)
        if not kept:
            return None
        v = min(kept, key=lambda tv: abs(tv.span[0] - trig))
        gap = len(re.findall(r"\S+", sent[min(trig, v.span[0]):max(trig, v.span[0])]))
        if gap > P.max_gap_tokens:
            P.stats["too_far"] += 1
            return None
        is_change = bool(P.change_verbs.search(sl)) and not P.observational_cues.search(sl)
        for o in olds:
            if not P.unit_ok(base, o):
                continue
            if is_change:
                P.updates.append(InTextUpdate(artifact_id, subj, attr, o.value, v.value, sent.strip()))
            else:
                P.stats["transition_not_a_change"] += 1   # '120ms -> 152ms (+32ms)': a measurement delta
        P.stats["accepted"] += 1
        return self._mk(artifact_id, i, subj, attr, v.value, v.value_type, v.numeric, v.unit, source_id, domain,
                        eff, t_created, (start + v.span[0], start + v.span[1]))

    @staticmethod
    def _mk(artifact_id, idx, subj, attr, value, vtype, num, unit, source_id, domain, t_valid,
            t_created, span) -> Fact:
        return Fact(fact_id=f"{artifact_id}#f{idx}:{attr}", subject=subj, attribute=attr, value=value,
                    value_type=vtype, numeric_value=num, unit=unit, source_id=source_id,
                    artifact_id=artifact_id, domain=domain, t_valid=t_valid, t_created=t_created,
                    span=span)


def typed_coverage(facts: Iterable[Fact]) -> float:
    """Share of facts on the typed path; handoff target: typed path catches >=70% of conflicts."""
    fs = list(facts)
    return 0.0 if not fs else sum(f.value_type != "TEXT" for f in fs) / len(fs)
