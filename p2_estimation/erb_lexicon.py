"""
p2_estimation/erb_lexicon.py — extraction resources for EnterpriseRAG-Bench (arXiv:2605.05253).

Owner: P2.

The corpus simulates "Redwood Inference", an AI-inference provider. The facts it
restates across sources are operational numbers: latency percentiles, SLOs,
rate limits, per-token prices, GPU quotas, RTO/RPO, retention, go-live dates.

Subjects. The corpus has no entity metadata, so a subject is chosen as:
  1. a codename in the sentence (`backticked`, **bold**, or a lowercase hyphenated
     identifier such as perf-canary), minus a stoplist of ordinary compounds;
  2. otherwise the document's NORMALISED TITLE (version markers, dates, 'draft',
     'updated' stripped), so near-duplicates of the same page share a subject.
This is a precision/recall trade-off, not a solved problem: report blocking recall
and conflict precision on a hand-labelled sample (handoff §7 L3). spaCy NER
(handoff spec) can replace step 1 via FactExtractor(subject_resolver=...).
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import yaml

from p2_estimation.fact_extractor import DomainLexicon, FactExtractor

ERB_LEXICON = DomainLexicon(
    attributes={
        "latency": ("latency", "response time", "ttft", "time to first token", "round-trip"),
        "timeout": ("timeout", "time out", "times out"),
        "uptime_sla": ("uptime", "availability", "sla of", "slo of", "availability target"),
        "error_rate": ("error rate", "error budget", "5xx rate"),
        "rate_limit": ("rate limit", "rate-limit", "throttle", "requests per second", "requests per minute", "rps", "rpm", "tpm"),
        "throughput": ("throughput", "tokens per second", "tokens/s"),
        "price": ("per million tokens", "per 1m tokens", "per 1k tokens", "price", "pricing", "list price", "costs"),
        "discount": ("discount",),
        "contract_value": ("arr", "acv", "contract value", "annual contract"),
        "gpu_quota": ("gpu quota", "gpu allocation", "reserved capacity", "gpus", "h100", "a100"),
        "replicas": ("replicas", "replica count", "min replicas", "max replicas"),
        "rto": ("rto", "recovery time objective"),
        "rpo": ("rpo", "recovery point objective"),
        "retention": ("retention", "retained for", "retain", "kept for"),
        "response_sla": ("first response", "response sla", "respond within", "acknowledge within"),
        "go_live_date": ("go-live", "go live", "cutover date", "launch date", "ga date", "general availability"),
        "deadline": ("deadline", "due date", "due by", "no later than"),
    },
    subjects={},                     # subjects come from the resolver / title, see module docstring
    qualifiers={
        "latency": r"\b(p50|p90|p95|p99|p999)\b|\b(?:p)?(50|90|95|99)(?:th)?[- ]?(?:pct|percentile)\b",
        "uptime_sla": r"\b(monthly|quarterly|annual)\b",
        "rate_limit": r"\b(free|starter|pro|enterprise|dedicated)\b",
        "price": r"\b(input|output|batch|cached)\b",
    },
)

CODENAME_STOP = {
    "go-live", "on-call", "cross-account", "zero-trust", "follow-up", "end-to-end", "e2e", "real-time",
    "self-serve", "multi-region", "cross-region", "post-provisioning", "pre-sales", "hand-off", "roll-back",
    "sign-off", "third-party", "day-one", "week-one", "read-only", "long-term", "short-term", "high-level",
    "low-latency", "well-known", "opt-in", "opt-out", "built-in", "add-on", "in-house", "on-prem", "co-located",
    "step-by-step", "up-to-date", "per-tenant", "per-region", "non-prod", "pre-prod", "rate-limit", "fail-over",
}
_CODENAME = re.compile(r"`([^`]{2,40})`|\*\*([^*]{2,40})\*\*|\b([a-z][a-z0-9]+(?:-[a-z0-9]+)+)\b")


def codename_resolver(sentence: str) -> Optional[str]:
    for m in _CODENAME.finditer(sentence):
        raw = next(g for g in m.groups() if g)
        cand = raw.strip().lower()
        if cand in CODENAME_STOP or len(cand) < 3 or re.fullmatch(r"[\d.\-%$ ]+", cand):
            continue
        if m.group(3) and re.fullmatch(r"p\d+-\w+|\d+-\w+", cand):
            continue
        return re.sub(r"\s+", "_", cand)
    return None



# ─────────────────────────── subject resolution v2 ───────────────────────────
# Increment-2 adjudication: ~75 % of false positives came from generic hyphenated
# modifiers taken as entity names ('per-token', 'customer-facing', 'us-east'). An
# entity now needs corpus evidence: it is MARKED somewhere (**bold** / `code`), or it
# recurs across >= min_docs documents, and in both cases it must not look generic.
CONVERSATIONAL_SOURCES = frozenset({"slack", "gmail", "fireflies"})   # titles are channels/threads, not entities

_GENERIC_PREFIX = re.compile(
    r"^(per|pre|post|non|re|co|multi|cross|self|sub|auto|semi|anti|over|under|in|on|off|out|up|down|one|two|"
    r"single|high|low|full|half|end|long|short|first|last|tail|client|server|user|customer|control|data|token|"
    r"error|hit|cold|warm|steady|dry|deep|follow|feature|internal|external|real|near|mid|day|week|month|year|"
    r"time|rate|cost|fast|slow|hard|soft|best|worst|opt|built|add|x|n|k|best|zero|third|top|bottom|back|front|"
    r"read|write|sign|hand|roll|fail|go|call|check|set|run|well|all|any|non|ad|e2e|to)-", re.I)
_GENERIC_SUFFIX = re.compile(
    r"-(side|facing|level|state|time|rate|plane|run|dive|up|ups|out|off|based|driven|aware|only|flagged|managed|"
    r"visible|lived|serving|limit|limits|cost|latency|term|demand|check|checks|pct|percentile|token|tokens|"
    r"request|requests|route|routes|tenant|tenants|region|zone|pool|pools|cache|window|budget|mode|path|call|"
    r"wide|free|safe|ready|friendly|native|related|specific|in|on|by|over|through|start|pager|point|case|tier|"
    r"like|depth|trip|batch|gen|generation|assist|quarter|timeout|size|count|window|delay|id)$", re.I)
_REGION = re.compile(r"^(us|eu|ap|sa|ca|me|af|asia|europe|apac|emea|na)-(east|west|north|south|central|"
                     r"northeast|southeast|northwest|southwest)(-?\d+)?$", re.I)
_TOKEN = re.compile(r"(?<![/\w.])([a-z][a-z0-9]*(?:[-_][a-z0-9]+)+)(?![\w/])")
_MARKED = re.compile(r"`([^`\n]{2,40})`|\*\*([^*\n]{2,40})\*\*")
_CODENAME_SHAPE = re.compile(r"^[a-z][a-z0-9]*(?:[-_][a-z0-9]+)+$|^[a-z]+[0-9]+[a-z0-9]*$")
EXTRA_STOP = CODENAME_STOP | {"redwood-inference", "security-and-compliance", "rate-limits", "follow-ups", "to-end"}


def is_generic(term: str) -> bool:
    t = term.lower()
    if "_" in t:
        return True        # unmarked snake_case is a config key (tenant_id, max_batch_size), not an entity
    parts = re.split(r"[-_]", t)
    return (t in EXTRA_STOP or bool(_GENERIC_PREFIX.match(t)) or bool(_GENERIC_SUFFIX.search(t))
            or bool(_REGION.match(t)) or any(x.isdigit() for x in parts)
            or (len(parts) >= 3 and any(x in {"and", "or", "of", "the", "to", "for"} for x in parts)))


def build_codename_whitelist(texts: Sequence[str], min_docs: int = 3, return_marked: bool = False):
    """Corpus-derived entity lexicon: marked terms + recurring non-generic identifiers.
    return_marked=True -> (whitelist, marked) — marked terms are the strong entity evidence."""
    marked, df = set(), Counter()
    for text in texts:
        for m in _MARKED.finditer(text):
            cand = (m.group(1) or m.group(2)).strip().lower()
            if _CODENAME_SHAPE.match(cand) and not is_generic(cand):
                marked.add(cand)
        df.update({t.lower() for t in _TOKEN.findall(text)})
    frequent = {t for t, n in df.items() if n >= min_docs and not is_generic(t)}
    return (marked | frequent, marked) if return_marked else marked | frequent


class CodenameResolver:
    def __init__(self, whitelist: set):
        self.whitelist = set(whitelist)

    def __call__(self, sentence: str) -> Optional[str]:
        for m in _MARKED.finditer(sentence):
            cand = (m.group(1) or m.group(2)).strip().lower()
            if _CODENAME_SHAPE.match(cand) and not is_generic(cand):
                return cand
        for t in _TOKEN.findall(sentence):
            if t.lower() in self.whitelist:
                return t.lower()
        return None


def erb_policy():
    from p2_estimation.fact_extractor import ExtractionPolicy
    time_units = {"ms", "minutes", "hours"}
    return ExtractionPolicy(
        max_gap_tokens=8,
        allowed_units={
            "latency": {"ms"}, "timeout": {"ms", "minutes"}, "uptime_sla": {"%"}, "error_rate": {"%"},
            "rate_limit": {"requests_per_second", "requests_per_minute", "tokens_per_second", "tokens_per_minute"},
            "throughput": {"tokens_per_second", "requests_per_second", "tokens_per_minute", "requests_per_minute"},
            "price": {"USD", "EUR", "GBP", "INR"}, "discount": {"%"}, "contract_value": {"USD", "EUR", "GBP", "INR"},
            "gpu_quota": {"gpu"}, "replicas": {"replica", "node"}, "rto": time_units, "rpo": time_units,
            "retention": {"days", "months", "business_days"}, "response_sla": time_units | {"business_days", "days"},
        },
        date_attributes={"go_live_date", "deadline"},
        inherently_normative={"price", "discount", "contract_value", "rto", "rpo", "retention", "uptime_sla",
                              "rate_limit", "response_sla", "go_live_date", "deadline"},
    )


_TITLE_NOISE = re.compile(
    r"\b(v\d+(\.\d+)*|draft|updated?|final|copy|revised|new|old|wip|\(.*?\)|\[.*?\]|"
    r"20\d{2}[-/]\d{1,2}([-/]\d{1,2})?|q[1-4]\s?20\d{2}|q[1-4])\b", re.I)


_TITLE_STOP = frozenset("and or of the a an for to in on with by from at as vs x".split())


def title_tokens(title: str) -> set:
    return {t for t in normalise_title(title).split("_") if t and t not in _TITLE_STOP}


def title_similarity(a: str, b: str) -> float:
    """Token Jaccard of normalised titles. Near-duplicate documents in EnterpriseRAG-Bench
    (draft vs published, Drive vs Confluence copy) score >= 0.5; unrelated pages ~0."""
    ta, tb = title_tokens(a), title_tokens(b)
    return len(ta & tb) / len(ta | tb) if ta and tb else 0.0


def normalise_title(title: str) -> str:
    t = _TITLE_NOISE.sub(" ", title or "")
    t = re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()
    return re.sub(r"\s+", "_", t)[:80] or "_untitled"


class DomainClassifier:
    """Keyword-count domain router. No metadata exists in the corpus, so this is a
    stated heuristic; report its accuracy on 100 hand-labelled documents."""

    def __init__(self, keywords: Dict[str, Sequence[str]], default: str = "general", min_hits: int = 2):
        self.kw = {d: [k.lower() for k in ks] for d, ks in keywords.items()}
        self.default, self.min_hits = default, min_hits

    @classmethod
    def load(cls, path: Path) -> "DomainClassifier":
        return cls(yaml.safe_load(Path(path).read_text()))

    def classify(self, title: str, content: str) -> str:
        text = f"{title} {title} {content[:4000]}".lower()     # title counted twice
        scores = {d: sum(text.count(k) for k in ks) for d, ks in self.kw.items()}
        best = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        return best[0] if best[1] >= self.min_hits else self.default


# Increment-2 lexicon, kept verbatim for the faithful before/after comparison.
ERB_LEXICON_V1 = DomainLexicon(
    attributes={**ERB_LEXICON.attributes, "rollout_percent": ("rollout", "traffic split", "canary at", "ramp to")},
    subjects={}, qualifiers={**ERB_LEXICON.qualifiers, "latency": r"\b(p50|p90|p95|p99|p999)\b"})


def erb_extractor(whitelist: Optional[set] = None, precision_mode: bool = True) -> FactExtractor:
    """precision_mode=True: v2 resolver + ExtractionPolicy (default after the increment-2 adjudication).
    precision_mode=False reproduces the increment-2 behaviour, kept for the before/after comparison."""
    if not precision_mode:
        return FactExtractor(lexicons={"*": ERB_LEXICON_V1}, subject_resolver=codename_resolver)
    lexicon, policy = ERB_LEXICON, erb_policy()
    from p2_estimation.corpus_profiles import active_profile, apply_policy, merge_lexicon
    prof = active_profile()                      # KGEVO_CORPUS; None = EnterpriseRAG-Bench (unchanged)
    if prof is not None and prof.line_facts:
        from p2_estimation.line_facts import LineFactExtractor
        return LineFactExtractor(subject_resolver=CodenameResolver(whitelist or set()))
    if prof is not None:
        if prof.name not in _PROFILE_LEXICONS:   # one object per profile: the phrase cache is keyed by id()
            _PROFILE_LEXICONS[prof.name] = merge_lexicon(ERB_LEXICON, prof)
        lexicon, policy = _PROFILE_LEXICONS[prof.name], apply_policy(policy, prof)
    return FactExtractor(lexicons={"*": lexicon}, subject_resolver=CodenameResolver(whitelist or set()),
                         policy=policy, emit_text=False)


_PROFILE_LEXICONS: Dict[str, DomainLexicon] = {}
