"""
p2_estimation/corpus_profiles.py — per-corpus extraction vocabulary for the second-corpus experiments.

Why: the typed extractor's lexicon (erb_lexicon.ERB_LEXICON) was written for EnterpriseRAG-Bench's
simulated AI-inference provider (latency, rate limits, GPU quotas, RTO/RPO …). On WixQA it accepts only
38 typed facts in 6,216 articles: the help-centre and handbook domains state DIFFERENT kinds of facts
(plan prices, fees, refund windows, PTO, expense limits, ticket SLAs).

A profile ADDS attributes (and the units they may take) to the ERB lexicon and policy; it never removes or
changes an ERB attribute. With no profile active, erb_extractor() is exactly the ERB extractor, so every
EnterpriseRAG-Bench number is unaffected.

Activation: environment variable KGEVO_CORPUS (as KGEVO_BACKEND selects the solver), e.g.
    KGEVO_CORPUS=wixqa python -m scripts.run_maintenance_eval --cache-from data/wixqa …
Unset or "erb" -> no profile.

Methodology rule (state in the report): the profiles were written from domain vocabulary BEFORE any
maintenance or E1 run on the corpus; the only number looked at while writing them is the fact yield
(how many typed facts are accepted), never a downstream result. Do not edit them after seeing results.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Optional, Sequence, Set

ENV = "KGEVO_CORPUS"
_CURRENCY = {"USD", "EUR", "GBP", "INR"}
_SHORT_TIME = {"minutes", "hours"}
_LONG_TIME = {"days", "business_days", "months"}
_COUNTS = {"items", "characters", "devices", "attempts"}


@dataclass(frozen=True)
class CorpusProfile:
    name: str
    attributes: Dict[str, Sequence[str]]                      # new canonical attribute -> trigger phrases
    allowed_units: Dict[str, Set[str]]                        # attribute -> units it may take
    inherently_normative: FrozenSet[str] = frozenset()        # no normative cue word needed
    date_attributes: FrozenSet[str] = frozenset()
    qualifiers: Dict[str, str] = field(default_factory=dict)
    # "within 3 business days" is a deadline in policy text, not a relative change; ERB's policy treats
    # "within" as relative. A profile can drop words from the relative-cue list (only for its own corpus).
    not_relative: FrozenSet[str] = frozenset()
    # True: vocabulary-free line facts (p2_estimation/line_facts.py) INSTEAD of the lexicon extractor.
    line_facts: bool = False


WIXQA = CorpusProfile(
    name="wixqa",
    attributes={
        "plan_price": ("per month", "/month", "a month", "per year", "/year", "a year", "monthly", "yearly",
                       "annually", "plan costs", "plan price", "subscription"),
        "fee": ("fee", "fees", "transaction fee", "processing fee", "commission", "surcharge"),
        "refund_window": ("refund", "refunds", "money-back", "money back", "cancel within", "cancellation"),
        "trial_period": ("free trial", "trial period", "trial"),
        "payout_time": ("payout", "payouts", "paid out", "deposit", "deposited", "transferred to your bank"),
        "processing_time": ("takes up to", "can take up to", "may take up to", "to propagate", "propagation",
                            "to process", "to be processed", "to appear", "to update", "to take effect"),
        "item_limit": ("up to", "maximum of", "at most", "no more than", "limit of", "limited to"),
    },
    allowed_units={
        "plan_price": _CURRENCY, "fee": _CURRENCY | {"%"}, "refund_window": _LONG_TIME,
        "trial_period": _LONG_TIME, "payout_time": _LONG_TIME | _SHORT_TIME,
        "processing_time": _LONG_TIME | _SHORT_TIME, "item_limit": _COUNTS,
    },
    inherently_normative=frozenset({"plan_price", "fee", "refund_window", "trial_period", "payout_time"}),
    qualifiers={"plan_price": r"\b(monthly|yearly|annual|per month|per year)\b"},
    not_relative=frozenset({"within"}),
)

HANDBOOK = CorpusProfile(
    name="handbook",
    attributes={
        "ticket_sla": ("frt", "first response time", "first reply time", "nrt", "next response time",
                       "next reply time", "resolution time", "sla", "slo", "service level"),
        "leave_allowance": ("pto", "paid time off", "vacation", "parental leave", "sick leave", "bereavement",
                            "leave of absence", "time off", "days off", "holidays"),
        "notice_period": ("notice period", "notice", "in advance", "advance notice"),
        "probation_period": ("probation", "probationary period"),
        "expense_limit": ("reimburse", "reimbursed", "reimbursement", "reimbursable", "stipend", "allowance",
                          "per diem", "expense", "expenses", "budget", "spend up to", "up to"),
        "approval_threshold": ("approval", "approve", "approved by", "sign-off", "requires approval"),
        "submission_deadline": ("submit", "submitted", "file within", "no later than", "due within"),
        "compensation_rate": ("bonus", "commission", "referral bonus", "on-target", "ote", "variable"),
        "review_cycle": ("review cycle", "every", "cadence", "reviewed every"),
        "headcount_limit": ("maximum of", "at most", "no more than", "limited to"),
    },
    allowed_units={
        "ticket_sla": _SHORT_TIME | _LONG_TIME, "leave_allowance": _LONG_TIME, "notice_period": _LONG_TIME,
        "probation_period": _LONG_TIME, "expense_limit": _CURRENCY, "approval_threshold": _CURRENCY,
        "submission_deadline": _LONG_TIME, "compensation_rate": _CURRENCY | {"%"},
        "review_cycle": _LONG_TIME, "headcount_limit": _COUNTS,
    },
    inherently_normative=frozenset({"ticket_sla", "leave_allowance", "notice_period", "probation_period",
                                    "expense_limit", "approval_threshold", "submission_deadline",
                                    "compensation_rate"}),
    qualifiers={"ticket_sla": r"\b(urgent|high|normal|low|emergency|severity\s?[1-4]|s[1-4])\b",
                "leave_allowance": r"\b(parental|sick|bereavement|vacation)\b"},
    not_relative=frozenset({"within"}),
)

# Real-history variant: every typed value is a fact keyed by the words around it (no attribute lexicon).
HANDBOOK_LINES = CorpusProfile(name="handbook_lines", attributes={}, allowed_units={}, line_facts=True)

PROFILES: Dict[str, CorpusProfile] = {p.name: p for p in (WIXQA, HANDBOOK, HANDBOOK_LINES)}


def active_profile() -> Optional[CorpusProfile]:
    name = os.environ.get(ENV, "").strip().lower()
    if name in ("", "erb", "enterpriserag", "enterprise_rag_bench"):
        return None
    if name not in PROFILES:
        raise ValueError(f"{ENV}={name!r}: unknown corpus profile; choose from erb, {', '.join(sorted(PROFILES))}")
    return PROFILES[name]


def merge_lexicon(base, profile: CorpusProfile):
    """A new DomainLexicon: the base's attributes and qualifiers plus the profile's (base wins on a clash)."""
    from p2_estimation.fact_extractor import DomainLexicon
    attrs = dict(profile.attributes)
    attrs.update(base.attributes)
    quals = dict(profile.qualifiers)
    quals.update(base.qualifiers)
    return DomainLexicon(attributes=attrs, subjects=dict(base.subjects), enums=dict(base.enums), qualifiers=quals)


def apply_policy(policy, profile: CorpusProfile):
    for attr, units in profile.allowed_units.items():
        policy.allowed_units.setdefault(attr, set(units))
    policy.inherently_normative = set(policy.inherently_normative) | set(profile.inherently_normative)
    policy.date_attributes = set(policy.date_attributes) | set(profile.date_attributes)
    if profile.not_relative:
        pat = policy.relative_cues.pattern
        for w in profile.not_relative:
            pat = pat.replace(f"|{w}|", "|")
        policy.relative_cues = re.compile(pat, re.I)
    return policy
