"""
p2_estimation/line_facts.py — vocabulary-free "line facts" for real version histories.

Why: on the GitLab Handbook the lexicon-based typed extractor detects about 1 in 10 of the numeric edits in
the history (25 typed replacements vs ~250 lines whose only difference is a number). A line fact needs no
attribute vocabulary: every typed value (currency, %, duration, count, date — the existing value regexes) is a
fact whose attribute is the words around it.

Definition (fixed before any result on this path was seen; do not tune it on results):
  * a "line" is a text line (Markdown -> text keeps one line per source line); values are found with
    fact_extractor.extract_values after the ERB masks (HTTP codes, semantic versions, "10s of");
  * lines with more than MAX_VALUES values are skipped (schedules, tables of many numbers);
  * attribute = "ctx_" + up to LEFT content words immediately left of the value + up to RIGHT content words
    immediately right of it (lower-case alphabetic words of >= 2 letters, STOPWORDS removed, other values
    masked); fewer than MIN_WORDS words -> no fact (a bare number has no identity);
  * several values of one line with the same words around them (a table row) get an ordinal suffix _1, _2 …;
  * subject = the extractor's subject resolution (codename, else the page title hint), as for typed facts.
So "Up to $340/month for transit" -> attribute ctx_up_month_transit, value 340 USD. The same sentence with a new
number keeps its attribute, which is exactly what a real value replacement looks like.
"""
from __future__ import annotations

import re
from typing import Callable, List, Optional

from contracts.models import Fact
from p2_estimation.fact_extractor import extract_values

LEFT, RIGHT, MIN_WORDS, MAX_VALUES = 3, 2, 2, 4
STOPWORDS = frozenset(
    "a an the and or of to in on at by for with from as is are was were be been being it its this that these "
    "those than then per via into onto over under our your their his her we you they i he she them us can may "
    "will would should could must shall do does did not no yes all any each every some such only also just more "
    "most less least very".split())
_WORD = re.compile(r"[A-Za-z][A-Za-z'-]*[A-Za-z]|[A-Za-z]{2,}")
_MASKS = (re.compile(r"\b[1-5]\d{2}s\b|\b[1-5]xx\b|\(\s*[1-5]\d{2}\s*\)|\b(?:HTTP|status)\s*[1-5]\d{2}\b", re.I),
          re.compile(r"\b\d+0s of\b", re.I), re.compile(r"\bv?\d+\.\d+\.\d+\b"))


def _words(s: str) -> List[str]:
    return [w.lower() for w in _WORD.findall(s) if w.lower() not in STOPWORDS]


def line_attribute(line: str, span, others=()) -> Optional[str]:
    lo, hi = span
    left, right = line[:lo], line[hi:]
    for a, b in sorted(others, reverse=True):        # mask other values in the same line
        if b <= lo:
            left = left[:a] + " " + left[b:]
        elif a >= hi:
            right = right[:a - hi] + " " + right[b - hi:]
    words = _words(left)[-LEFT:] + _words(right)[:RIGHT]
    return "ctx_" + "_".join(words) if len(words) >= MIN_WORDS else None


class LineFactExtractor:
    """Same interface as FactExtractor.extract."""

    def __init__(self, subject_resolver: Optional[Callable[[str], Optional[str]]] = None):
        self.subject_resolver = subject_resolver

    def extract(self, text: str, *, artifact_id: str, source_id: str, domain: str, t_created=None, t_valid=None,
                subject_hint: Optional[str] = None) -> List[Fact]:
        facts: List[Fact] = []
        offset = 0
        for i, line in enumerate(text.split("\n")):
            start, offset = offset, offset + len(line) + 1
            if not line.strip():
                continue
            masked = line
            for m in _MASKS:
                masked = m.sub(lambda mm: " " * len(mm.group(0)), masked)
            vals = [v for v in extract_values(masked) if v.value_type in ("NUMERIC", "DATE")]
            if not vals or len(vals) > MAX_VALUES:
                continue
            subj = (self.subject_resolver(line) if self.subject_resolver else None) or subject_hint
            if not subj:
                continue
            spans = [v.span for v in vals]
            attrs = [line_attribute(masked, v.span, [s for s in spans if s != v.span]) for v in vals]
            for j, (v, attr) in enumerate(zip(vals, attrs)):
                if attr is None:
                    continue
                if attrs.count(attr) > 1:                 # table row: same words around several cells
                    attr = f"{attr}_{attrs[:j + 1].count(attr)}"
                facts.append(Fact(fact_id=f"{artifact_id}#l{i}v{j}:{attr}", subject=subj, attribute=attr,
                                  value=v.value, value_type=v.value_type, numeric_value=v.numeric, unit=v.unit,
                                  source_id=source_id, artifact_id=artifact_id, domain=domain, t_valid=t_valid,
                                  t_created=t_created, span=(start + v.span[0], start + v.span[1])))
        return facts
