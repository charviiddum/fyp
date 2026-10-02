"""
p1_data/loaders/temporalwiki.py — TemporalWiki (Jang et al., EMNLP 2022, arXiv:2204.14211;
hf: seonghyeonye/TemporalWiki — TWiki_Probes.zip, 620 kB).

TWiki-Probes are Wikidata triples per monthly period (2021.08–2021.12, periods 0809, 0910, 1011, 1112), split into
CHANGED (changed since the previous snapshot) and UNCHANGED. The zip's internal layout is not documented where
we looked, so this loader is TOLERANT and must be confirmed with `scripts.inspect_twiki`:
  * reads every .json / .jsonl / .csv / .tsv member
  * subject / relation / object columns recognised under common names (see *_KEYS)
  * period = first 4-digit group in the member path; changed vs unchanged from the path ('unchanged' tested first)
A changed probe states the NEW fact. The OLD value is recovered by matching the same (subject, relation) in an
EARLIER period with a different object (`pair_changes`); the inspector reports how many changes pair up.
"""
from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

SUBJECT_KEYS = ("subject", "subj", "sub", "s", "subject_label", "subject_name", "head")
RELATION_KEYS = ("relation", "predicate", "rel", "property", "r", "relation_label", "p")
OBJECT_KEYS = ("object", "obj", "o", "object_label", "answer", "tail", "target")


@dataclass(frozen=True)
class Triple:
    subject: str
    relation: str
    object: str
    period: str
    changed: bool
    source_file: str


@dataclass(frozen=True)
class FactChange:
    subject: str
    relation: str
    old: str
    new: str
    period: str            # the period in which the change was observed


def _pick(row: dict, keys) -> Optional[str]:
    low = {str(k).lower(): v for k, v in row.items()}
    for k in keys:
        if k in low and low[k] not in (None, ""):
            v = low[k]
            return v if isinstance(v, str) else str(v)
    return None


def _rows(name: str, raw: bytes) -> Iterable[dict]:
    text = raw.decode("utf-8", errors="replace")
    if name.endswith(".jsonl"):
        for line in text.splitlines():
            line = line.strip()
            if line:
                yield json.loads(line)
    elif name.endswith(".json"):
        data = json.loads(text)
        if isinstance(data, dict):
            data = next((v for v in data.values() if isinstance(v, list)), [data])
        for r in data:
            if isinstance(r, dict):
                yield r
            elif isinstance(r, (list, tuple)) and len(r) >= 3:
                yield {"subject": r[0], "relation": r[1], "object": r[2]}
    elif name.endswith((".csv", ".tsv")):
        yield from csv.DictReader(io.StringIO(text), delimiter="\t" if name.endswith(".tsv") else ",")


def _meta(path: str) -> Tuple[str, Optional[bool]]:
    m = re.search(r"(\d{4})", path)
    low = path.lower()
    changed = False if "unchanged" in low else (True if "changed" in low else None)
    return (m.group(1) if m else ""), changed


def load_probes(zip_path) -> List[Triple]:
    out = []
    with zipfile.ZipFile(zip_path) as z:
        for name in sorted(z.namelist()):
            if name.endswith("/") or not name.lower().endswith((".json", ".jsonl", ".csv", ".tsv")):
                continue
            period, changed = _meta(name)
            for row in _rows(name.lower(), z.read(name)):
                s, r, o = _pick(row, SUBJECT_KEYS), _pick(row, RELATION_KEYS), _pick(row, OBJECT_KEYS)
                if s and r and o:
                    out.append(Triple(s.strip(), r.strip(), o.strip(), period, bool(changed), name))
    return out


def relation_cardinality(triples: Iterable[Triple]) -> Dict[str, int]:
    """Max number of distinct objects one subject has for a relation WITHIN one probe file (one snapshot).
    > 1 means the relation is multi-valued (characters, has part, composer ...): a new object is an ADDITION,
    not a replacement. Inspection of the real probes (step 8): all 12 'old -> new' pairs found by the naive
    pairing were additions to multi-valued relations (e.g. Scoob! characters: Atom Ant -> Scooby-Doo)."""
    per: Dict[Tuple[str, str, str], set] = {}
    for t in triples:
        per.setdefault((t.source_file, t.subject.lower(), t.relation.lower()), set()).add(t.object.lower())
    card: Dict[str, int] = {}
    for (_, _, rel), objs in per.items():
        card[rel] = max(card.get(rel, 0), len(objs))
    return card


def pair_changes(triples: Iterable[Triple], *, functional_only: bool = True,
                 cardinality: Optional[Dict[str, int]] = None) -> List[FactChange]:
    """Old value of a changed (subject, relation) = its object in the latest EARLIER period, if different.
    functional_only: only relations the data shows as single-valued (cardinality 1) — otherwise a 'change' is
    usually an ADDITION and pairing manufactures false replacements."""
    triples = list(triples)
    card = cardinality if cardinality is not None else relation_cardinality(triples)
    by_key: Dict[Tuple[str, str], List[Triple]] = {}
    for t in triples:
        if functional_only and card.get(t.relation.lower(), 1) > 1:
            continue
        by_key.setdefault((t.subject.lower(), t.relation.lower()), []).append(t)
    out, seen = [], set()
    for key, ts in by_key.items():
        ts = sorted(ts, key=lambda t: t.period)
        for i, t in enumerate(ts):
            if not t.changed:
                continue
            earlier = [e for e in ts[:i] if e.period < t.period and e.object.lower() != t.object.lower()]
            if earlier:
                old = earlier[-1]
                k = (key, old.object.lower(), t.object.lower())
                if k not in seen:
                    seen.add(k)
                    out.append(FactChange(t.subject, t.relation, old.object, t.object, t.period))
    return out
