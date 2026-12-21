"""
eval/entity_resolution_eval.py — Review 1 evidence for cross-document entity resolution (template §4.3).

Gold must not come from the resolver (research safeguard, template §4.3). Two sources, reported separately:

  1. CONSTRUCTION-DERIVED alias benchmark (this module). Base entity names are taken from the corpus (the subjects
     the extractor found, or a given list) and rewritten into surface variants the way enterprise text varies them:
     case and separator changes, generic heads ('Project X', 'X service'), corporate suffixes, a transposition
     typo, a dropped hyphen. Every variant's gold cluster is its base. HARD NEGATIVES are added on purpose:
     versioned siblings ('X-v2' vs 'X-v3') and token-sharing siblings — the cases a similarity threshold gets wrong.
     Bases are split by hash into DEV (fit weights / pick threshold) and TEST (report).
  2. A hand-adjudicated sample of resolved ERB pairs (export_adjudication_sample) — precision on real mentions.

Systems compared on identical TEST mentions:
  exact        Phase 1 behaviour: subjects equal as strings
  normalised   equal after normalise() only (no similarity)
  prior        EntityResolver with the [DESIGN] prior weights
  fitted       EntityResolver with weights fitted on DEV pairs
"""
from __future__ import annotations

import csv
import hashlib
import random
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from p2_estimation.entity_resolver import (EntityResolution, EntityResolver, Mention, candidate_pairs, normalise,
                                           pairwise_prf, raw_tokens)


def _typo(tok: str, rng: random.Random) -> str:
    if len(tok) < 5:
        return tok
    i = rng.randrange(1, len(tok) - 2)
    return tok[:i] + tok[i + 1] + tok[i] + tok[i + 2:]


def variants(base: str, rng: random.Random, n: int = 4) -> List[str]:
    toks = raw_tokens(base)
    if not toks:
        return []
    title = " ".join(t.capitalize() for t in toks)
    longest = max(range(len(toks)), key=lambda i: len(toks[i]))
    typo = " ".join(_typo(t, rng) if i == longest else t for i, t in enumerate(toks))
    pool = [
        title,                                   # Orion Gateway
        "_".join(toks),                          # orion_gateway
        f"Project {title}",                      # Project Orion Gateway
        f"{title} service",                      # Orion Gateway service
        f"{title} Inc.",                         # corporate suffix
        f"the {'-'.join(toks)} team",            # the orion-gateway team
        typo,                                    # transposition typo
        "".join(toks) if len(toks) > 1 else title.upper(),   # oriongateway (hard: no separator)
    ]
    pool = [p for p in dict.fromkeys(pool) if p != base]
    return rng.sample(pool, min(n, len(pool)))


TITLE_FRAMES = (("runbook", "for", "{}", "latency", "triage"), ("{}", "rollout", "playbook", "for", "enterprise", "tenants"),
                ("postmortem", "{}", "outage", "and", "fallback", "activation"), ("prd", "{}", "migration", "workflow", "ga"))
EXTENSIONS = ("runtime", "gateway", "router", "scheduler", "exporter", "broker", "console", "agent")


def build_alias_benchmark(bases: Sequence[str], *, seed: int = 0, n_variants: int = 4,
                          sibling_share: float = 0.3, extension_share: float = 0.3,
                          title_share: float = 0.3) -> Dict[str, str]:
    """mention -> gold entity. Hard negatives, each a separate entity:
      versioned siblings      'X-v2' vs 'X-v3'
      extensions              'X' vs 'X runtime' — a more specific, different component
      document titles         'X' vs 'runbook_for_X_latency_triage' — a document ABOUT X is not X
    The last two are the error shapes found by adjudicating real ERB merges (52 of 80 were term-vs-title)."""
    rng = random.Random(seed)
    gold: Dict[str, str] = {}
    for b in sorted(set(bases)):
        ents = [b]
        if rng.random() < sibling_share:
            ents += [f"{b}-v2", f"{b}-v3"]
        toks = raw_tokens(b)
        if toks and rng.random() < extension_share:
            ext = rng.choice([e for e in EXTENSIONS if e not in toks] or ["x"])
            gold.setdefault(f"{'-'.join(toks)}-{ext}", f"{'-'.join(toks)}-{ext}")
        if toks and rng.random() < title_share:
            frame = rng.choice(TITLE_FRAMES)
            t = "_".join(w for part in frame for w in (toks if part == "{}" else [part]))
            gold.setdefault(t, t)
        for e in ents:
            gold.setdefault(e, e)
            for v in variants(e, rng, n_variants):
                gold.setdefault(v, e)
    return gold


def split_bases(bases: Sequence[str], dev_share: float = 0.5, salt: str = "er-split") -> Tuple[List[str], List[str]]:
    dev, test = [], []
    for b in sorted(set(bases)):
        h = int(hashlib.sha1(f"{salt}:{b}".encode()).hexdigest(), 16) % 1000
        (dev if h < dev_share * 1000 else test).append(b)
    return dev, test


def _mentions(gold: Dict[str, str]) -> List[Mention]:
    return [Mention(m, normalise(m.replace("_", " "))) for m in sorted(gold)]


def _baseline(mentions: Sequence[Mention], key) -> EntityResolution:
    groups: Dict[str, List[str]] = defaultdict(list)
    for m in mentions:
        groups[key(m)].append(m.text)
    entity_of, canonical, members = {}, {}, {}
    for k, ms in groups.items():
        eid = f"ent:{k}"
        canonical[eid], members[eid] = sorted(ms)[0], sorted(ms)
        for t in ms:
            entity_of[t] = eid
    return EntityResolution(entity_of, canonical, members)


def run_entity_resolution_eval(bases: Sequence[str], *, seed: int = 0, threshold: float = 0.5) -> Dict[str, object]:
    dev_b, test_b = split_bases(bases)
    dev_gold = build_alias_benchmark(dev_b, seed=seed)
    test_gold = build_alias_benchmark(test_b, seed=seed + 1)
    dev_m, test_m = _mentions(dev_gold), _mentions(test_gold)

    # DEV training pairs: blocked candidate pairs (what the resolver will actually see) + all positives
    pairs = set(candidate_pairs(dev_m))
    by_ent = defaultdict(list)
    for i, m in enumerate(dev_m):
        by_ent[dev_gold[m.text]].append(i)
    for ids in by_ent.values():
        pairs.update(combinations(sorted(ids), 2))
    X = [(dev_m[i], dev_m[j]) for i, j in sorted(pairs)]
    y = [int(dev_gold[a.text] == dev_gold[b.text]) for a, b in X]

    systems = {
        "exact": _baseline(test_m, lambda m: m.text),
        "normalised": _baseline(test_m, lambda m: m.norm),
        "prior": EntityResolver(threshold).resolve(test_m),
    }
    fitted = EntityResolver(threshold)
    try:
        fitted.fit(X, y)
        systems["fitted"] = fitted.resolve(test_m)
    except ValueError as e:
        systems["fitted_error"] = str(e)       # type: ignore[assignment]
    out = {name: pairwise_prf(res, test_gold) for name, res in systems.items() if isinstance(res, EntityResolution)}
    blk = EntityResolver(threshold).resolve(test_m).blocking
    gold_pairs = {tuple(sorted((a, b))) for a, b in combinations(sorted(test_gold), 2) if test_gold[a] == test_gold[b]}
    idx = {m.text: i for i, m in enumerate(test_m)}
    cand = candidate_pairs(test_m)
    blocked = sum(1 for a, b in gold_pairs if tuple(sorted((idx[a], idx[b]))) in cand
                  or test_m[idx[a]].norm == test_m[idx[b]].norm)
    return {"systems": out,
            "dev": {"bases": len(dev_b), "mentions": len(dev_m), "train_pairs": len(X), "positives": int(sum(y))},
            "test": {"bases": len(test_b), "mentions": len(test_m), "gold_pairs": len(gold_pairs),
                     "blocking_recall": round(blocked / len(gold_pairs), 4) if gold_pairs else 1.0,
                     "candidate_pairs": blk.candidate_pairs, "skipped_blocks": blk.skipped_blocks},
            "threshold": threshold,
            "fitted_weights": [round(float(w), 3) for w in fitted.w] if fitted.fitted else None}


def export_adjudication_sample(res: EntityResolution, path: Path, n: int = 100, seed: int = 0) -> int:
    """Random sample of resolved multi-mention pairs for manual labelling (columns: a, b, score, label)."""
    pairs = sorted(res.scores.items())
    pairs = [p for p in pairs if p[0][0] != p[0][1]]
    random.Random(seed).shuffle(pairs)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["mention_a", "mention_b", "score", "same_entity (y/n)"])
        for (a, b), s in pairs[:n]:
            w.writerow([a, b, s, ""])
    return min(n, len(pairs))
