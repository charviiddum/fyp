"""
E5 — real TemporalWiki changes (roadmap step 8), redesigned after inspecting the probes: 'changed' triples are
overwhelmingly ADDITIONS, mostly on multi-valued relations, and the probes never contain an old value.

    python -m scripts.run_temporal_eval --zip data/temporalwiki/TWiki_Probes.zip --additions 300

Reports relation cardinality learned from the data, the (few) functional replacements that pair, and the additions
experiment: M0 vs M6 (single-valued detector) vs M6+card (multi-valued attributes exempt from conflicts).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from p1_data.loaders.temporalwiki import load_probes, pair_changes, relation_cardinality
from eval.temporal_eval import run_additions


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default="data/temporalwiki/TWiki_Probes.zip")
    ap.add_argument("--out", default="data/temporalwiki_eval")
    ap.add_argument("--additions", type=int, default=300)
    ap.add_argument("--copy-rate", type=float, default=0.5)
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    t0 = time.time()
    triples = load_probes(a.zip)
    card = relation_cardinality(triples)
    multi = {r for r, c in card.items() if c > 1}
    changed = [t for t in triples if t.changed]
    print(f"[{time.time() - t0:5.1f}s] {len(triples)} triples; {len(card)} relations, {len(multi)} multi-valued in the data")
    share = sum(t.relation.lower() in multi for t in changed) / len(changed) if changed else 0
    print(f"  changed triples on multi-valued relations: {share:.1%}  (these are additions, not replacements)")
    print("  most frequent multi-valued relations among changes:",
          Counter(t.relation for t in changed if t.relation.lower() in multi).most_common(6))
    naive = pair_changes(triples, functional_only=False)
    functional = pair_changes(triples, functional_only=True, cardinality=card)
    print(f"  old->new pairs: naive {len(naive)}, on functional relations only {len(functional)}")
    unchanged = [t for t in triples if not t.changed]
    subjects = {t.subject.lower() for t in unchanged}
    cand = [t for t in changed if t.subject.lower() in subjects]
    print(f"  additions whose subject already has facts in the corpus: {len(cand)} of {len(changed)}")
    results = []
    for seed in range(a.seeds):
        rng = random.Random(2000 + seed)
        adds = rng.sample(cand, min(a.additions, len(cand)))
        subj = {t.subject.lower() for t in adds}
        bg_triples = [t for t in unchanged if t.subject.lower() in subj and t.period <= max(x.period for x in adds)]
        seen, background = set(), []
        for t in bg_triples:
            key = (t.subject.lower(), t.relation.lower(), t.object.lower())
            if key not in seen:
                seen.add(key)
                background.append((t.subject, t.relation, t.object))
        added = [(t.subject, t.relation, t.object) for t in adds
                 if (t.subject.lower(), t.relation.lower(), t.object.lower()) not in seen]
        r = run_additions(added, background, multi_valued=multi, at=datetime(2026, 3, 1), copy_rate=a.copy_rate,
                          seed=seed)
        results.append(r)
        print(f"\n  seed {seed}: {r['additions']} additions into {r['background_facts']} existing facts; "
              f"{r['same_key_facts']} share (subject, relation) with an addition ({r['same_key_multi_valued']} multi-valued)")
        for name, v in r["strategies"].items():
            print(f"    {name:8s} new retrievable {v['new_retrievable']}   same-key kept: multi-valued "
                  f"{v['same_key_retained_multi_valued']} / functional {v['same_key_retained_functional']}   "
                  f"controls kept {v['controls_retained']}   actions {v['worker']['actions']}"
                  + (f"  ERRORS {v['worker']['errors']}" if v['worker']['errors'] else ""))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "temporal_eval.json").write_text(json.dumps(
        {"cardinality_multi_valued": sorted(multi), "naive_pairs": len(naive), "functional_pairs": len(functional),
         "results": results}, indent=2, default=str))
    print(f"\nwrote {a.out}/temporal_eval.json  ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
