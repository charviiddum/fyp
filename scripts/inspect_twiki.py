"""
Inspect TWiki_Probes.zip BEFORE trusting the loader (roadmap step 8, E5).

    mkdir -p data/temporalwiki
    curl -L -o data/temporalwiki/TWiki_Probes.zip https://huggingface.co/datasets/seonghyeonye/TemporalWiki/resolve/main/TWiki_Probes.zip
    python -m scripts.inspect_twiki --zip data/temporalwiki/TWiki_Probes.zip

Prints the members, the first rows of each, what the loader recognised, and how many changes pair with an old value.
"""
from __future__ import annotations

import argparse
import zipfile
from collections import Counter

from p1_data.loaders.temporalwiki import _meta, _rows, load_probes, pair_changes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default="data/temporalwiki/TWiki_Probes.zip")
    ap.add_argument("--rows", type=int, default=2)
    a = ap.parse_args()
    with zipfile.ZipFile(a.zip) as z:
        members = [i for i in z.infolist() if not i.filename.endswith("/")]
        print(f"{len(members)} members:")
        for i in members:
            period, changed = _meta(i.filename)
            print(f"  {i.filename:60s} {i.file_size:>10,d} B   period={period or '?'}  changed={changed}")
        for i in members[:8]:
            name = i.filename.lower()
            if not name.endswith((".json", ".jsonl", ".csv", ".tsv")):
                continue
            rows = []
            try:
                for r in _rows(name, z.read(i.filename)):
                    rows.append(r)
                    if len(rows) >= a.rows:
                        break
            except Exception as e:
                print(f"  ! {i.filename}: could not parse ({type(e).__name__}: {e})")
                continue
            print(f"\n  first rows of {i.filename}:")
            for r in rows:
                print(f"    {dict(list(r.items())[:8]) if isinstance(r, dict) else r}")
    triples = load_probes(a.zip)
    print(f"\nloader recognised {len(triples)} triples")
    print("  by (period, changed):", dict(Counter((t.period, t.changed) for t in triples)))
    ch = pair_changes(triples)
    n_changed = sum(t.changed for t in triples)
    print(f"  changed triples {n_changed}; paired with an OLD value from an earlier period: {len(ch)}")
    for c in ch[:5]:
        print(f"    {c.subject} | {c.relation}: {c.old!r} -> {c.new!r}  ({c.period})")
    if not triples:
        print("  NOTE: nothing recognised — send this output so the column names can be added to the loader.")
    elif not ch:
        print("  NOTE: no change paired with an old value — E5 needs another way to obtain old values (send this output).")


if __name__ == "__main__":
    main()
