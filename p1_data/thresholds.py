"""
p1_data/thresholds.py — every decision threshold in one place, loadable from YAML, overridable from the CLI.

Owner: P1. Before this module ~25 cut-offs were literals in the code. Now:

  config/thresholds.yaml           the defaults = the values every reported Phase 1 / Review 1 number used, each
                                   marked `how: prior` (hand-set design value) — loading it reproduces the past
  scripts/calibrate_thresholds.py  LEARNS the tunable ones on DEV data only (dev seeds, train documents, the
                                   adjudicated sheet) by a fixed objective per threshold, and writes
                                   data/calibrated_thresholds.yaml with `how: calibrated` and full provenance
  --thresholds <file>              every evaluation script loads a file; held-out runs load the calibrated one,
                                   frozen, and never re-tune on held-out seeds
  --set key=value                  one-off override (sweeps, ablations)

Values the data cannot yet learn stay priors and say so (e.g. TRACE edge weights until P2-5 learns propagation).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Dict, Iterable, Optional

import yaml

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "config" / "thresholds.yaml"


@dataclass(frozen=True)
class Thresholds:
    # maintenance policy
    trust_gate_resolution: float = 0.345   # M6-TR-ID: withhold edits whose trust is below this
    # conflict detection
    num_tol: float = 0.01                  # relative numeric difference that counts as a different value
    context_blocking: float = 0.4          # context-window Jaccard for title-fallback subject pairs
    # Phase 1 links
    minhash_duplicate: float = 0.5
    semantic_duplicate: float = 0.90
    # Phase 2 links and candidate generators
    containment_edge: float = 0.6          # CONTAINS edges (batch + online)
    containment_estimator: float = 0.5     # ContainmentEstimator candidates
    anchor: float = 0.6                    # SentenceAnchorEstimator (ablation)
    edit_focus_k: int = 10                 # EditFocusEstimator top-k
    similarity_link: float = 0.80          # SIMILAR_TO edges (bge cosine)
    entity_resolution: float = 0.5         # EntityResolver acceptance probability

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "Thresholds":
        d = yaml.safe_load(Path(path or DEFAULT_PATH).read_text()) or {}
        values = d.get("values", d)
        known = {f.name for f in fields(cls)}
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"unknown threshold(s) {sorted(unknown)} in {path or DEFAULT_PATH}")
        typed = {f.name: (int if f.type in ("int", int) else float)(values[f.name]) for f in fields(cls)
                 if f.name in values}
        return cls(**typed)

    def with_overrides(self, pairs: Iterable[str]) -> "Thresholds":
        """['trust_gate_resolution=0.36', 'anchor=0.5'] -> new Thresholds."""
        kv: Dict[str, object] = {}
        types = {f.name: f.type for f in fields(self)}
        for p in pairs:
            if "=" not in p:
                raise ValueError(f"override {p!r} is not key=value")
            k, v = p.split("=", 1)
            k = k.strip()
            if k not in types:
                raise ValueError(f"unknown threshold {k!r}")
            kv[k] = int(v) if types[k] in ("int", int) else float(v)
        return replace(self, **kv)

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


def save(th: Thresholds, path: Path, provenance: Optional[Dict[str, dict]] = None, note: str = "") -> None:
    """values + per-threshold provenance ({name: {how, method, data, objective, grid, scores}})."""
    prov = provenance or {}
    doc = {"note": note, "values": th.to_dict(),
           "provenance": {k: prov.get(k, {"how": "prior"}) for k in th.to_dict()}}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))


def from_args(path: Optional[str], overrides: Iterable[str] = ()) -> Thresholds:
    """Helper for scripts: --thresholds PATH and repeated --set key=value."""
    return Thresholds.load(Path(path) if path else None).with_overrides(overrides or ())
