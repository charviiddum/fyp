"""
p1_data/procedural.py — procedural memory (handoff §7 Agent memory: thresholds, fitted weights, efficacy).

A versioned JSON file. Each version records WHAT was fitted and FROM WHAT (seeds, modes, sample counts), so a
reported number can be traced to its calibration run. The pipeline reads the latest version (or a chosen one);
nothing is overwritten — new fits append a version.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional


class ProceduralStore:
    def __init__(self, path):
        self.path = Path(path)
        self.versions: List[Dict] = json.loads(self.path.read_text())["versions"] if self.path.exists() else []

    def add(self, *, priority_weights: Dict[str, float], trust: Dict[str, object],
            efficacy: Optional[Dict[str, Dict[str, float]]] = None, provenance: Optional[Dict] = None) -> Dict:
        v = {"version": len(self.versions) + 1, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "priority_weights": priority_weights, "trust": trust, "efficacy": efficacy,
             "provenance": provenance or {}}
        self.versions.append(v)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"versions": self.versions}, indent=2))
        return v

    def latest(self, version: Optional[int] = None) -> Optional[Dict]:
        if not self.versions:
            return None
        if version is None:
            return self.versions[-1]
        return next(v for v in self.versions if v["version"] == version)

    def apply(self, pipeline, version: Optional[int] = None) -> Optional[Dict]:
        """Load fitted parameters into a MaintenancePipeline (weights, trust beta, efficacy)."""
        from p3_optimization.priority_resolver import FEATURES, PriorityWeights
        from p3_optimization.trust_scorer import TrustModel
        v = self.latest(version)
        if v is None:
            return None
        pw = v["priority_weights"]
        pipeline.weights = PriorityWeights(*[float(pw[f]) for f in FEATURES])
        pipeline.tm = TrustModel(betas=tuple(float(b) for b in v["trust"]["betas"]),
                                 beta0=float(v["trust"]["beta0"]) if v["trust"].get("beta0") is not None else None)
        if v.get("efficacy"):
            from p3_optimization.conflict_graph import efficacy_table_from
            pipeline.efficacy = efficacy_table_from({tuple(k.split("|")): val for k, val in v["efficacy"].items()})
        return v
