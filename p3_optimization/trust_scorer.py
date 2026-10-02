"""
p3_optimization/trust_scorer.py — Trust(a) and the trust gate (handoff §7 L6, novelty N4).

Owner: P3.

    Trust = σ(β0 + β1·Reliability + β2·Agreement + β3·HistoricalAccuracy + β4·EvidenceDensity)

Two corrections vs. the handoff draft (docs/VALIDITY_REVIEW.md §B4, §B5):

1. Centring. With the draft default β = (0, 1, 1, 1, 0.5) every input in [0,1]
   maps into σ([0, 3.5]) = [0.50, 0.97]: an artifact with zero reliability,
   zero agreement and zero history still scores 0.5, so thresholds like
   θ_low = 0.6 are nearly unreachable from below. Default β0 is now
   −½·Σβ_i, which maps the all-0.5 input to 0.5 and spans ≈[0.15, 0.85].

2. What the gate scores. The draft gated on Trust(a) of the artifact being
   rewritten. The risk of UPDATE is writing a *wrong value into* a, so the
   gate must score the evidence for the value to be written — the winning
   fact's source — not a itself. `update_trust()` does that.

Calibration (reliability diagram, Brier, ECE) must be reported; an
uncalibrated trust score is decoration, not a safety mechanism.
Fit β by logistic regression on a CALIBRATION split of executed actions
(label: did the action improve the oracle?). Never on eval queries.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from contracts.models import TrustScore

COMPONENTS = ("reliability", "agreement", "history", "evidence_density")


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


@dataclass
class TrustModel:
    betas: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 0.5)
    beta0: Optional[float] = None       # None -> centred default

    @property
    def intercept(self) -> float:
        return -0.5 * sum(self.betas) if self.beta0 is None else self.beta0

    def score(self, artifact_id: str, *, reliability: float, agreement: float, history: float,
              evidence_density: float) -> TrustScore:
        x = (reliability, agreement, history, evidence_density)
        for name, v in zip(COMPONENTS, x):
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"{name}={v} outside [0,1]")
        z = self.intercept + sum(b * v for b, v in zip(self.betas, x))
        return TrustScore(artifact_id, round(_sigmoid(z), 6), dict(zip(COMPONENTS, x)))

    def fit(self, X: np.ndarray, y: np.ndarray, l2: float = 1e-2, iters: int = 2000, lr: float = 0.5) -> "TrustModel":
        """Plain gradient-descent logistic regression (no sklearn dependency required)."""
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        Xb = np.hstack([np.ones((len(X), 1)), X])
        w = np.zeros(Xb.shape[1])
        for _ in range(iters):
            p = 1 / (1 + np.exp(-Xb @ w))
            g = Xb.T @ (p - y) / len(y) + l2 * np.r_[0, w[1:]]
            w -= lr * g
        return TrustModel(betas=tuple(float(v) for v in w[1:]), beta0=float(w[0]))


def evidence_density(n_corroborating: int, saturation: int = 3) -> float:
    """Independent corroborating claims, saturating. Copies should already be
    collapsed by truth_discovery.copy_multipliers before counting."""
    return min(1.0, n_corroborating / saturation)


def update_trust(model: TrustModel, target_artifact: str, *, evidence_source_reliability: float,
                 agreement: float, history: float, n_corroborating: int) -> TrustScore:
    """Trust in the value that UPDATE would write into `target_artifact`."""
    return model.score(target_artifact, reliability=evidence_source_reliability, agreement=agreement,
                       history=history, evidence_density=evidence_density(n_corroborating))


def gate_blocks_update(trust: float, impact: float, theta_low: float, theta_high: float) -> bool:
    """N4: low trust + high impact => UPDATE removed from the feasible set (hard constraint)."""
    return trust < theta_low and impact > theta_high


# ─────────────────────────────── calibration ───────────────────────────────
def brier(probs: Sequence[float], labels: Sequence[int]) -> float:
    p, y = np.asarray(probs, float), np.asarray(labels, float)
    return float(np.mean((p - y) ** 2)) if len(p) else float("nan")


def reliability_diagram(probs: Sequence[float], labels: Sequence[int], bins: int = 10) -> List[Dict[str, float]]:
    p, y = np.asarray(probs, float), np.asarray(labels, float)
    edges = np.linspace(0, 1, bins + 1)
    out = []
    for i in range(bins):
        m = (p >= edges[i]) & ((p < edges[i + 1]) if i < bins - 1 else (p <= edges[i + 1]))
        if m.any():
            out.append({"lo": float(edges[i]), "hi": float(edges[i + 1]), "n": int(m.sum()),
                        "confidence": float(p[m].mean()), "accuracy": float(y[m].mean())})
    return out


def ece(probs: Sequence[float], labels: Sequence[int], bins: int = 10) -> float:
    n = len(probs)
    return float(sum(b["n"] / n * abs(b["accuracy"] - b["confidence"])
                     for b in reliability_diagram(probs, labels, bins))) if n else float("nan")
