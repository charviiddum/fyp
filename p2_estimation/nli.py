"""
p2_estimation/nli.py — contradiction scoring for free-text claims (handoff §7 L3 "free text: MNLI cross-encoder,
threshold calibrated on ContraDoc"; roadmap step 7).

CrossEncoderNLI wraps a sentence-transformers cross-encoder trained on SNLI + MultiNLI. Default:
`cross-encoder/nli-deberta-v3-small` (DeBERTa-v3-small; model card: 91.65% SNLI-test, 87.55% MNLI-mismatched;
output order contradiction, entailment, neutral). Logits -> softmax -> P(contradiction).

NLI models are not symmetric, but contradiction is, so each pair is scored in BOTH orders and the maximum is
kept (`symmetric=True`). Scores are cached by (premise, hypothesis).

LexicalNLI is the offline stand-in (negation / antonym heuristics) used in tests and when no model is installed;
results produced with it must not be reported as NLI results.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

DEFAULT_MODEL = "cross-encoder/nli-deberta-v3-small"
LABELS = ("contradiction", "entailment", "neutral")      # model-card order for the cross-encoder/nli-* family


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - x.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class _BatchScorer:
    name = "base"
    symmetric = True

    def __init__(self):
        self._cache: Dict[Tuple[str, str], float] = {}

    def _raw(self, pairs: Sequence[Tuple[str, str]]) -> np.ndarray:
        raise NotImplementedError

    def score_pairs(self, pairs: Sequence[Tuple[str, str]]) -> np.ndarray:
        """P(contradiction) per pair (max over both orders when symmetric)."""
        todo = []
        for a, b in pairs:
            for p in ((a, b), (b, a)) if self.symmetric else ((a, b),):
                if p not in self._cache:
                    todo.append(p)
        todo = list(dict.fromkeys(todo))
        if todo:
            for p, v in zip(todo, self._raw(todo)):
                self._cache[p] = float(v)
        out = []
        for a, b in pairs:
            v = self._cache[(a, b)]
            if self.symmetric:
                v = max(v, self._cache[(b, a)])
            out.append(v)
        return np.array(out, dtype=float)

    def __call__(self, premise: str, hypothesis: str) -> float:
        """The conflict detector's NLIScorer signature."""
        return float(self.score_pairs([(premise, hypothesis)])[0])


class CrossEncoderNLI(_BatchScorer):
    def __init__(self, model_name: str = DEFAULT_MODEL, *, batch_size: int = 32, symmetric: bool = True,
                 max_length: int = 256, model=None):
        """`model`: an object with .predict(pairs) -> logits (n, 3), for tests; otherwise loaded lazily."""
        super().__init__()
        self.model_name, self.batch_size, self.symmetric, self.max_length = model_name, batch_size, symmetric, max_length
        self._model = model
        self.name = f"cross-encoder:{model_name}"

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as e:                       # pragma: no cover - environment dependent
                raise ImportError("CrossEncoderNLI needs `python -m pip install sentence-transformers`") from e
            self._model = CrossEncoder(self.model_name, max_length=self.max_length)
        return self._model

    def _raw(self, pairs):
        m = self._load()
        logits = np.asarray(m.predict(list(pairs), batch_size=self.batch_size, show_progress_bar=False)
                            if hasattr(m, "predict") else m(list(pairs)), dtype=float)
        if logits.ndim != 2 or logits.shape[1] != 3:
            raise ValueError(f"expected (n, 3) NLI logits, got {logits.shape}")
        return _softmax(logits)[:, LABELS.index("contradiction")]


class LexicalNLI(_BatchScorer):
    """Offline stand-in wrapping the detector's lexical negation heuristic. NOT an NLI model."""
    name = "lexical-stand-in"

    def _raw(self, pairs):
        from p2_estimation.conflict_detector import lexical_negation_scorer
        return np.array([lexical_negation_scorer(a, b) for a, b in pairs], dtype=float)
