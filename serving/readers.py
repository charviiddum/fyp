"""
serving/readers.py — answer a probe from retrieved chunks.

ExtractiveReader (default): deterministic. Reads typed facts out of the top-k chunks with
the same extractor that built the fact graph and returns the value from the highest-ranked
chunk stating the probed attribute; refuses if none does. Removes generator variance, so
differences between maintenance strategies come from the STORE, which is what is being
tested. Report it as a controlled reader, not as a RAG system.

OllamaReader (optional): a local instruct model through Ollama's HTTP API at temperature 0
with a fixed seed (handoff §8.2 frozen-generator requirement). Needs `ollama serve` and a
pulled model, e.g. `ollama pull qwen2.5:3b-instruct`.

Query-time filter (M7): when retrieved chunks disagree on the probed value, keep only the
value from the most authoritative source (declared tier), then the best rank. This is the
Corrective-RAG idea of fixing the ANSWER at query time without repairing the store
(Yan et al., 2024, arXiv:2401.15884). No recency signal is available on an undated corpus.
"""
from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

Hit = Tuple[str, str, str]          # (chunk_id, content, source_id)


@dataclass
class ReadResult:
    answer: Optional[str]
    candidates: List[Tuple[int, str, str, str]] = field(default_factory=list)   # (rank, value, source, chunk)
    filtered: bool = False


class ExtractiveReader:
    name = "extractive"

    def __init__(self, extractor_factory: Callable[[], object]):
        self._make = extractor_factory

    def candidates(self, attribute: str, hits: Sequence[Hit]) -> List[Tuple[int, str, str, str]]:
        ex = self._make()
        out = []
        for rank, (cid, content, src) in enumerate(hits):
            for f in ex.extract(content, artifact_id=cid, source_id=src, domain="*", subject_hint="q"):
                if f.value_type != "TEXT" and f.attribute == attribute:
                    out.append((rank, f.value, src, cid))
        return out

    def read(self, probe, hits: Sequence[Hit], authority: Optional[Callable[[str], int]] = None) -> ReadResult:
        cands = self.candidates(probe.attribute, hits)
        if not cands:
            return ReadResult(None, cands)
        if authority is not None and len({v for _, v, _, _ in cands}) > 1:
            best = min(cands, key=lambda c: (authority(c[2]), c[0]))
            return ReadResult(best[1], cands, filtered=True)
        return ReadResult(cands[0][1], cands)


class OllamaReader:
    name = "ollama"

    def __init__(self, model: str = "qwen2.5:3b-instruct", host: str = "http://localhost:11434",
                 extractive: Optional[ExtractiveReader] = None, timeout: float = 120.0, max_chars: int = 900):
        self.model, self.host, self.timeout, self.max_chars = model, host.rstrip("/"), timeout, max_chars
        self.extractive = extractive

    def _generate(self, prompt: str) -> str:
        body = json.dumps({"model": self.model, "prompt": prompt, "stream": False,
                           "options": {"temperature": 0, "seed": 42}}).encode()
        req = urllib.request.Request(f"{self.host}/api/generate", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())["response"]

    def read(self, probe, hits: Sequence[Hit], authority: Optional[Callable[[str], int]] = None) -> ReadResult:
        filtered = False
        if authority is not None and self.extractive is not None:
            choice = self.extractive.read(probe, hits, authority)
            if choice.filtered:                   # drop chunks that state a different value
                keep_ids = {c[3] for c in choice.candidates if c[1] == choice.answer}
                bad = {c[3] for c in choice.candidates if c[1] != choice.answer}
                hits = [h for h in hits if h[0] in keep_ids or h[0] not in bad]
                filtered = True
        ctx = "\n\n".join(f"[{i + 1}] {content[: self.max_chars]}" for i, (_, content, _) in enumerate(hits))
        prompt = ("Answer the question using only the context below. Reply with just the value and its unit. "
                  "If the context does not contain the answer, reply exactly: I don't know.\n\n"
                  f"Context:\n{ctx}\n\nQuestion: {probe.question}\nAnswer:")
        text = self._generate(prompt).strip()
        if not text or "don't know" in text.lower() or "do not know" in text.lower():
            return ReadResult(None, filtered=filtered)
        return ReadResult(text, filtered=filtered)


def answer_question(reader: "OllamaReader", question: str, hits: Sequence[Hit]) -> Optional[str]:
    """Free-form answer for native benchmark questions (not probes). Same frozen settings as
    OllamaReader.read (temperature 0, fixed seed); returns None for a refusal."""
    ctx = "\n\n".join(f"[{i + 1}] {content[: reader.max_chars]}" for i, (_, content, _) in enumerate(hits))
    prompt = ("Answer the question using only the context below, in one or two sentences. If the context does "
              "not contain the answer, reply exactly: I don't know.\n\n"
              f"Context:\n{ctx}\n\nQuestion: {question}\nAnswer:")
    text = reader._generate(prompt).strip()
    if not text or "don't know" in text.lower() or "do not know" in text.lower():
        return None
    return text
