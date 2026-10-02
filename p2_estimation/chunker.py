"""
p2_estimation/chunker.py — frozen baseline chunking (handoff §8.2; Wang et al., EMNLP 2024).

256 tokens, 32-token overlap, sentence-boundary aware. Tokens are whitespace tokens
here; bge-small's WordPiece count is ~1.2–1.4x higher, so a 256-word chunk is
~330 model tokens, well inside the 512 limit. If the team's inherited chunker
counts model tokens, keep that one — the config, not the file, is what is frozen.

Normalisation: the dataset preview shows literal "\\n" sequences inside content;
they are turned into real newlines before sentence splitting.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9$`*#(\[])|\n{2,}|\n(?=\s*[-*#\d]+[.)]?\s)")


@dataclass(frozen=True)
class Chunk:
    index: int
    text: str
    start_char: int
    n_tokens: int


def normalise(text: str) -> str:
    t = (text or "").replace("\\n", "\n").replace("\r\n", "\n")
    return re.sub(r"[ \t]+", " ", t).strip()


def split_sentences(text: str) -> List[str]:
    return [s.strip() for s in _SENT.split(text) if s and s.strip()]


def chunk_text(text: str, max_tokens: int = 256, overlap: int = 32) -> List[Chunk]:
    if overlap >= max_tokens:
        raise ValueError("overlap must be smaller than max_tokens")
    text = normalise(text)
    sents = split_sentences(text)
    chunks: List[Chunk] = []
    cur: List[str] = []
    cur_len = 0
    cursor = 0

    def emit() -> None:
        body = "\n".join(cur).strip()          # keep line structure: bullets must stay separate clauses
        if body:
            pos = text.find(cur[0][:40], max(0, cursor - 2000))
            chunks.append(Chunk(len(chunks), body, max(pos, 0), len(body.split())))

    for s in sents:
        toks = s.split()
        if len(toks) > max_tokens:                        # hard-split very long sentences
            for i in range(0, len(toks), max_tokens - overlap):
                piece = " ".join(toks[i:i + max_tokens])   # hard split of one overlong sentence
                if cur:
                    emit()
                    cur, cur_len = [], 0
                cur, cur_len = [piece], len(piece.split())
                emit()
                cur, cur_len = [], 0
            continue
        if cur_len + len(toks) > max_tokens and cur:
            emit()
            tail: List[str] = []                           # sentence-aligned overlap
            n = 0
            for prev in reversed(cur):
                if n + len(prev.split()) > overlap:
                    break
                tail.insert(0, prev)
                n += len(prev.split())
            cur, cur_len = tail, n
        cur.append(s)
        cur_len += len(toks)
        cursor = text.find(s[:40], cursor)
    emit()
    return chunks
