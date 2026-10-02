"""
p3_optimization/regenerator.py — regenerate a GENERATED artifact from its CURRENT sources (roadmap step 9).

Until step 9 the executor's REBUILD only re-embedded, so REBUILD of a generated summary promised a repair that never
happened (removed in increment 7). This regenerator is deterministic and fact-guided — no LLM (handoff §8.2):
for each typed fact the old summary stated, the sentence of a current DERIVED_FROM source stating the same
(subject, attribute) replaces it; sources without such a sentence contribute nothing. If no fact can be located the
regenerator returns None and the executor refuses the REBUILD (never a silent no-op).
"""
from __future__ import annotations

from typing import Optional

from p2_estimation.chunker import split_sentences


class FactGuidedRegenerator:
    def __init__(self, extractor, prefix: str = "Summary: "):
        self.extractor, self.prefix = extractor, prefix

    def __call__(self, gen_id: str, graph) -> Optional[str]:
        node = graph.get_node(gen_id)
        wanted = {(f.subject, f.attribute) for f in graph.facts_for(gen_id, as_of=None) if f.value_type != "TEXT"} \
            or {(f.subject, f.attribute) for f in self.extractor.extract(node.content, artifact_id=gen_id,
                                                                         source_id=node.source_id, domain=node.domain)
                if f.value_type != "TEXT"}
        attrs = {a for _, a in wanted}
        sources = [e for e in graph.edges("DERIVED_FROM") if e.src == gen_id]
        picked = []
        for e in sorted(sources, key=lambda e: (-e.weight, e.dst)):
            if not graph.has_node(e.dst) or not graph.get_node(e.dst).retrievable:
                continue
            src = graph.get_node(e.dst)
            for sent in split_sentences(src.content):
                facts = [f for f in self.extractor.extract(sent, artifact_id=e.dst, source_id=src.source_id,
                                                           domain=src.domain) if f.value_type != "TEXT"]
                if any(f.attribute in attrs for f in facts) and sent not in picked:
                    picked.append(sent)
        if not picked:
            return None
        body = " ".join(s.rstrip(".") + "." for s in picked)
        return self.prefix + body[0].lower() + body[1:] if self.prefix and body else body
