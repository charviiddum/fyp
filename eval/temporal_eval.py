"""
eval/temporal_eval.py — E5, external validity with a REAL change distribution (roadmap step 8).

Which facts change, and to what, come from TemporalWiki (Wikidata snapshots 2021); only the document layout is
constructed:
  * one authoritative wiki document per subject (source "confluence", tier 1), one sentence per fact:
        "The {relation} of {subject} is {object}."
  * chat copies (source "slack") restating a share `copy_rate` of the facts: "Note: the {relation} of ..."
  * CONTROL facts that did not change, to measure collateral damage
The real changes are replayed as edits of the authoritative sentences through the step-6 machinery
(change detector -> event queue -> maintenance workers). Probes ask "What is the {relation} of {subject}?" and are
scored by exact (case-insensitive) value match: CORRECT = new value, STALE = old value, WRONG, REFUSED.

Limitation to state: real change DISTRIBUTION, constructed DOCUMENTS (template sentences, planted copies).
"""
from __future__ import annotations

import random
from collections import Counter
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

from contracts.models import Edge, Fact, Node
from p1_data.change_detector import ChangeDetector, ChunkRecord, snapshot_from_graph
from p1_data.event_queue import EventQueue
from p1_data.graph_store import BiTemporalGraph
from p1_data.memory import EpisodicLog
from p1_data.source_registry import Registry
from p3_optimization.pipeline import MaintenancePipeline
from p3_optimization.priority_resolver import PolicyConfig
from p3_optimization.worker import MaintenanceWorker
from serving.bm25 import BM25, BM25Estimator
from eval.probes import CRAG


COPY_TEMPLATES = (
    "Note: the {r} of {s} is {v}.",
    "Update on {s}: the {r} of {s} is {v}, as discussed for {s}.",
    "FYI for the {s} thread, the {r} of {s} is {v} ({s}, {r}).",
)


def _sentence(subject: str, relation: str, value: str, copy: bool = False, variant: int = 0) -> str:
    """Copies vary in phrasing, and some repeat the subject / relation, as real chat messages do — which lets a
    stale copy OUTRANK the authoritative sentence. (With one plain copy template the updated source always ranked
    first and maintenance could not matter: M0 scored 1.0 in the first smoke run.)"""
    if not copy:
        return f"The {relation} of {subject} is {value}."
    return COPY_TEMPLATES[variant % len(COPY_TEMPLATES)].format(r=relation, s=subject, v=value)


class TemplateExtractor:
    """Parses the corpus's own sentences into ENTITY facts, using the KNOWN (subject, relation) keys — a lookup
    on every ' is ' split point, so subjects / relations / values may themselves contain spaces or 'of'."""

    def __init__(self, keys: Sequence[Tuple[str, str]]):
        self.prefix = {}
        for s, r in keys:
            self.prefix[f"the {r} of {s} is ".lower()] = (s, r)

    def extract(self, text: str, *, artifact_id: str, source_id: str, domain: str, t_created=None, t_valid=None,
                subject_hint=None) -> List[Fact]:
        """Finds 'the {relation} of {subject} is {value}' ANYWHERE in a line (copies have prefixes)."""
        out = []
        for line_start, line in _lines(text):
            low = line.lower()
            start = low.find("the ")
            found = False
            while start != -1 and not found:
                i = low.find(" is ", start)
                while i != -1:
                    key = self.prefix.get(low[start:i + 4])
                    if key is not None:
                        v0 = i + 4
                        rest = line[v0:]
                        cut = len(rest)
                        for term in (", as discussed", " ("):
                            j = rest.find(term)
                            if j != -1:
                                cut = min(cut, j)
                        value = rest[:cut].rstrip().rstrip(".")
                        if value:
                            s, r = key
                            fid = f"tw:{artifact_id}:{s}:{r}".replace(" ", "_")
                            out.append(Fact(fid, s.lower(), r.lower(), value, "ENTITY", 1.0, None, source_id,
                                            artifact_id, domain, span=(line_start, line_start + len(line)),
                                            t_created=t_created, t_valid=t_valid))
                            found = True
                        break
                    i = low.find(" is ", i + 1)
                start = low.find("the ", start + 1)
        return out


def _lines(text: str):
    pos = 0
    for line in text.split("\n"):
        yield pos, line
        pos += len(line) + 1


def build_corpus(changes, controls, *, copy_rate: float = 0.5, seed: int = 5, at: Optional[datetime] = None):
    """changes: FactChange list; controls: (subject, relation, value) list. Returns (graph, keys, layout)."""
    rng = random.Random(seed)
    rows = [(c.subject, c.relation, c.old, True) for c in changes] + [(s, r, v, False) for s, r, v in controls]
    keys = sorted({(s, r) for s, r, _, _ in rows})
    ex = TemplateExtractor(keys)
    g = BiTemporalGraph()
    by_subject: Dict[str, List[Tuple[str, str, bool]]] = {}
    for s, r, v, ch in rows:
        by_subject.setdefault(s, []).append((r, v, ch))
    layout = {}                                  # (subject, relation) -> authoritative chunk id
    copies = []
    for i, (s, facts) in enumerate(sorted(by_subject.items())):
        did = f"tw_{i:05d}"
        g.add_node(Node(did, "DOCUMENT", "confluence", "general", s, t_created=at))
        for j, (r, v, ch) in enumerate(facts):
            cid = f"{did}#c{j}"
            _add_chunk(g, ex, did, cid, "confluence", _sentence(s, r, v), at)
            layout[(s, r)] = cid
            if rng.random() < copy_rate:
                copies.append((s, r, v))
    for k, (s, r, v) in enumerate(copies):
        did = f"twchat_{k:05d}"
        g.add_node(Node(did, "DOCUMENT", "slack", "general", f"chat about {s}", t_created=at))
        _add_chunk(g, ex, did, f"{did}#c0", "slack", _sentence(s, r, v, copy=True, variant=rng.randrange(3)), at)
    return g, keys, layout, ex


def _add_chunk(g, ex, did, cid, src, text, at):
    g.add_node(Node(cid, "CHUNK", src, "general", text, t_created=at))
    g.add_edge(Edge(f"po:{cid}", did, cid, "PARENT_OF", 1.0, t_created=at))
    g.add_node(Node(f"emb:{cid}", "EMBEDDING", src, "general", "", t_created=at))
    g.add_edge(Edge(f"em:{cid}", cid, f"emb:{cid}", "EMBEDS", 1.0, t_created=at))
    for f in ex.extract(text, artifact_id=cid, source_id=src, domain="general", t_created=at):
        g.add_fact(f)


def read(ex, hits, subject: str, relation: str) -> Optional[str]:
    key = (subject.lower(), relation.lower())
    for cid, content, src in hits:
        for f in ex.extract(content, artifact_id=cid, source_id=src, domain="general"):
            if (f.subject, f.attribute) == key:
                return f.value
    return None


def label(answer: Optional[str], gold: str, stale: Optional[str]) -> str:
    if answer is None:
        return "REFUSED"
    a = answer.strip().lower()
    if a == gold.strip().lower():
        return "CORRECT"
    if stale is not None and a == stale.strip().lower():
        return "STALE"
    return "WRONG"


def run_temporal(changes, controls, *, at: datetime, k: int = 5, copy_rate: float = 0.5, seed: int = 5,
                 strategies: Sequence[str] = ("M0", "M6", "M6-TR"), trust_theta: float = 0.345) -> Dict[str, object]:
    from eval.erb_setup import CONFIG
    reg = Registry.load(CONFIG)
    g0, keys, layout, ex = build_corpus(changes, controls, copy_rate=copy_rate, seed=seed, at=at)
    snap0 = snapshot_from_graph(g0)
    snap1 = dict(snap0)
    for c in changes:
        cid = layout[(c.subject, c.relation)]
        r = snap1[cid]
        snap1[cid] = ChunkRecord(_sentence(c.subject, c.relation, c.new), r.source_id, r.domain, r.parent)
    det = ChangeDetector(lambda: ex)
    q = EventQueue()
    events = det.diff(snap0, snap1, at)
    for ch in events:
        q.publish(ch.event.event_id, ch)
    out = {"changes": len(changes), "controls": len(controls), "events": len(events),
           "copies": sum(1 for n in g0.nodes("CHUNK") if n.source_id == "slack"), "strategies": {}}
    for name in strategies:
        g = g0.fork()
        idx = BM25({n.artifact_id: n.content for n in g.nodes("CHUNK", retrievable_only=True)})
        cfg = PolicyConfig(trust_gate_resolution=trust_theta) if name == "M6-TR" else None
        pipe = MaintenancePipeline(g, reg, extractor=ex, log=EpisodicLog(), policy_cfg=cfg)
        plan_kw = dict(typed_only=True, extra_estimators=[BM25Estimator(idx, g)], invalidate_superseded=False,
                       conflict_scope="change", fold_quality=True, exposure_prior=0.1, quality_scope="conflicts")
        w = MaintenanceWorker(pipe, q, group=name, plan_kw=plan_kw, maintain=(name != "M0"), index=idx)
        st = w.run(at)
        res = {}
        for part, items in (("changed", [(c.subject, c.relation, c.new, c.old) for c in changes]),
                            ("controls", [(s, r, v, None) for s, r, v in controls])):
            labs = Counter()
            for s, r, gold, stale in items:
                hits = [(c, g.get_node(c).content, g.get_node(c).source_id)
                        for c, _ in idx.search(f"What is the {r} of {s}?", k)
                        if g.has_node(c) and g.get_node(c).retrievable]
                labs[label(read(ex, hits, s, r), gold, stale)] += 1
            n = sum(labs.values())
            res[part] = {"labels": dict(labs), "crag": round(sum(CRAG[l] * c for l, c in labs.items()) / n, 4) if n else None}
        res["worker"] = {"processed": st.processed, "actions": st.actions, "errors": st.errors[:3], "lag": q.lag(name)}
        out["strategies"][name] = res
    return out


def run_additions(additions, background, *, multi_valued: set, at: datetime, k: int = 5, copy_rate: float = 0.5,
                  seed: int = 5) -> Dict[str, object]:
    """E5, redesigned after inspecting the real probes: TemporalWiki 'changed' triples are overwhelmingly NEW facts
    (additions), mostly on multi-valued relations; the probes never contain an old value.
    additions:  (subject, relation, object) arriving as CREATE events in the subject's authoritative document
    background: (subject, relation, object) facts already in the corpus (unchanged probes of the same subjects)
    Measured per strategy — M0 (changes only), M6 (single-valued detector: every attribute single-valued), M6+card
    (multi-valued attributes, learned from the data, are exempt from conflicts):
      new_retrievable    the added fact reaches the top-k for its question
      same_key_retained  existing facts with the SAME (subject, relation) as an addition are still retrievable AND
                         still state their value — false-conflict damage (suppressed OR rewritten) when the relation
                         is multi-valued; for functional relations, NOT retaining the old value is the correct outcome
      controls_retained  the subjects' other facts stay retrievable"""
    from eval.erb_setup import CONFIG
    reg = Registry.load(CONFIG)
    rows = [(s, r, v) for s, r, v in background]
    keys = sorted({(s, r) for s, r, _ in rows} | {(s, r) for s, r, _ in additions})
    ex = TemplateExtractor(keys)
    rng = random.Random(seed)
    g0 = BiTemporalGraph()
    doc_of: Dict[str, str] = {}
    chunks: Dict[Tuple[str, str, str], str] = {}
    by_subject: Dict[str, List[Tuple[str, str]]] = {}
    for s, r, v in rows:
        by_subject.setdefault(s, []).append((r, v))
    for i, (s, facts) in enumerate(sorted(by_subject.items())):
        did = f"tw_{i:05d}"
        doc_of[s] = did
        g0.add_node(Node(did, "DOCUMENT", "confluence", "general", s, t_created=at))
        for j, (r, v) in enumerate(facts):
            cid = f"{did}#c{j}"
            _add_chunk(g0, ex, did, cid, "confluence", _sentence(s, r, v), at)
            chunks[(s, r, v)] = cid
            if rng.random() < copy_rate:
                cdid = f"twchat_{len(chunks):05d}"
                g0.add_node(Node(cdid, "DOCUMENT", "slack", "general", f"chat about {s}", t_created=at))
                _add_chunk(g0, ex, cdid, f"{cdid}#c0", "slack", _sentence(s, r, v, copy=True,
                                                                         variant=rng.randrange(3)), at)
    snap0 = snapshot_from_graph(g0)
    snap1 = dict(snap0)
    add_ids = {}
    for n, (s, r, v) in enumerate(additions):
        did = doc_of.get(s)
        if did is None:
            continue
        cid = f"{did}#c9{n:04d}"
        snap1[cid] = ChunkRecord(_sentence(s, r, v), "confluence", "general", did)
        add_ids[(s, r, v)] = cid
    q = EventQueue()
    events = ChangeDetector(lambda: ex).diff(snap0, snap1, at)
    for ch in events:
        q.publish(ch.event.event_id, ch)
    add_keys = {(s.lower(), r.lower()) for s, r, _ in add_ids}
    same_key = [f for f in chunks if (f[0].lower(), f[1].lower()) in add_keys]
    controls = [f for f in chunks if (f[0].lower(), f[1].lower()) not in add_keys]
    out = {"additions": len(add_ids), "events": len(events), "background_facts": len(chunks),
           "same_key_facts": len(same_key), "control_facts": len(controls),
           "same_key_multi_valued": sum(1 for f in same_key if f[1].lower() in multi_valued), "strategies": {}}
    for name in ("M0", "M6", "M6+card"):
        g = g0.fork()
        idx = BM25({n.artifact_id: n.content for n in g.nodes("CHUNK", retrievable_only=True)})
        pipe = MaintenancePipeline(g, reg, extractor=ex, log=EpisodicLog())
        if name == "M6+card":
            pipe.detector.multi_valued = set(multi_valued)
        plan_kw = dict(typed_only=True, extra_estimators=[BM25Estimator(idx, g)], invalidate_superseded=False,
                       conflict_scope="change", fold_quality=True, exposure_prior=0.1, quality_scope="conflicts")
        w = MaintenanceWorker(pipe, q, group=name, plan_kw=plan_kw, maintain=(name != "M0"), index=idx)
        st = w.run(at)

        def retrievable(cid):
            return g.has_node(cid) and g.get_node(cid).retrievable

        def still_states(fact):
            """Retained = still retrievable AND still saying the same value. Retrievability alone missed that the
            single-valued M6 REWRITES existing true facts ('characters: Atom Ant' -> 'Scooby-Doo')."""
            s_, r_, v_ = fact
            cid = chunks[fact]
            if not retrievable(cid):
                return False
            node = g.get_node(cid)
            return any((f.subject, f.attribute, f.value.lower()) == (s_.lower(), r_.lower(), v_.lower())
                       for f in ex.extract(node.content, artifact_id=cid, source_id=node.source_id, domain="general"))

        def in_topk(s, r, v):
            hits = [(c, g.get_node(c).content, g.get_node(c).source_id) for c, _ in
                    idx.search(f"What is the {r} of {s}?", k) if retrievable(c)]
            return any((f.subject, f.attribute, f.value.lower()) == (s.lower(), r.lower(), v.lower())
                       for c, content, src in hits for f in ex.extract(content, artifact_id=c, source_id=src,
                                                                       domain="general"))
        rate = lambda xs: round(sum(xs) / len(xs), 4) if xs else None  # noqa: E731
        out["strategies"][name] = {
            "new_retrievable": rate([in_topk(*f) for f in add_ids]),
            "same_key_retained": rate([still_states(f) for f in same_key]),
            "same_key_retained_multi_valued": rate([still_states(f) for f in same_key if f[1].lower() in multi_valued]),
            "same_key_retained_functional": rate([still_states(f) for f in same_key if f[1].lower() not in multi_valued]),
            "controls_retained": rate([still_states(f) for f in controls]),
            "worker": {"processed": st.processed, "actions": st.actions, "errors": st.errors[:3], "lag": q.lag(name)}}
    return out
