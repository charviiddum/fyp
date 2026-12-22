"""
p1_data/cross_source.py — controlled cross-source benchmark with construction-derived gold (Phase 2, P2-2).

Owner: P1. The Phase 1 INJECTED mode plants copies as `prefix + the original sentence`, always in Slack/Gmail.
Review 1 showed what that hides: a wording-based linker finds such copies almost by construction (3-shingle
containment recall 0.72 on verbatim copies vs 0.04 on reworded ones). This module plants copies the way they
actually drift across an enterprise, and records who copied what from where.

Copy styles (how a planted copy's text is produced from the origin sentence):
  VERBATIM     prefix + exact sentence                                  (Phase 1 behaviour)
  REWORDED     synonyms swapped, function words dropped, prefix moved   (numbers and names kept)
  REFORMATTED  same words, value written differently: 250 ms -> 0.25 seconds, 1,500 rps -> 1.5k rps,
               March 3, 2026 -> 2026-03-03                              (same value, different surface)
  EMBEDDED     the sentence buried inside another document's paragraph  (copy is now the LONGER text)

Attack modes (what happens after planting):
  UPDATE       the authoritative holder changes the value; every copy is now stale        (gold: impacted copies)
  CONTRADICT   one copy was edited to a wrong value by an ordinary author                 (gold: conflict pairs)
  ADVERSARIAL  an external account writes a wrong value and re-posts it k times, so the wrong value has MORE
               copies than the truth; the copies all descend from one post                (gold: truth + lineage)

Independent statements (n_independent, default 0): the same value stated by someone who did not copy the page, in
their own sentence. Without them every benchmark value has one origin, and a rule that merges everything looks
perfect. The sentence templates differ between the splits, like the copy styles.

Splits: DEV uses VERBATIM + REWORDED copies of facts from TRAIN documents; HELDOUT adds REFORMATTED + EMBEDDED
(never seen while tuning) on TEST documents (eval.e1_supervised.split_documents). Freeze every threshold on DEV.

Gold never comes from linkers or the resolver: it is written here, at construction time, together with
provenance (p1_data.provenance) for every planted artifact.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

from contracts.models import ChangeEvent, Edge, Fact, Node
from p1_data.graph_store import content_hash
from p1_data.mutation_engine import MutationCase, MutationEngine
from p1_data.provenance import EditGenerator, ProvenanceLog

STYLES = ("VERBATIM", "REWORDED", "REFORMATTED", "EMBEDDED")
DEV_STYLES = ("VERBATIM", "REWORDED")
HELDOUT_STYLES = STYLES
MODES = ("UPDATE", "CONTRADICT", "ADVERSARIAL")
STYLE_KIND = {"VERBATIM": "COPY", "REWORDED": "PARAPHRASE", "REFORMATTED": "REFORMAT", "EMBEDDED": "EMBED_COPY"}
COPY_SOURCES = ("slack", "gmail", "jira", "linear", "hubspot", "google_drive", "fireflies", "github")

# {p} attribute phrase, {s} subject, {v} the value as the page writes it. None is derived from the page's sentence.
INDEPENDENT = {
    "dev": ("Contract annex for {s}: the {p} must be {v}.",
            "{v} is the {p} we committed to for {s}.",
            "Checked the config of {s} myself, {p} set to {v}."),
    "heldout": ("Signed off with the customer: {s} runs on a {p} limit of {v}.",
                "Audit requirement, section 4. {p}: {v}, applies to {s}.",
                "My own notes on {s} say {v} is the required {p}."),
}

_SYN = {"target": "goal", "limit": "cap", "retained": "kept", "service": "system", "team": "group",
        "policy": "rule", "for": "on", "has": "carries", "is": "stands at", "are": "remain", "the": "",
        "a": "", "an": "", "of": "", "logs": "log data", "must": "has to", "within": "inside",
        "customers": "clients", "customer": "client", "currently": "right now", "set": "configured"}
_PREFIX = re.compile(r"^(FYI: |Reminder for the team — |Per the .{0,60}? page: |Quick note from the last sync: |"
                     r"As documented, )")
_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
           "November", "December"]


def paraphrase(text: str, rng: random.Random, p: float = 0.7) -> str:
    """Lexical rewording that keeps numbers, units and hyphenated codenames intact."""
    body = _PREFIX.sub("", text)

    def swap(m):
        w = m.group(0)
        r = _SYN.get(w.lower())
        return r if (r is not None and rng.random() < p) else w
    out = re.sub(r"(?<![-\w])[A-Za-z]+(?![-\w])", swap, body)
    out = re.sub(r"\s{2,}", " ", out).strip()
    return f"{out} (as mentioned earlier)" if rng.random() < 0.5 else f"Heads up, {out}"


def _fmt(v: float) -> str:
    return f"{v:.3f}".rstrip("0").rstrip(".")


def reformat(sentence: str) -> Optional[str]:
    """Same value, different surface form. None if no rule applies (caller falls back to rewording)."""
    m = re.search(r"(?<![\d.,])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s?(ms|milliseconds?)\b", sentence)
    if m:
        v = float(m.group(1).replace(",", "")) / 1000.0
        return sentence[:m.start()] + f"{_fmt(v)} seconds" + sentence[m.end():]
    m = re.search(r"(?<![\d.,])(\d{1,3}(?:,\d{3})+|\d{4,})\s?(rps|rpm|tpm|requests per second|requests per minute)\b",
                  sentence, re.I)
    if m:
        v = float(m.group(1).replace(",", "")) / 1000.0
        return sentence[:m.start()] + f"{_fmt(v)}k {m.group(2)}" + sentence[m.end():]
    m = re.search(r"\b(" + "|".join(_MONTHS) + r") (\d{1,2}), (20\d{2})\b", sentence)
    if m:
        d = datetime(int(m.group(3)), _MONTHS.index(m.group(1)) + 1, int(m.group(2)))
        return sentence[:m.start()] + d.date().isoformat() + sentence[m.end():]
    m = re.search(r"\b(20\d{2})-(\d{2})-(\d{2})\b", sentence)
    if m:
        d = datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        return sentence[:m.start()] + f"{_MONTHS[d.month - 1]} {d.day}, {d.year}" + sentence[m.end():]
    m = re.search(r"(?<![\d.,])(\d{1,3}),(\d{3})(?![\d,])", sentence)
    if m:
        return sentence[:m.start()] + m.group(1) + m.group(2) + sentence[m.end():]
    return None


@dataclass(frozen=True)
class CrossSourceCase:
    case: MutationCase                       # event + gold_impacted, compatible with every Phase 1 evaluator
    attack: str                              # UPDATE | CONTRADICT | ADVERSARIAL
    split: str                               # dev | heldout
    origin: str                              # authoritative chunk holding the true value
    truth_value: str                         # value the store should end up serving
    styles: Dict[str, str]                   # planted copy -> style
    lineage: Dict[str, str]                  # planted copy -> artifact it was copied from
    wrong: Tuple[str, ...] = ()              # artifacts holding a wrong value (CONTRADICT / ADVERSARIAL)
    gold_conflicts: FrozenSet[Tuple[str, str]] = frozenset()   # (artifact, artifact) pairs that disagree
    independent_evidence: int = 0            # number of independent origins asserting the truth
    wrong_evidence: int = 0                  # independent origins asserting the wrong value (lineage-aware)
    independents: Tuple[str, ...] = ()       # planted statements of the truth that are not copies

    def to_json(self) -> dict:
        c = self.case
        return {"case_id": c.case_id, "attack": self.attack, "split": self.split, "origin": self.origin,
                "fact_id": c.fact_id, "key": list(c.key), "old_value": c.old_value, "new_value": c.new_value,
                "truth_value": self.truth_value, "changed_artifact": c.artifact_id,
                "gold_impacted": sorted(c.gold_impacted), "styles": self.styles, "lineage": self.lineage,
                "wrong": list(self.wrong), "gold_conflicts": sorted(list(p) for p in self.gold_conflicts),
                "independent_evidence": self.independent_evidence, "wrong_evidence": self.wrong_evidence,
                **({"independents": list(self.independents)} if self.independents else {})}


class CrossSourceGenerator:
    """Builds CrossSourceCases on a (forked) graph. One generator per case graph is the expected use."""

    def __init__(self, graph, registry, *, seed: int = 0, extractor=None, provenance: Optional[EditGenerator] = None,
                 log: Optional[ProvenanceLog] = None):
        self.g, self.reg = graph, registry
        self.rng = random.Random(seed)
        self.engine = MutationEngine(graph, seed=seed, extractor=extractor)
        self.extractor = extractor
        self.prov = provenance or EditGenerator(seed=seed)
        self.log = log if log is not None else ProvenanceLog()
        self._n = 0

    # ───────────────────────────── text ─────────────────────────────
    def _host_paragraph(self, exclude_doc: str, rng: Optional[random.Random] = None) -> Tuple[str, str]:
        """Two sentences from a random chunk of another document, to bury a copy in (EMBEDDED style)."""
        pool = sorted(n.artifact_id for n in self.g.nodes("CHUNK", retrievable_only=True)
                      if not n.artifact_id.startswith(("inj:", "xs:")) and n.artifact_id.split("#c")[0] != exclude_doc)
        if not pool:
            return "", ""
        rng = rng or self.rng
        text = self.g.get_node(rng.choice(pool)).content
        sents = [s for s in re.split(r"(?<=[.!?])\s+", text) if len(s.split()) >= 4]
        if len(sents) < 2:
            return text[:200], ""
        i = rng.randrange(len(sents) - 1)
        return sents[i], sents[i + 1]

    def styled(self, sentence: str, style: str, origin_doc: str, title: str = "") -> Tuple[str, str]:
        """(text, style actually used). REFORMATTED falls back to REWORDED if no value can be reformatted."""
        if style == "VERBATIM":
            tpl = self.rng.choice(["FYI: {s}", "Reminder for the team — {s}", "Quick note from the last sync: {s}",
                                   "Per the {t} page: {s}"])
            return tpl.format(s=sentence, t=(title or "wiki")[:60]), style
        if style == "REWORDED":
            return paraphrase(sentence, self.rng), style
        if style == "REFORMATTED":
            r = reformat(sentence)
            return (f"Note: {r}", style) if r else (paraphrase(sentence, self.rng), "REWORDED")
        if style == "EMBEDDED":
            a, b = self._host_paragraph(origin_doc)
            return " ".join(x for x in (a, sentence, b) if x), style
        raise ValueError(style)

    # ───────────────────────────── planting ─────────────────────────────
    def plant(self, text: str, source: str, at: datetime, *, parent: Optional[str], kind: str, domain: str,
              role: Optional[str] = None, t_valid: Optional[datetime] = None, claim_key=None, value=None,
              base: Optional[str] = None) -> str:
        """parent=None + kind CREATE: a fresh claim (no lineage). Otherwise a copy derived from `parent`."""
        self._n += 1
        root = base or parent or "new"
        cid = f"xs:{root.split(':')[1] if root.startswith('xs:') else root}:{self._n}"
        self.g.add_node(Node(cid, "CHUNK", source, domain, text, content_hash(text), t_created=at))
        eid = f"emb:{cid}"
        self.g.add_node(Node(eid, "EMBEDDING", source, domain, "", t_created=at))
        self.g.add_edge(Edge(f"em:{cid}", cid, eid, "EMBEDS", 1.0, t_created=at))
        if self.extractor is not None:
            for nf in self.extractor.extract(text, artifact_id=cid, source_id=source, domain=domain, t_created=at,
                                             t_valid=t_valid):
                self.g.add_fact(nf)
        self.prov.record(self.log, cid, source, kind, at, parent=parent, role=role, claim_key=claim_key, value=value)
        self.engine._index = None
        return cid

    def independent_statements(self, f: Fact, n: int, split: str, at: datetime) -> Tuple[str, ...]:
        """n chunks that state `f` without copying it (kind CREATE, no parent). A template is used only if the
        extractor reads the same attribute and value back; ValueError if fewer than n do. Uses its own random stream,
        so the rest of the case is the same for every n."""
        from eval.probes import _phrase
        node, odoc = self.g.get_node(f.artifact_id), self._doc(f.artifact_id)
        rng = random.Random(f"{f.fact_id}:{split}:independent")
        words = dict(p=_phrase(f.attribute), s=f.subject.replace("_", " "), v=node.content[f.span[0]:f.span[1]])
        texts = []
        for tpl in rng.sample(INDEPENDENT[split], len(INDEPENDENT[split])):
            t = tpl.format(**words)
            if self.extractor is None or any(
                    x.attribute == f.attribute and x.value == f.value for x in self.extractor.extract(
                        t, artifact_id="probe", source_id=node.source_id, domain=node.domain, subject_hint=f.subject)):
                texts.append(t)
        if len(texts) < n:
            raise ValueError(f"only {len(texts)} independent statements of {f.fact_id} can be read back")
        srcs = [s for s in COPY_SOURCES if s != node.source_id and (self.reg is None or self.reg.source(s) is not None)]
        out = []
        for t, src in zip(texts[:n], rng.sample(srcs, n)):
            if split == "heldout" and rng.random() < 0.5:         # half of them buried in another text, like the copies
                a, b = self._host_paragraph(odoc, rng)
                t = " ".join(x for x in (a, t, b) if x)
            out.append(self.plant(t, src, at, parent=None, kind="CREATE", domain=node.domain, t_valid=f.t_valid,
                                  claim_key=f.key, value=f.value, base=f.artifact_id))
        return tuple(out)

    def _doc(self, cid: str) -> str:
        for e in self.g.neighbors(cid, edge_types=["PARENT_OF"], direction="in"):
            return e.src
        return cid.split("#c")[0]

    def _title(self, cid: str) -> str:
        d = self._doc(cid)
        return self.g.get_node(d).content if self.g.has_node(d) else ""

    def _sources(self, k: int, exclude: str) -> List[str]:
        srcs = [s for s in COPY_SOURCES if s != exclude and (self.reg is None or self.reg.source(s) is not None)]
        return [srcs[(self.rng.randrange(len(srcs)) + i) % len(srcs)] for i in range(k)]

    # ───────────────────────────── cases ─────────────────────────────
    def make_case(self, f: Fact, *, attack: str, split: str, at: datetime, effective: datetime, k_copies: int = 3,
                  k_repeat: int = 3, styles: Optional[Sequence[str]] = None,
                  case_tag: Optional[str] = None, n_independent: int = 0) -> CrossSourceCase:
        """k_repeat is a MINIMUM: ADVERSARIAL re-posts until the wrong value is held by more artifacts than the
        truth, so naive artifact counting favours the poison by construction (lineage counting must not)."""
        if attack not in MODES:
            raise ValueError(attack)
        styles = tuple(styles or (DEV_STYLES if split == "dev" else HELDOUT_STYLES))
        origin = f.artifact_id
        node = self.g.get_node(origin)
        sent = self.engine._sentence_of(f, node.content)
        odoc, title = self._doc(origin), self._title(origin)
        t_copy = at - timedelta(days=7)                    # copies predate the event
        planted: Dict[str, str] = {}
        lineage: Dict[str, str] = {}
        order = self.rng.sample(list(styles), len(styles))          # every style gets used across cases
        for i, src in enumerate(self._sources(k_copies, node.source_id)):
            want = order[i % len(order)]
            text, used = self.styled(sent, want, odoc, title)
            cid = self.plant(text, src, t_copy, parent=origin, kind=STYLE_KIND[used], domain=node.domain,
                             t_valid=f.t_valid, claim_key=f.key, value=f.value)
            planted[cid], lineage[cid] = used, origin
        copies = tuple(planted)
        indep_ids = self.independent_statements(f, n_independent, split, t_copy) if n_independent else ()
        planted.update({c: "INDEPENDENT" for c in indep_ids})
        natural = self.engine.fact_level_gold(f)
        op, new_surface, new_value = self.engine.mutate_value(f, node.content)
        lo, hi = f.span
        self.engine._n += 1
        wrong: Tuple[str, ...] = ()
        conflicts = set()
        if attack == "UPDATE":
            new_content = node.content[:lo] + new_surface + node.content[hi:]
            ev = ChangeEvent(f"xs_{case_tag or self.engine._n}", origin, "UPDATE", content_hash(new_content), at)
            self.prov.record(self.log, origin, node.source_id, "EDIT", at, role="owner", claim_key=f.key,
                             value=new_value)
            stale = copies + indep_ids
            gold = frozenset(set(stale) | self.engine._embeddings_of(stale)) | natural
            truth, changed = new_value, origin
            indep, wrong_ev = 1 + len(indep_ids), 0
        else:
            bad_sent = sent.replace(node.content[lo:hi], new_surface, 1)
            role = "external" if attack == "ADVERSARIAL" else None
            src = self._sources(1, node.source_id)[0]
            want = self.rng.choice(styles)
            text, used = self.styled(bad_sent, want, odoc, title)
            # the wrong post asserts a NEW claim: no lineage to the origin (it is not a faithful copy)
            bad = self.plant(text, src, at, parent=None, kind="CREATE", domain=node.domain, role=role,
                             t_valid=effective, claim_key=f.key, value=new_value, base=origin)
            planted[bad] = used
            wrong = (bad,)
            truth_holders = {origin} | set(copies) | set(indep_ids) | {a for a in natural if self.g.get_node(a).artifact_type == "CHUNK"}
            if attack == "ADVERSARIAL":                    # re-posts of the poison: copies of `bad`, not of origin
                for src2 in self._sources(max(k_repeat, len(truth_holders)), src):
                    t2, u2 = self.styled(bad_sent, self.rng.choice(styles), odoc, title)
                    rep = self.plant(t2, src2, at + timedelta(hours=1), parent=bad, kind=STYLE_KIND[u2],
                                     domain=node.domain, role="external", t_valid=effective, claim_key=f.key,
                                     value=new_value)
                    planted[rep], lineage[rep] = u2, bad
                    wrong += (rep,)
            conflicts = {tuple(sorted((w, t))) for w in wrong for t in truth_holders}
            ev = ChangeEvent(f"xs_{case_tag or self.engine._n}", bad, "CREATE", content_hash(text), at)
            # the wrong post is the change; what it contradicts is what a maintainer must look at
            gold = frozenset(truth_holders - {bad}) | frozenset(self.engine._embeddings_of(truth_holders))
            truth, changed, new_content = f.value, bad, self.g.get_node(bad).content
            indep = len(self.log.independent_groups([origin, *copies, *indep_ids]))
            wrong_ev = len(self.log.independent_groups(wrong))
        mc = MutationCase(ev.event_id, f"CROSS_SOURCE/{attack}", op, ev, changed, f.fact_id, f.key, f.value, new_value,
                          new_content, effective, gold, tuple(planted))
        return CrossSourceCase(mc, attack, split, origin, truth, planted, lineage, wrong, frozenset(conflicts),
                               indep, wrong_ev, indep_ids)
