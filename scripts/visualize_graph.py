"""
Visualise the constructed bi-temporal graph.

The full graph (~45k nodes at 5k documents) is too large to view at once, so this draws SLICES as interactive
HTML (open in a browser: drag, zoom, hover for content, toggle edge types) and can export GraphML for Gephi /
Cytoscape.

    python -m scripts.visualize_graph --demo                                   # the $500 -> $750 demo, before + after
    python -m scripts.visualize_graph --cache-from data/erb --conflict-cluster 0   # largest conflict cluster
    python -m scripts.visualize_graph --cache-from data/erb --around dsid_XXXX#c0 --hops 2
    python -m scripts.visualize_graph --cache-from data/erb --document dsid_XXXX
    python -m scripts.visualize_graph --cache-from data/erb --graphml          # whole graph -> Gephi (no facts)

Nodes: DOCUMENT, CHUNK, EMBEDDING, GENERATED and FACT (facts drawn as small nodes on the chunk that states them).
Edges: PARENT_OF, EMBEDS, DUPLICATES, CITES, DERIVED_FROM, ASSERTS (chunk -> fact), CONTRADICTS (detected conflict,
red). Non-retrievable (suppressed) nodes and invalidated facts are drawn faded.
"""
from __future__ import annotations

import argparse
import json
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

D3 = "https://cdnjs.cloudflare.com/ajax/libs/d3/7.8.5/d3.min.js"


def build_view(g, seeds: Iterable[str], *, hops: int = 1, max_nodes: int = 300, include_facts: bool = True,
               conflicts: Sequence = (), include_embeddings: bool = False, history: bool = False) -> Dict[str, list]:
    """Undirected BFS from `seeds` over graph edges, plus the seeds' facts and CONTRADICTS links."""
    adj: Dict[str, List[Tuple[str, object]]] = {}
    for e in g.edges():
        adj.setdefault(e.src, []).append((e.dst, e))
        adj.setdefault(e.dst, []).append((e.src, e))
    keep, edges = set(), {}
    q = deque((s, 0) for s in seeds if g.has_node(s))
    while q and len(keep) < max_nodes:
        n, d = q.popleft()
        if n in keep:
            continue
        if not include_embeddings and g.get_node(n).artifact_type == "EMBEDDING" and n not in set(seeds):
            continue
        keep.add(n)
        if d < hops:
            for m, e in adj.get(n, []):
                if m not in keep:
                    q.append((m, d + 1))
    for n in keep:
        for m, e in adj.get(n, []):
            if m in keep:
                edges[e.edge_id] = e
    nodes = []
    for n in sorted(keep):
        node = g.get_node(n)
        nodes.append({"id": n, "type": node.artifact_type, "source": node.source_id, "domain": node.domain,
                      "label": _label(node), "text": (node.content or "")[:400], "retrievable": node.retrievable})
    links = [{"source": e.src, "target": e.dst, "type": e.edge_type, "weight": round(e.weight, 3)} for e in edges.values()]
    fact_ids = set()
    if include_facts:
        for n in sorted(keep):
            facts = g.facts_for(n) if not history else [f for f in g.all_facts(include_invalid=True) if f.artifact_id == n]
            for f in facts:
                fid = f"fact:{f.fact_id}"
                fact_ids.add(f.fact_id)
                nodes.append({"id": fid, "type": "FACT", "source": f.source_id, "domain": f.domain,
                              "label": f"{f.attribute} = {f.value}",
                              "text": f"{f.subject} | {f.attribute} = {f.value}"
                                      + (f"  (invalid since {f.t_invalid:%Y-%m-%d})" if f.t_invalid else ""),
                              "retrievable": f.t_invalid is None})
                links.append({"source": n, "target": fid, "type": "ASSERTS", "weight": 1.0})
    for c in conflicts:
        if c.fact_a in fact_ids and c.fact_b in fact_ids:
            links.append({"source": f"fact:{c.fact_a}", "target": f"fact:{c.fact_b}", "type": "CONTRADICTS",
                          "weight": round(c.score, 3), "kind": c.kind})
        elif c.artifact_a in keep and c.artifact_b in keep:
            links.append({"source": c.artifact_a, "target": c.artifact_b, "type": "CONTRADICTS",
                          "weight": round(c.score, 3), "kind": c.kind})
    return {"nodes": nodes, "links": links}


def _label(node) -> str:
    if node.artifact_type == "DOCUMENT":
        return (node.content or node.artifact_id)[:40]
    return node.artifact_id.split("#")[-1] if "#" in node.artifact_id else node.artifact_id[:24]


HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root{--bg:#fff;--fg:#1f1f1f;--muted:#6b6b6b;--line:#d9d9d9;--panel:#f6f6f4}
@media (prefers-color-scheme: dark){:root{--bg:#161616;--fg:#ececec;--muted:#a0a0a0;--line:#3a3a3a;--panel:#202020}}
html,body{margin:0;height:100%;background:var(--bg);color:var(--fg);font:14px/1.4 system-ui,-apple-system,Segoe UI,sans-serif}
#bar{position:fixed;top:0;left:0;right:0;padding:10px 14px;background:var(--panel);border-bottom:1px solid var(--line);
display:flex;flex-wrap:wrap;gap:12px;align-items:center;z-index:2}
#bar h1{font-size:15px;margin:0 10px 0 0;font-weight:600}
#bar label{font-size:12px;color:var(--muted);display:flex;gap:4px;align-items:center}
#bar input[type=text]{padding:4px 6px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--fg)}
#tip{position:fixed;pointer-events:none;max-width:420px;padding:8px 10px;background:var(--panel);border:1px solid var(--line);
border-radius:8px;font-size:12px;display:none;z-index:3;white-space:pre-wrap}
svg{width:100%;height:100%}
.key{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:3px}
</style></head><body>
<div id="bar"><h1>__TITLE__</h1><span id="legend"></span>
<label>find <input id="q" type="text" placeholder="id or text"></label><span id="edges"></span>
<span style="font-size:12px;color:var(--muted)">__SUBTITLE__</span></div>
<div id="tip"></div><svg id="g"></svg>
<script src="__D3__"></script>
<script>
const data = __DATA__;
const NC = {DOCUMENT:"#534AB7", CHUNK:"#0F6E56", GENERATED:"#BA7517", EMBEDDING:"#888780", FACT:"#185FA5"};
const EC = {PARENT_OF:"#b4b2a9", EMBEDS:"#d3d1c7", DUPLICATES:"#1D9E75", CITES:"#7F77DD", DERIVED_FROM:"#EF9F27",
            ASSERTS:"#85B7EB", CONTRADICTS:"#E24B4A", SUPERSEDES:"#D85A30"};
const R = {DOCUMENT:11, CHUNK:7, GENERATED:8, EMBEDDING:4, FACT:4};
document.getElementById("legend").innerHTML = Object.entries(NC).map(([k,v]) =>
  `<span style="font-size:12px;margin-right:8px"><span class="key" style="background:${v}"></span>${k}</span>`).join("");
const types = [...new Set(data.links.map(l => l.type))];
const on = Object.fromEntries(types.map(t => [t, true]));
document.getElementById("edges").innerHTML = types.map(t =>
  `<label><input type="checkbox" data-t="${t}" checked><span style="color:${EC[t]||'#999'}">${t}</span></label>`).join("");
const svg = d3.select("#g"), W = innerWidth, H = innerHeight, root = svg.append("g");
svg.call(d3.zoom().scaleExtent([0.1, 8]).on("zoom", e => root.attr("transform", e.transform)));
const sim = d3.forceSimulation(data.nodes)
  .force("link", d3.forceLink(data.links).id(d => d.id).distance(l => l.type === "ASSERTS" ? 18 : l.type === "CONTRADICTS" ? 60 : 45))
  .force("charge", d3.forceManyBody().strength(d => d.type === "FACT" ? -30 : -140))
  .force("center", d3.forceCenter(W / 2, H / 2 + 30)).force("collide", d3.forceCollide(d => (R[d.type] || 6) + 2));
const link = root.append("g").selectAll("line").data(data.links).join("line")
  .attr("stroke", l => EC[l.type] || "#999").attr("stroke-width", l => l.type === "CONTRADICTS" ? 2.5 : 1.2)
  .attr("stroke-dasharray", l => l.type === "CONTRADICTS" ? "5,3" : null).attr("opacity", 0.85);
const node = root.append("g").selectAll("circle").data(data.nodes).join("circle")
  .attr("r", d => R[d.type] || 6).attr("fill", d => NC[d.type] || "#999")
  .attr("opacity", d => d.retrievable ? 1 : 0.25).attr("stroke", "var(--bg)").attr("stroke-width", 1.2)
  .call(d3.drag().on("start", (e, d) => { if (!e.active) sim.alphaTarget(0.3).restart(); d.fx = d.x; d.fy = d.y; })
                 .on("drag", (e, d) => { d.fx = e.x; d.fy = e.y; })
                 .on("end", (e, d) => { if (!e.active) sim.alphaTarget(0); d.fx = null; d.fy = null; }));
const label = root.append("g").selectAll("text").data(data.nodes.filter(d => d.type !== "EMBEDDING")).join("text")
  .text(d => d.label).attr("font-size", d => d.type === "FACT" ? 9 : 10).attr("fill", "var(--muted)").attr("dx", 9).attr("dy", 3);
const tip = document.getElementById("tip");
node.on("mousemove", (e, d) => { tip.style.display = "block"; tip.style.left = (e.clientX + 12) + "px"; tip.style.top = (e.clientY + 12) + "px";
  tip.textContent = `${d.type}  ${d.id}\\nsource: ${d.source || "-"}   domain: ${d.domain || "-"}` +
    (d.retrievable ? "" : "\\n(NOT retrievable / invalidated)") + (d.text ? `\\n\\n${d.text}` : ""); })
  .on("mouseleave", () => tip.style.display = "none");
sim.on("tick", () => {
  link.attr("x1", l => l.source.x).attr("y1", l => l.source.y).attr("x2", l => l.target.x).attr("y2", l => l.target.y);
  node.attr("cx", d => d.x).attr("cy", d => d.y); label.attr("x", d => d.x).attr("y", d => d.y); });
document.querySelectorAll("#edges input").forEach(cb => cb.addEventListener("change", () => {
  on[cb.dataset.t] = cb.checked; link.attr("display", l => on[l.type] ? null : "none"); }));
document.getElementById("q").addEventListener("input", e => { const q = e.target.value.toLowerCase();
  node.attr("stroke", d => q && (d.id.toLowerCase().includes(q) || (d.text || "").toLowerCase().includes(q)) ? "#E24B4A" : "var(--bg)")
      .attr("stroke-width", d => q && (d.id.toLowerCase().includes(q) || (d.text || "").toLowerCase().includes(q)) ? 3 : 1.2); });
</script></body></html>"""


def write_html(view: Dict[str, list], path: Path, title: str, subtitle: str = "") -> Path:
    html = (HTML.replace("__TITLE__", title).replace("__SUBTITLE__", subtitle).replace("__D3__", D3)
            .replace("__DATA__", json.dumps(view)))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html)
    return path


def write_graphml(g, path: Path) -> Path:
    """Whole graph (no facts) with string attributes, for Gephi / Cytoscape."""
    import networkx as nx
    h = nx.MultiDiGraph()
    for n in g.nodes():
        h.add_node(n.artifact_id, type=n.artifact_type, source=n.source_id or "", domain=n.domain or "",
                   retrievable=str(n.retrievable), n_facts=len(g.facts_for(n.artifact_id)))
    for e in g.edges():
        h.add_edge(e.src, e.dst, key=e.edge_id, type=e.edge_type, weight=float(e.weight))
    path.parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(h, path)
    return path


def _demo(out: Path) -> List[Path]:
    from demo import scenario as S
    from p1_data.executor import Executor
    from p1_data.memory import EpisodicLog
    from p1_data.source_registry import Registry
    from p3_optimization.pipeline import MaintenancePipeline
    g = S.build_graph()
    pipe = MaintenancePipeline(g, Registry.load(), log=EpisodicLog())
    pipe.extract_all(S.t_valid_map())
    seeds = [n.artifact_id for n in g.nodes() if n.artifact_type in ("CHUNK", "GENERATED", "DOCUMENT")]
    before = build_view(g, seeds, hops=1, conflicts=pipe.audit(S.NOW, S.RETRIEVAL_LOG).conflicts)
    p1 = write_html(before, out / "demo_before.html", "Demo graph — before the change",
                    "red dashed = detected conflict · faded = suppressed / invalidated")
    out_c = pipe.handle_change(S.CHANGE, S.NEW_POLICY_TEXT, S.CHANGE_EFFECTIVE, S.NOW, S.RETRIEVAL_LOG)
    Executor(g, pipe.log, extractor=pipe.extractor).apply(S.CHANGE.event_id, out_c.plans, S.NOW, out_c.new_values)
    after = build_view(g, seeds, hops=1, conflicts=pipe.audit(S.NOW, S.RETRIEVAL_LOG).conflicts, history=True)
    p2 = write_html(after, out / "demo_after.html", "Demo graph — after the $500 → $750 change and maintenance",
                    "faded facts = invalidated (history kept) · faded nodes = suppressed")
    return [p1, p2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--cache-from", default=None)
    ap.add_argument("--out", default="data/graph_viz")
    ap.add_argument("--around", default=None, help="chunk / document id to centre an ego graph on")
    ap.add_argument("--document", default=None, help="a document and its chunks")
    ap.add_argument("--conflict-cluster", type=int, default=None, help="index of a conflict cluster (0 = largest)")
    ap.add_argument("--hops", type=int, default=2)
    ap.add_argument("--max-nodes", type=int, default=300)
    ap.add_argument("--embeddings", action="store_true", help="also draw EMBEDDING nodes")
    ap.add_argument("--graphml", action="store_true", help="export the whole graph (no facts) as GraphML")
    a = ap.parse_args()
    out = Path(a.out)
    written = []
    if a.demo:
        written += _demo(out)
    if a.cache_from:
        from p1_data.loaders.enterprise_rag_bench import load_documents_jsonl, load_questions_jsonl
        from eval.erb_setup import build, conflict_clusters, typed_only_audit
        src = Path(a.cache_from)
        s = build(load_documents_jsonl(src / "subset_docs.jsonl"), load_questions_jsonl(src / "questions.jsonl"),
                  ingest_time=datetime(2026, 1, 1))
        g = s.graph
        conflicts = typed_only_audit(s, datetime(2026, 1, 1)).conflicts
        if a.graphml:
            written.append(write_graphml(g, out / "graph.graphml"))
        if a.conflict_cluster is not None:
            clusters = sorted(conflict_clusters(conflicts), key=len, reverse=True)
            if not clusters:
                raise SystemExit("no conflicts in this subset")
            cl = clusters[min(a.conflict_cluster, len(clusters) - 1)]
            seeds = sorted({c.artifact_a for c in cl} | {c.artifact_b for c in cl})
            view = build_view(g, seeds, hops=1, max_nodes=a.max_nodes, conflicts=cl, include_embeddings=a.embeddings)
            written.append(write_html(view, out / f"conflict_cluster_{a.conflict_cluster}.html",
                                      f"Conflict cluster {a.conflict_cluster} ({len(cl)} conflicting pairs)",
                                      "red dashed = conflicting facts"))
        if a.around:
            view = build_view(g, [a.around], hops=a.hops, max_nodes=a.max_nodes, conflicts=conflicts,
                              include_embeddings=a.embeddings)
            written.append(write_html(view, out / f"around_{a.around.replace('#', '_')}.html",
                                      f"Around {a.around} ({a.hops} hops)"))
        if a.document:
            chunks = [e.dst for e in g.edges("PARENT_OF") if e.src == a.document]
            view = build_view(g, [a.document] + chunks, hops=1, max_nodes=a.max_nodes, conflicts=conflicts,
                              include_embeddings=a.embeddings)
            written.append(write_html(view, out / f"document_{a.document}.html", f"Document {a.document}"))
    if not written:
        raise SystemExit("nothing to draw: pass --demo, or --cache-from with --conflict-cluster / --around / --document / --graphml")
    for p in written:
        print(f"wrote {p}")
    print("open the .html files in a browser (needs internet once for D3); load .graphml in Gephi or Cytoscape")


if __name__ == "__main__":
    main()
