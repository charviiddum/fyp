"""
Run from your project folder (needs the cached subset from run_erb_audit):

    python -m scripts.run_maintenance_eval --seeds 1                         # quick look (~2-4 min)
    python -m scripts.run_maintenance_eval                                   # 5 seeds, the handoff protocol
    python -m scripts.run_maintenance_eval --embed bge --semantic-links      # embedding links (sentence-transformers)
    python -m scripts.run_maintenance_eval --efficacy-in data/erb_eval/efficacy.json   # use calibrated efficacy

Outputs in --out (default data/erb_eval/):
    records.csv    one row per (case, strategy): label, CRAG, cost, exposed, actions, solver status
    summary.json   per mode: per-strategy rates + CRAG CI (all / exposed), PAIRED tests vs M6, action totals
    pareto.csv     (strategy or M6@tau) -> mean cost, mean CRAG  (handoff E2 headline figure)
    efficacy.json  calibrated efficacy from single-action interventions on exposed cases
    pareto.png     if matplotlib is installed
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from p1_data.loaders.enterprise_rag_bench import load_documents_jsonl, load_questions_jsonl
from p2_estimation.erb_lexicon import erb_extractor
from p3_optimization.conflict_graph import calibrate_efficacy, efficacy_table_from
from serving.bm25 import BM25
from serving.readers import ExtractiveReader, OllamaReader
from eval.erb_setup import build
from eval.maintenance_eval import STRATEGIES, paired_vs, run, summarise

INGEST_TIME = datetime(2026, 1, 1)
CHANGE_TIME = datetime(2026, 3, 1)


def load_efficacy(path: Path):
    raw = json.loads(Path(path).read_text())
    return efficacy_table_from({tuple(k.split("|")): v for k, v in raw.items()})


def _case_seconds(records):
    """Wall time per case = time stamped on its LAST strategy record (all strategies done)."""
    out = {}
    for r in records:
        out[r.case_id] = max(out.get(r.case_id, 0.0), r.case_seconds)
    return out


def action_totals(records):
    tot = defaultdict(Counter)
    for r in records:
        if r.actions and r.actions not in ("all cost",):
            for part in r.actions.split(","):
                k, v = part.split(":")
                tot[r.strategy][k] += int(v)
    return {s: dict(c) for s, c in tot.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-from", default="data/erb")
    ap.add_argument("--out", default="data/erb_eval")
    ap.add_argument("--cases", type=int, default=30, help="mutation cases per mode per seed")
    ap.add_argument("--modes", default="FACT_LEVEL,INJECTED", help="any of FACT_LEVEL, INJECTED, ADVERSARIAL (peer poison), ADVERSARIAL_LOW")
    ap.add_argument("--seeds", type=int, default=5, help="handoff §11.3: 5 seeds")
    ap.add_argument("--seed-start", type=int, default=11,
                    help="first seed. With --efficacy-in, use seeds disjoint from the calibration run (e.g. 21)")
    ap.add_argument("--quality-scope", choices=("conflicts", "domain"), default="conflicts")
    ap.add_argument("--time-limit", type=float, default=3.0, help="solver seconds per solve")
    ap.add_argument("--retriever", choices=("bm25", "dense"), default="bm25")
    ap.add_argument("--embed", choices=("none", "hashing", "bge"), default="none",
                    help="embeddings for semantic links / semantic estimator / M4 / dense retrieval")
    ap.add_argument("--embed-model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--semantic-links", action="store_true", help="add DUPLICATES edges from embeddings")
    ap.add_argument("--semantic-threshold", type=float, default=0.90)
    ap.add_argument("--reader", choices=("extractive", "ollama"), default="extractive")
    ap.add_argument("--ollama-model", default="qwen2.5:3b-instruct")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--batch-period", type=int, default=24, help="M2: changes between full reindexes")
    ap.add_argument("--max-source-tier", type=int, default=2)
    ap.add_argument("--exposure-prior", type=float, default=0.1)
    ap.add_argument("--tau-sweep", default="", help='e.g. "0.5,0.6,0.7,0.8,0.9,0.95" (off by default)')
    ap.add_argument("--trust-sweep", default="", help='gate thresholds, e.g. "0.0,0.3,0.45,0.6,0.75,0.9"')
    ap.add_argument("--trust-resolution-sweep", default="",
                    help='trust-gated resolution thresholds, e.g. "0.30,0.33,0.345,0.36,0.40" (step 5d)')
    ap.add_argument("--no-ablation", action="store_true")
    ap.add_argument("--ablations", default="",
                    help='"all" or comma list of: strict, uniform_rel, plain_crh, no_memory, no_closure, no_gamma, '
                         'est_trace, est_ppr, est_bm25, est_semantic')
    ap.add_argument("--no-efficacy-probes", action="store_true")
    ap.add_argument("--efficacy-in", default=None, help="efficacy.json from a previous run (calibration split!)")
    ap.add_argument("--procedural", default=None,
                    help="procedural store from scripts.run_calibration (fitted weights, trust beta, efficacy)")
    ap.add_argument("--thresholds", default=None,
                    help="threshold file (default config/thresholds.yaml = Phase 1 values; held-out runs: "
                         "data/calibrated_thresholds.yaml from scripts.calibrate_thresholds)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override one threshold")
    a = ap.parse_args()
    from p1_data.thresholds import from_args
    th = from_args(a.thresholds, a.set)

    src, out = Path(a.cache_from), Path(a.out)
    if not (src / "subset_docs.jsonl").exists():
        raise SystemExit(f"No cached subset in {src}/ — run `python -m scripts.run_erb_audit --n-docs 5000` first.")
    if a.retriever == "dense" and a.embed == "none":
        raise SystemExit("--retriever dense needs --embed bge (or hashing for a smoke test)")
    if a.semantic_links and a.embed == "none":
        raise SystemExit("--semantic-links needs --embed bge (or hashing for a smoke test)")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    docs, questions = load_documents_jsonl(src / "subset_docs.jsonl"), load_questions_jsonl(src / "questions.jsonl")
    embedder = None
    if a.embed == "bge":
        from serving.dense import STEmbedder
        embedder = STEmbedder(a.embed_model)
    elif a.embed == "hashing":
        from serving.dense import HashEmbedder
        embedder = HashEmbedder()
    print(f"loaded {len(docs)} docs; building graph + facts (embed={a.embed}, semantic_links={a.semantic_links}) …")
    s = build(docs, questions, ingest_time=INGEST_TIME, embedder=embedder, semantic_links=a.semantic_links,
              semantic_threshold=a.semantic_threshold, cache_dir=out,
              thresholds=th if (a.thresholds or a.set) else None)
    print(f"[{time.time() - t0:5.1f}s] links: MinHash {s.edge_stats.duplicates}, semantic {s.edge_stats.semantic_duplicates}, "
          f"cites {s.edge_stats.cites}")
    chunks = {n.artifact_id: n.content for n in s.graph.nodes("CHUNK", retrievable_only=True)}
    if a.semantic_links:
        per_chunk = s.edge_stats.semantic_duplicates / max(1, len(chunks))
        print(f"          semantic links per chunk: {per_chunk:.2f}")
        if per_chunk > 1.0:
            print("  WARNING: more than one semantic 'duplicate' per chunk is implausible for this corpus — the "
                  f"threshold {a.semantic_threshold} is probably too low and links are mostly false. Re-run with a "
                  "higher --semantic-threshold (e.g. 0.93-0.96) before trusting the results.")
    index = s.dense if a.retriever == "dense" else BM25(chunks)
    extractive = ExtractiveReader(lambda: erb_extractor(s.whitelist))
    reader = OllamaReader(a.ollama_model, extractive=extractive) if a.reader == "ollama" else extractive
    eff_table = load_efficacy(Path(a.efficacy_in)) if a.efficacy_in else None
    procedural = None
    if a.procedural:
        from p1_data.procedural import ProceduralStore
        procedural = ProceduralStore(a.procedural)
        v = procedural.latest()
        if v is None:
            raise SystemExit(f"{a.procedural} has no fitted version — run `python -m scripts.run_calibration` first")
        print(f"procedural store v{v['version']} ({v['created_at']}): priority {v['priority_weights']}, "
              f"fitted on {v['provenance'].get('calibration_seeds')}")
    taus = [float(x) for x in a.tau_sweep.split(",") if x.strip()]
    thetas = [float(x) for x in a.trust_sweep.split(",") if x.strip()]
    tr_thetas = [float(x) for x in a.trust_resolution_sweep.split(",") if x.strip()]
    from eval.maintenance_eval import ABLATIONS
    abl = list(ABLATIONS) if a.ablations.strip() == "all" else [x.strip() for x in a.ablations.split(",") if x.strip()]
    memory_stats = defaultdict(list)

    records, obs = [], []
    for mode in [m.strip() for m in a.modes.split(",") if m.strip()]:
        for seed in range(a.seed_start, a.seed_start + a.seeds):
            print(f"[{time.time() - t0:5.1f}s] {mode} seed={seed}: {a.cases} cases")
            t_mode = time.time()

            def prog(i, n, t_mode=t_mode):
                per = (time.time() - t_mode) / i if i else 0.0
                eta = f", ~{per:.0f}s/case, ETA {per * (n - i) / 60:.0f} min" if i else ""
                print(f"    case {i + 1}/{n}{eta}      ", end="\r", flush=True)
            got = run(s, index, n_cases=a.cases, mode=mode, at=CHANGE_TIME, seed=seed, k=a.k, reader=reader,
                           max_source_tier=a.max_source_tier, exposure_prior=a.exposure_prior,
                           ablation=not a.no_ablation, tau_sweep=taus, trust_sweep=thetas, efficacy_table=eff_table,
                           efficacy_obs=None if a.no_efficacy_probes else obs, progress=prog,
                           quality_scope=a.quality_scope, ablations=abl, batch_period=a.batch_period,
                           procedural=procedural, trust_resolution_sweep=tr_thetas)
            print()
            memory_stats[mode].append(getattr(run, "last_memory_stats", {}))
            if getattr(run, "last_skipped", None):
                print(f"  note: {len(run.last_skipped)} {mode} case(s) skipped (planted copy not extractable)")
            if not got:
                print(f"  WARNING: {mode} seed={seed} produced 0 cases — no eligible facts for this mode on this "
                      f"corpus. The mode is missing from the tables below.")
            records += got

    with (out / "records.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(asdict(records[0]).keys()))
        w.writeheader()
        for r in records:
            w.writerow(asdict(r))
    summary = {"config": vars(a), "links": {"minhash": s.edge_stats.duplicates,
                                            "semantic": s.edge_stats.semantic_duplicates}, "by_mode": {}}
    pareto_rows = []
    for mode in sorted({r.mode for r in records}):
        rs = [r for r in records if r.mode == mode]
        block = summarise(rs)
        summary["by_mode"][mode] = {
            "cases": len({r.case_id for r in rs}), "exposed_cases": len({r.case_id for r in rs if r.exposed}),
            "mean_case_seconds": round(sum(per_case.values()) / max(1, len(per_case)), 2)
            if (per_case := _case_seconds(rs)) else 0.0,
            "m6_solver_status": dict(Counter(r.solve_status for r in rs if r.strategy == "M6")),
            "paired_vs_M6_exposed": paired_vs(rs, "M6", "exposed"), "paired_vs_M6_all": paired_vs(rs, "M6", "all"),
            "action_totals": action_totals(rs), "memory_per_seed": memory_stats.get(mode, []), **block}
        for strat, v in block.get("exposed", {}).items():
            pareto_rows.append({"mode": mode, "strategy": strat, "cost_mean": v["cost_mean"], "crag_exposed": v["crag_mean"],
                                "crag_all": block["all"][strat]["crag_mean"], "stale_rate_exposed": v["stale_rate"],
                                "refused_exposed": v["refused"], "n_exposed": v["n"]})
    if obs:
        eff = calibrate_efficacy(obs)
        (out / "efficacy.json").write_text(json.dumps({f"{k[0]}|{k[1]}": v for k, v in eff.items()}, indent=2))
        summary["efficacy"] = {f"{k[0]}|{k[1]}": v for k, v in eff.items()}
        summary["efficacy_observations"] = len(obs)
    summary["seconds"] = round(time.time() - t0, 1)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    with (out / "pareto.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(pareto_rows[0].keys()))
        w.writeheader()
        w.writerows(pareto_rows)

    for mode, b in summary["by_mode"].items():
        print(f"\n{mode}: {b['cases']} cases, {b['exposed_cases']} exposed; M6 solver {b['m6_solver_status']}; "
              f"{b['mean_case_seconds']}s/case")
        mem = b.get("memory_per_seed", [])
        if mem:
            look = sum(m.get("lookups", 0) for m in mem)
            hits = sum(m.get("hits", 0) for m in mem)
            print(f"  memory: {hits}/{look} precedent hits across seeds "
                  f"({(hits / look if look else 0):.0%}); signatures {[m.get('signatures', 0) for m in mem]}")
        bad = "poison" if mode.startswith("ADVERSARIAL") else "stale"
        # Under attack the poison rarely reaches the top-k, so maintenance can do harm in UNEXPOSED cases
        # (suppressing true documents). Print ALL cases too for adversarial modes.
        subsets = ("exposed", "all") if mode.startswith("ADVERSARIAL") else ("exposed",)
        for subset in subsets:
          print(f"  [{subset:7s}] strategy      correct {bad:>6s} wrong refused  CRAG (95% CI)        cost  ctx-mix  actions")
          for strat, v in b.get(subset, {}).items():
            acts = ",".join(f"{k}:{n}" for k, n in sorted(b["action_totals"].get(strat, {}).items()))
            ci = v["crag_ci95"]
            print(f"            {strat:12s} {v['correct']:6d} {v['stale']:6d} {v['wrong'] + v['mixed']:5d} {v['refused']:7d}"
                  f"  {v['crag_mean']:+.2f} ({ci[0]:+.2f},{ci[1]:+.2f})  {v['cost_mean']:9.2f}  "
                  f"{v.get('ctx_mixed_rate', 0):6.0%}  {acts}")
        for subset in subsets:
            print(f"  paired, {subset} cases: M6 minus X   (mean CRAG diff, 95% CI, p[M6 not better])")
            for strat, v in b[f"paired_vs_M6_{subset}"].items():
                print(f"            vs {strat:12s} {v['mean_diff']:+.2f}  ({v['ci95'][0]:+.2f},{v['ci95'][1]:+.2f})"
                      f"  p={v['p_ref_not_better']:.3f}   n={v['n']}")
    if obs:
        print(f"\nefficacy from {len(obs)} single-action interventions:")
        for k, v in summary["efficacy"].items():
            print(f"   {k:18s} eff={v['eff']:.2f}  95% CI ({v['lo']:.2f},{v['hi']:.2f})  n={int(v['n'])}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(summary["by_mode"]), figsize=(6 * len(summary["by_mode"]), 4.5), squeeze=False)
        for ax, mode in zip(axes[0], summary["by_mode"]):
            pts = [r for r in pareto_rows if r["mode"] == mode]
            for r in pts:
                tau = r["strategy"].startswith("M6@")
                ax.scatter(max(r["cost_mean"], 0.1), r["crag_exposed"], marker="o" if tau else "s",
                           c="#534AB7" if tau else "#888780")
                ax.annotate(r["strategy"], (max(r["cost_mean"], 0.1), r["crag_exposed"]), fontsize=8,
                            xytext=(4, 3), textcoords="offset points")
            ax.set_xscale("log"); ax.set_xlabel("mean maintenance cost (log, cost units)")
            ax.set_ylabel("mean CRAG score, exposed cases"); ax.set_title(mode); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(out / "pareto.png", dpi=150)
        print(f"\nwrote {out / 'pareto.png'}")
    except ImportError:
        pass
    print(f"wrote records.csv, summary.json, pareto.csv{', efficacy.json' if obs else ''} to {out}/  ({summary['seconds']}s)")


if __name__ == "__main__":
    main()
