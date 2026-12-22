# Conflict-Aware, Trust-Constrained Knowledge Maintenance for Enterprise RAG

> **Scope note (from the real-data demo):** on EnterpriseRAG-Bench every naturally occurring copy of a fact sits in the *same document* (partial edits); cross-source copies were evaluated with planted copies only. See `docs/VALIDITY_REVIEW.md` §Y.

Enterprise knowledge is duplicated across wikis, drives, tickets, CRM records, email and chat. When a fact changes in its authoritative source, copies elsewhere keep serving the old value (**propagated staleness**); and copies often disagree before anything changes (**pre-existing inconsistency**). Query-time methods (Corrective RAG, Self-RAG) fix the *answer* and leave the store wrong. This project fixes the **store**: it detects conflicts, estimates which artifacts a change affects, decides which value is right, and chooses the cheapest maintenance action per artifact (update, re-embed, invalidate, retain) under quality and consistency floors, solved as a mixed-integer program.

**Status:** research prototype, final-year CSE project. ~9,700 lines of Python, **220 passing tests**, evaluated on [EnterpriseRAG-Bench](https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench) (511,962 documents; 5k- and 20k-document stratified subsets). Every design decision, defect and correction is documented in [`docs/VALIDITY_REVIEW.md`](docs/VALIDITY_REVIEW.md).

---

## Contents
1. [Headline results](#1-headline-results)
2. [Quick start](#2-quick-start)
3. [Repository layout](#3-repository-layout)
4. [Architecture mapping](#4-architecture-mapping) — every box of the design diagram → module and status
5. [Additions beyond the original design](#5-additions-beyond-the-original-design)
6. [How the system improved, step by step](#6-how-the-system-improved-step-by-step) — real outputs from each iteration
7. [Evaluation methodology](#7-evaluation-methodology)
8. [Limitations and threats to validity](#8-limitations-and-threats-to-validity)
9. [Remaining work](#9-remaining-work)
10. [References](#10-references)

---

## 1. Headline results

All numbers are **paired** comparisons on identical mutation cases (95% bootstrap CI), CRAG scoring (correct +1, refusal 0, stale/wrong −1), BM25 top-5 retrieval, controlled extractive reader. "Exposed" = a stale copy reaches the top-5 without maintenance, i.e. maintenance can matter at all.

| Claim | Result | Evidence |
|---|---|---|
| **Repairing the store beats every alternative after a legitimate change** *(on this corpus: a partial edit inside one document — every FACT_LEVEL copy is a within-document repeat; see VALIDITY_REVIEW §Y)* | M6 − M0 = **+0.77** (0.46, 1.08), p < 0.001; same vs full reindex (M1), EraRAG-style (M4) and threshold (M5); **+0.85** vs query-time filtering (M7) | FACT_LEVEL, seeds 21–22, n = 26 exposed; replicated on seeds 11–15 (+0.73, n = 59) and at 20k documents (+0.70, p = 0.001) |
| **…at a tiny fraction of the cost** | M6 ≈ **2.3** cost units per change vs **24.8** (M4), **11,254** (M1, 5k docs), **45,074** (M1, 20k docs) | Full reindex changed **no** answer: rebuilding an index does not repair content |
| **Stale answers almost eliminated** | stale answers 41/59 → **4/59** (5 seeds); 17/26 → **0/26** (seeds 21–22) | FACT_LEVEL exposed |
| **Store repair and query-time filtering are complementary** | INJECTED: M8 (M6 + M7) − M6 = **+0.52** (0.26, 0.84) | Chat/email copies naming no entity can't be linked at store level; the filter catches them |
| **Learned impact estimation helps only where content carries the signal** | FACT_LEVEL: B9 (estimator scores only) PR-AUC **0.742** vs BM25 0.701, TRACE 0.608; INJECTED: **0.142** vs BM25 0.146 — no gain | Document-level split; two leaks found and removed on the way (`same_key` restates the label; planted copies identifiable by provenance) |
| **Action efficacy is measurable and stable** | UPDATE **0.67–0.88**, INVALIDATE **0.33–0.39** across independent runs | 90–184 single-action interventions per run (priors had assumed 0.90 / 0.60) |
| **Suppression needs its own safety rule** | Under a one-tier-below poisoning attack, authority dominance lifts M6 by **+0.34** (0.23, 0.45); M6 − M0 = **+0.08** (0.03, 0.15), p = 0.001, all 150 cases | Without it, M6 deleted the truth: correct 19 → 7 |
| **Partial edits are repaired, not suppressed (final system M6-TR-ID)** | FACT_LEVEL exposed (fresh seeds 41–45, n = 69): **+0.86 CRAG, 64/69 correct, 0 stale, 0 refused** vs M6 −0.03 and M0 −0.65; paired +0.88 (0.68, 1.10) over M6; 178 rewrites, 0 suppressions | Intra-document edit propagation; attack modes identical to M6-TR; cost 4.7 per change |
| **Peer-authority attacks: mitigated by trust-gated resolution** | Plain M6 − M0 = −0.37 (all 150 cases). **M6-TR (θ = 0.345, fixed in advance, fresh seeds 31–35): +0.14 vs M0 +0.11**; M6-TR − M6 = **+0.39** (0.29, 0.50); poisoned answers 10 (M0) → **5**; FACT_LEVEL gain kept (M6 − M6-TR = +0.06, n.s.) | Tier-based `M6-strict` could only trade one for the other (−1.00 on legitimate updates); trust separates correct from incorrect resolutions (AUC 0.89) |
| **Final system M6-TR-ID vs no maintenance (seeds 41–45)** | legitimate updates **≈ +1.51**, unlinked chat copies **+0.28**, one-tier-below attack **+0.04**, peer attack **−0.08** (recovers 84% of plain M6's loss; across seed sets 83%–100%+) | Peer attack: mitigated to near no-maintenance level, not reliably above it; narrow θ plateau |

### Phase 2 headline results (cross-source maintenance)

Details, commands and caveats: [`docs/PHASE2_REVIEW1.md`](docs/PHASE2_REVIEW1.md) and [`docs/SECOND_CORPUS.md`](docs/SECOND_CORPUS.md). Thresholds are learned on DEV data only (`scripts/calibrate_thresholds.py`). Every number links to its stored run in [`results/`](results/README.md).

| Claim | Result | Evidence |
|---|---|---|
| **Cross-source linking finds the stale copies** | UPDATE candidate-pool recall **0.29 → 0.99** on held-out documents (gain CI 0.62 to 0.77) | Cross-source benchmark, 100 cases per attack per split, seed 11; containment alone fails on embedded copies (0.06). [run](results/2026-12-21/02_cross_source.log) |
| **Lineage stops repost flooding** | naive majority picks the poisoned value **100%** of the time; lineage-aware majority **0%** | ADVERSARIAL cases; lineage is the benchmark's recorded provenance. [run](results/2026-12-21/02_cross_source.log) |
| **Graph structure improves impact ranking** | AP **0.918** (R-SAGE) vs 0.802 (pair-GBM), gain +0.116 (0.093, 0.140); removing all edges costs −0.077 | 288 held-out cases, 3 seeds, paired ablation. [run](results/2026-12-21/03_gnn_eval.log) |
| **A small review budget closes the gap to the oracle** | M6-TR-ID acts on only 19.8% of stale copies alone; with 3 ranked reviews per change CRAG **+0.36** vs oracle +0.375 (paired +0.53, CI 0.33 to 0.72) | Held-out seeds 41–43, 72 exposed cases. [run](results/2026-12-21/05_e2e_maintenance.log) |
| **Graph ranking cuts review effort** | reviews to full repair **4.32** (R-SAGE) vs 6.31 (pair-GBM), 8.31 (edit-focus), 15.69 (TRACE); −2.0 reviews (CI −3.3 to −0.8) | Same run; no answer-quality gain over pair-GBM at B ≤ 2. [run](results/2026-12-21/05_e2e_maintenance.log) |
| **Linking inside the automatic loop repairs most stale copies** | copies acted on **19.8% → 74.8%**, CRAG −0.17 → **+0.32** (paired +0.49, CI 0.30 to 0.67) with no reviewer, no added false actions; oracle +0.375 | Same 72 exposed cases. R-SAGE is not measurably better than a BM25 gate on answers; off by default. [run](results/2026-12-22/01_linked_loop.log) |
| **Copies can be counted once without recorded lineage** | re-posted wrong value ahead in **83% to 88%** of attacks by plain counting, **0.4% to 1.0%** with the claim ledger. A wrong edit to the most trusted page reaches 72.2% → **10.7%** of the copies if one independent source contradicts it, but 72.8% → 72.4% if only copies do | Held-out seeds 41–43. Independent sources are planted; the corpus has none of its own. Real updates are held in the same way. Off by default. [run](results/2026-12-22/02_claim_ledger.log) |
| **Final system replicates with learned thresholds** | trust gate learned at θ = 0.345; M6-TR-ID FACT_LEVEL **+0.79** (0.61, 0.93) | Held-out seeds 21–25. [run](results/2026-12-21/04_calibrate_link_maintenance.log) |
| **Result replicates on real company text** | WixQA FACT_LEVEL M6 − M0 **+0.88** (0.71, 1.05), n = 84; INJECTED **+0.26** (0.13, 0.41), n = 69 | Wix Help Center articles, seeds 11–15. [run](results/2026-12-21/06_wixqa.log) |
| **Entity resolution: validated on real mentions, small effect** | precision **0.67** (6/9 merges, Wilson 0.35 to 0.88) at the learned threshold 0.4, up from 0.088 before the fixes; 5/5 at 0.5; only 9 merges in 5,003 docs | Labels made by an LLM (Claude), disclosed. [run](results/2026-12-21/09_link_eval_er_hard_positives.log), [scores](results/2026-12-21/10_er_precision_v2.json) |

---

## 2. Quick start

```bash
git clone https://github.com/charviiddum/fyp.git && cd fyp
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt

python -m unittest discover -s tests -t .      # 220 tests, ~16 s
python -m demo.run_demo                          # hand-built $500 -> $750 walkthrough (illustration; no download needed)
```

**On EnterpriseRAG-Bench** (first run downloads ~1.4 GB from Hugging Face):

```bash
python -m scripts.inspect_erb                                   # verify schema assumptions
python -m scripts.run_erb_audit --n-docs 5000                   # subset + cache + consistency audit
python -m scripts.run_erb_audit --from-cache --cache-from data/erb --e1-cases 200 --out data/erb_e1          # E1 (unsupervised)
python -m scripts.run_erb_audit --from-cache --cache-from data/erb --e1-train 300 --e1-test 150 --out data/erb_e1s  # E1 + B9
python -m scripts.run_maintenance_eval --seeds 5                # E2/E6: all strategies, 5 seeds, paired tests
python -m scripts.run_native_qa --cache-from data/erb --collateral 60   # native questions + collateral damage
python -m scripts.run_calibration --cache-from data/erb                 # fit weights + trust beta -> data/procedural.json
python -m scripts.run_stream --cache-from data/erb                      # detector -> queue -> worker, end to end
python -m scripts.run_native_qa --cache-from data/erb --access --router # access control + soft domain routing
python -m scripts.run_contradoc --data data/contradoc/ContraDoc.json    # calibrate the NLI threshold (E3)
python -m scripts.run_nli_audit --cache-from data/erb                   # free-text conflict audit with NLI
python -m scripts.run_ragbench_audit --subset techqa                    # E4: debt audit on RAGBench TechQA
python -m scripts.inspect_twiki --zip data/temporalwiki/TWiki_Probes.zip  # E5: check the probe layout first
python -m scripts.run_temporal_eval --zip data/temporalwiki/TWiki_Probes.zip --additions 300   # E5: real additions
python -m scripts.verify_cpsat --instances 200                          # CP-SAT vs HiGHS (pip install ortools)
python -m scripts.make_report_tables                                    # all result tables -> docs/RESULTS.md
python -m scripts.run_real_demo --cache-from data/erb                   # end-to-end demo on a REAL corpus fact
python -m scripts.visualize_graph --cache-from data/erb --conflict-cluster 0   # interactive graph views
```

**Second corpus** (real company text): WixQA (Wix Help Center, MIT) and the GitLab Handbook with its git history (real value changes, CC BY-SA 4.0). Commands, assumptions and first results: [`docs/SECOND_CORPUS.md`](docs/SECOND_CORPUS.md).

**Storing runs:** `data/` is git-ignored. Save each run's console output with `2>&1 | tee results/$(date +%F)/<name>.log`, then `python -m scripts.collect_results` copies the small summary files from `data/` into `results/<date>/outputs/` with a manifest (git commit, checksums). See [`results/README.md`](results/README.md).

Useful options for `run_maintenance_eval`:

| Option | Purpose |
|---|---|
| `--modes FACT_LEVEL,INJECTED,ADVERSARIAL_LOW,ADVERSARIAL` | normal changes, unlinked chat copies, poisoning one tier below, peer-authority poisoning |
| `--ablations all` | the full ablation matrix (§7) |
| `--trust-sweep 0.0,0.3,0.45,0.6,0.75,0.9` | trust-gate threshold sweep |
| `--tau-sweep 0.5,0.6,0.7,0.8,0.9,0.95` | cost–quality Pareto sweep (writes `pareto.csv` / `pareto.png`) |
| `--efficacy-in data/erb_eval/efficacy.json --seed-start 21` | use efficacy calibrated on *other* seeds (leakage-safe) |
| `--procedural data/procedural.json` | use fitted priority weights, trust β and efficacy from `run_calibration` |
| `--trust-resolution-sweep 0.30,0.33,0.35,0.38,0.40` | trust-gated resolution (`M6-tr@θ`): withhold low-trust edits instead of acting on them |
| `--embed bge --semantic-links` | embedding links + semantic estimator (`pip install sentence-transformers`) |
| `--reader ollama` | local LLM reader at temperature 0 (`ollama serve`) |
| `--cache-from data/erb20k` | run on a 20k-document subset |

Outputs per run: `records.csv` (one row per case × strategy), `summary.json` (rates, CIs, paired tests, action totals, memory stats), `pareto.csv`, `efficacy.json`.

---

## 3. Repository layout

```
contracts/models.py            frozen v2 data contracts (Fact, Edge, Conflict, Directive, MaintenancePlan, …)
config/ , config/erb/          source registry (authority tiers), domain profiles (τ, γ, thresholds), costs
p1_data/                       P1 — data & infrastructure
  graph_store.py               bi-temporal fact graph (world + system time), invalidate-never-delete, SQLite, fork()
  loaders/enterprise_rag_bench.py   HF loader, stratified subset, JSONL cache, world-time proxy
  loaders/ragbench.py          RAGBench documents (deduplicated) for the E4 debt audit
  loaders/temporalwiki.py      TWiki-Probes triples, old-value pairing for real changes (E5)
  mutation_engine.py           controlled change stream with gold labels (FACT_LEVEL, INJECTED, planted poison)
  executor.py                  write-ahead journal, topological order, idempotent, full rollback, span-based UPDATE
  memory.py                    episodic log, precedent store, oscillation guard
  change_detector.py           snapshot diff -> CREATE/UPDATE/DELETE events with a typed-fact diff
  event_queue.py               offset log: idempotent producer, consumer groups, commit, replay
  procedural.py                versioned procedural memory (fitted weights, trust beta, efficacy + provenance)
  source_registry.py           registry + stricter-profile merge
p2_estimation/                 P2 — NLP
  fact_extractor.py            typed (subject, attribute, value, unit) extraction + precision policy
  erb_lexicon.py               corpus lexicon, entity whitelist, title similarity, domain classifier
  conflict_detector.py         blocking (key, MinHash-LSH, context), typed test, succession vs conflict
  edge_builder.py              inferred DUPLICATES / CITES links (MinHash and embedding-based)
  nli.py                       NLI cross-encoder scorer (symmetric, batched, cached) + lexical stand-in
  chunker.py                   256/32 sentence-aware chunking
  lgbm_estimator.py            supervised impact estimator (B9): candidates, leakage-safe features, model
p3_optimization/               P3 — decision core
  impact.py                    TRACE, PPR (sparse), co-retrieval, aggregator, impact metrics
  truth_discovery.py           CRH: copy-aware, time-aware, superseded-value signal
  trust_scorer.py              centred logistic trust, calibration metrics
  claim_ledger.py              one row per claimed value: independent origins + copies; holds disputed edits (Phase 2)
  priority_resolver.py         priority + RankNet fit + resolution policy (authority rules)
  optimizer.py                 MILP (HiGHS default; CP-SAT opt-in), relaxation ladder, greedy fallback, threshold baseline
  regenerator.py               fact-guided, deterministic regeneration of GENERATED artifacts (REBUILD)
  conflict_graph.py            exposure, KII, efficacy calibration
  calibration.py               label decisions, fit priority (RankNet, mode-balanced) and trust beta, Brier/ECE
  pipeline.py                  audit + apply_change / apply_detected (CREATE/DELETE) / plan_change
  worker.py                    queue consumer: apply -> plan -> execute -> sync index -> commit
serving/                       L8 — retrieval and reading
  bm25.py, dense.py            incremental BM25; bge-small dense index; BM25 / semantic estimators
  view.py                      EvalView: index state vs reader content, checkpoint/revert, virtual docs
  readers.py                   extractive reader, Ollama reader, query-time authority filter (M7)
  router.py                    access policy (pre-filter), soft domain router, routed retriever
eval/                          experiments
  maintenance_eval.py          strategies M0–M8, ablations, sweeps, adversarial modes, paired bootstrap
  probes.py                    probe questions + exact oracle (CRAG scoring)
  erb_setup.py                 corpus build, audit, adjudication export, E1
  adjudication_benchmark.py    replay of labelled real conflicts
  e1_supervised.py             E1 with B9 and a document-level train/test split
  native_qa.py                 native-question scoring, collateral damage, access-control and router evaluation
  stream_eval.py               end-to-end streaming experiment (detector, queue, workers, probes)
  contradoc.py                 ContraDoc sentence pairs, document split, threshold calibration (E3)
  nli_audit.py                 free-text conflict audit: gold-blind sibling candidates + NLI
  temporal_eval.py             E5: real TemporalWiki changes replayed through detector, queue and workers
scripts/                       inspect_erb, run_erb_audit, run_maintenance_eval, run_native_qa, run_calibration,
                               run_stream, run_contradoc, run_nli_audit, run_ragbench_audit, inspect_twiki,
                               run_temporal_eval, verify_cpsat, make_report_tables
demo/                          hand-built illustration ($500 → $750); scripts/run_real_demo.py is the real-data version
tests/                         220 tests incl. regression fixtures built from real corpus sentences
docs/VALIDITY_REVIEW.md        every finding, defect, fix and limitation, with citations
```

---

## 4. Architecture mapping

Legend: ✅ implemented and run on the corpus · 🟢 implemented and tested, not yet run on the corpus · 🟡 partial · ❌ not implemented · ➕ addition not in the original diagram

```mermaid
flowchart TB
  subgraph L01["L0–L1 · Sources & ingestion"]
    A1["✅ EnterpriseRAG-Bench loader<br/>stratified subset"]:::ok --> A2["✅ chunker 256/32"]:::ok --> A3["✅ typed fact extractor<br/>➕ precision policy"]:::ok
    A4["✅ source registry + domain profiles"]:::ok -.-> A3
  end
  subgraph L2["L2 · Stores"]
    B1["✅ bi-temporal fact graph<br/>➕ fork()"]:::ok
    B2["🟢 dense index (bge-small)"]:::tested
    B3["➕ inferred DUPLICATES/CITES links"]:::add
  end
  subgraph L3["L3 · Consistency audit"]
    C1["🟡 blocking<br/>key + MinHash + ➕ context"]:::part --> C2["✅ conflict detector<br/>typed ✅ · 🟢 NLI (ContraDoc-calibrated)"]:::ok --> C3["✅ conflict set + backlog<br/>➕ clusters, same-object rule,<br/>in-text stale copies"]:::ok
  end
  subgraph L45["L4–L5 · Change path & impact"]
    D1["✅ mutation engine<br/>➕ adversarial modes"]:::ok --> D2["✅ change detector<br/>✅ event queue + worker"]:::ok
    D3["✅ TRACE · ✅ PPR · ✅ BM25 · ➕ co-retrieval<br/>🟢 semantic · 🟢 LightGBM (B9)"]:::ok --> D4["✅ aggregator<br/>➕ max-relatedness filter"]:::ok
  end
  subgraph L6["L6 · Trust & resolution"]
    E1["✅ CRH truth discovery<br/>➕ copy/update aware"]:::ok --> E2["🟢 priority resolver<br/>➕ mode-balanced RankNet fit"]:::tested --> E3["✅ trust gate<br/>🟢 fitted β, Brier/ECE"]:::ok --> E4["✅ resolution policy<br/>➕ authority-of-change<br/>➕ authority dominance"]:::ok
  end
  subgraph L7["L7 · Decision & execution"]
    F1["✅ MILP optimiser (HiGHS; CP-SAT opt-in)<br/>➕ efficacy-weighted γ<br/>➕ conflict-local τ"]:::ok --> F2["✅ executor + WAL + rollback<br/>➕ regenerator for REBUILD"]:::ok
  end
  subgraph L8["L8 · Serving & evaluation"]
    G1["✅ probes + oracle (CRAG)<br/>✅ contradiction-in-top-k<br/>🟢 native QA EM/F1"]:::ok --> G2["✅ harness M0–M8<br/>➕ ablations, sweeps, paired tests<br/>➕ collateral damage"]:::ok
    G3["✅ ACL pre-filter<br/>router: measured negative"]:::ok
  end
  subgraph MEM["Agent memory"]
    H1["✅ episodic · ✅ semantic<br/>🟢 procedural store"]:::ok
  end
  L01 --> L2 --> L3 --> L6
  L2 --> L45 --> L6 --> L7 --> L8
  L7 -.-> MEM
  classDef ok fill:#E1F5EE,stroke:#0F6E56,color:#04342C
  classDef tested fill:#E6F1FB,stroke:#185FA5,color:#042C53
  classDef part fill:#FAEEDA,stroke:#854F0B,color:#412402
  classDef no fill:#F1EFE8,stroke:#5F5E5A,color:#2C2C2A,stroke-dasharray:4
  classDef add fill:#EEEDFE,stroke:#534AB7,color:#26215C
```

### Box-by-box

| Layer | Diagram box | Module(s) | Status | Notes |
|---|---|---|---|---|
| L0–L1 | Sources and datasets | `p1_data/loaders/*`, `eval/contradoc.py` | 🟢 | EnterpriseRAG-Bench, ContraDoc ✅; RAGBench and TemporalWiki loaders built, corpus runs pending; CRAG used as a scoring scheme only |
| | Ingestion and chunking | `p2_estimation/chunker.py` | ✅ | 256 tokens, 32 overlap, sentence-aware, keeps line breaks |
| | Typed fact extractor | `fact_extractor.py`, `erb_lexicon.py` | ✅ | Deterministic; spaCy replaced by a corpus-derived entity whitelist |
| | Source registry + domain profiles | `source_registry.py`, `config/erb/*.yaml` | ✅ | Tiers and profiles are declared assumptions |
| L2 | Bi-temporal fact graph | `p1_data/graph_store.py` | ✅ | World/system time, `as_of`, invalidate-never-delete, SQLite, `fork()` |
| | Vector index (FAISS) | `serving/dense.py` | 🟢 | Exact inner product (≡ IndexFlatIP); bge-small not yet run on corpus |
| | Graph schema | `contracts/models.py`, `edge_builder.py` | 🟡 | Facts in a table, not nodes; CONTRADICTS not materialised; links inferred |
| L3 | Blocking | `conflict_detector.py` | 🟡 | Key + MinHash-LSH + context window; recall on 200 labelled pairs not measured |
| | Conflict detector | `conflict_detector.py`, `nli.py`, `eval/nli_audit.py` | ✅ / 🟢 | Typed path + succession ✅; NLI cross-encoder with a ContraDoc-calibrated threshold on gold-blind sibling candidates |
| | Conflict set + debt backlog | `conflict_graph.py`, `eval/erb_setup.py` | ✅ | Exposure, KII, clusters, adjudication export |
| L4–L5 | Change sources | `p1_data/mutation_engine.py` | ✅ | FACT_LEVEL, INJECTED, planted adversarial; TemporalWiki ❌ |
| | Change detection / event queue | `change_detector.py`, `event_queue.py`, `worker.py` | ✅ | Corpus: 50/50 changes detected, idempotent re-detection, worker commits after execution; CREATE/DELETE supported |
| | TRACE | `p3_optimization/impact.py` | ✅ | Typed, weighted, `as_of`; starved by sparse links on this corpus |
| | Semantic similarity | `serving/dense.py` (`SemanticEstimator`) | 🟢 | Built; needs `--embed bge` run |
| | PPR | `impact.py` | ✅ | Sparse power iteration, top-500 output |
| | LightGBM | `p2_estimation/lgbm_estimator.py`, `eval/e1_supervised.py` | 🟢 | Document-level split; LightGBM or HistGB fallback; with/without fact features |
| | GraphSAGE | `p2_estimation/gnn.py`, `eval/gnn_eval.py` | ✅ | Phase 2: SGC and relational GraphSAGE; held-out AP 0.918 vs 0.802 (pair-GBM). See `docs/PHASE2_REVIEW1.md` |
| | Baselines B0–B5 | `eval/erb_setup.run_e1` | ✅ | B0 none, B1 all, B2 random, B3 MinHash, B4 BM25, B5 co-retrieval (+ B6 semantic) |
| | Aggregator + agreement | `impact.aggregate` | ✅ | Plus max-relatedness evidence for the conflict filter |
| L6 | Truth discovery (CRH) | `truth_discovery.py` | ✅ | Copy-aware, time-aware, superseded-value signal, support |
| | Priority resolver | `priority_resolver.py`, `calibration.py` | 🟢 | Mode-balanced RankNet fit on labelled decisions (`run_calibration`) |
| | Trust score + gate | `trust_scorer.py`, `calibration.py` | ✅ / 🟢 | Gate active and ablated; β fitted by logistic regression; Brier/ECE reported held-out |
| | Resolution policy | `priority_resolver.ResolutionPolicy` | ✅ | Emits constraints, not actions; authority rules |
| L7 | Cost–quality optimiser | `optimizer.py`, `scripts/verify_cpsat.py` | ✅ / 🟢 | HiGHS default for all results; CP-SAT opt-in, verification script ready (needs ortools) |
| | MaintenancePlan / executor / action space | `contracts`, `executor.py`, `regenerator.py` | ✅ | REBUILD of generated summaries via the fact-guided regenerator (refused without one) |
| L8 | Gold queries + scoring | `eval/probes.py` | 🟡 | Mutation probes ✅; native 500-question EM/F1 ❌ |
| | Query router + ACL | `serving/router.py`, `config/erb/acl.yaml` | ✅ | Pre-filter confirmed on corpus (0% leak, no quality loss); soft routing measured negative, off by default; roles a declared assumption |
| | Baseline RAG | `serving/*` | 🟡 | BM25 + extractive reader ✅; dense + LLM reader 🟢 |
| | Oracle | `eval/probes.py` | ✅ / 🟡 | Correct/stale/poisoned/refused + CRAG; contradiction-in-top-k (typed) ✅; NLI for free text ❌ |
| | Evaluation harness | `eval/maintenance_eval.py` | ✅ | M0–M8, 5 seeds, paired bootstrap, ablations, τ/θ sweeps |
| | Feedback + learning | `scripts/run_calibration.py`, `--procedural` | 🟢 | Collect → fit → evaluate held-out → versioned store → load |
| Memory | Episodic / semantic / procedural | `p1_data/memory.py`, `procedural.py` | ✅ / ✅ / 🟢 | Precedents persist across a run; procedural store is versioned with provenance |

---

## 5. Additions beyond the original design

Each was introduced to fix a measured problem; details and evidence in `docs/VALIDITY_REVIEW.md`.

| Addition | Where | Why it was needed |
|---|---|---|
| **Copy-aware, time-aware CRH** + superseded-value signal | `truth_discovery.py` | Plain CRH crowned the stale value (copies outvote the updated source) — flaw B1, reproduced in the demo and on unlinked copies |
| **Precision extraction policy** (normative-only facts, masks, units, clause splitting) | `fact_extractor.py` | First real-data audit was ~2% precise (98/100 false conflicts) |
| **Corpus entity whitelist** (instead of spaCy) | `erb_lexicon.py` | Generic hyphenated words ("per-token", "us-east") were merging unrelated facts |
| **Same-object rule** (sibling documents or marked entity) | `eval/erb_setup.same_object` | All true conflicts were near-duplicate documents; all false ones were unrelated |
| **In-text update evidence** ("450 ms (was 500 ms)") | `fact_extractor.InTextUpdate` | The only direct staleness evidence on an undated corpus (2% of docs dated) |
| **Conflict clusters** | `erb_setup.conflict_clusters` | Pairwise conflicts grow quadratically (15k pairs from 13 disagreements) |
| **Inferred DUPLICATES / CITES links** (MinHash, embeddings) | `edge_builder.py` | The corpus has no links at all |
| **Conflict-local, achievable-normalised τ** | `optimizer.py` | Domain-level τ was diluted by thousands of chunks and never bound (0 UPDATEs in 300 cases) |
| **Efficacy-weighted consistency** | `optimizer.py` | Treating suppression as a full fix made INVALIDATE always win |
| **Authority of the change** | `pipeline._change_is_authoritative` | Protections that assumed every change is trustworthy amplified poisoned edits |
| **Authority dominance** | `ResolutionPolicy` | Suppression is not safe when the evidence is wrong; the trust gate only guards rewrites |
| **Adversarial evaluation modes** | `mutation_engine.make_poison_case` | The trust gate can only show a benefit when the winning evidence is wrong |
| **Attribute cardinality** (multi-valued attributes exempt from conflicts) | `temporalwiki.relation_cardinality`, `ConflictDetector(multi_valued=…)` | On real Wikidata changes, the single-valued detector turned additions into conflicts and M6 rewrote true facts away |
| **Persistent memory with per-ablation snapshots** | `eval/maintenance_eval.py` | Memory was reset per change, so precedents could never fire |
| **Strategies M2, M3, ablation matrix, `M6-strict`, `M6-v1`/`M6-v8`** | `maintenance_eval.py` | Measure every mechanism on identical cases |
| **EvalView** (index vs content, virtual docs) | `serving/view.py` | Makes "UPDATE without re-embed" and append-only indexes measurable |
| **Graph `fork()`**, change-scoped detection, honest solver status | `graph_store.py`, `optimizer.py` | 12.4 h → 2 min per 5-seed run; time-limited solves were labelled OPTIMAL |

---

## 6. How the system improved, step by step

Each row is a real run on the 5k-document subset unless noted. **Final system: M6-TR-ID** — M6 with trust-gated resolution at θ = 0.345 and intra-document edit propagation (`--trust-resolution-sweep 0.345 --ablations intra_doc_tr`, reported as `M6-TR-ID`). This is the honest trajectory, including the failures that drove each change.

### Increment 1 — foundations and the demo
Built contracts, bi-temporal graph, audit, CRH, trust, resolution, MILP optimiser, executor. Demo output:

```
plain CRH       truth=500 USD   reliability={hr_policy_master: 0.02, intranet_faq: 0.04, …}
copy-aware CRH  truth=750 USD   reliability={hr_policy_master: 1.00, intranet_faq: 0.07, …}
KII(t0) = 0.090 → after maintenance 0.000 → after rollback 0.918
```
**Finding:** plain truth discovery punishes the one source that was updated. **Tests: 50.**

### Increment 2 — real corpus
EnterpriseRAG-Bench loader, inferred links, BM25, mutation engine.

```
conflicts: 8249   clusters: 1213   conflict-question recall: 6/20
provisional adjudication of top 100 (labelled by the AI assistant; human labels pending): 2 true / 98 false  →  precision ≈ 2%
```
**Finding:** the audit was almost entirely noise. **Tests: 71.**

### Increment 3 — precision fix
```
conflicts: 30   clusters: 17   recall: 5/20   replay of the 100 labelled pairs: 0/98 false positives
```
**Tests: 85.**

### Increment 4 — same-object rule
```
conflicts: 11   clusters: 5   recall: 5/20   stale-copy candidates: 316 → 1
17-row sheet: sibling rule keeps 5/5 true-or-likely, drops 12/12 false
```
**Tests: 90.**

### Increment 5 — measured answers (L8)
Probes, oracle, retrieval, readers, harness.

| FACT_LEVEL, 12 exposed, 1 seed | correct | stale | CRAG | cost |
|---|---|---|---|---|
| M0 none | 1 | 10 | −0.83 | 0 |
| M1 full reindex | 1 | 10 | −0.83 | 11,253 |
| **M6** | 6 | **0** | **+0.42** | **2.1** |

**Fixed:** UPDATE was a silent no-op for non-currency values; recency used ingest time; EvalView leaked state across strategies. **Tests: 102.**

### Increment 6 — 5 seeds, ablation, efficacy, M4
```
FACT_LEVEL (n=59 exposed): M6 − M0 = +0.73 (0.51, 0.95), p<0.001  — also vs M1, M4, M5, M7
efficacy: UPDATE 0.77, INVALIDATE 0.34
M6 actions: INVALIDATE 348, UPDATE 0      ← suppression only; τ sweep flat; run took 12.4 h
```
**Tests: 115.**

### Increment 7 — make repair possible, make it fast
Efficacy-weighted γ, conflict-local τ, honest solver status, ESCALATE per handoff spec.
```
run time: 12.4 h → 120 s     all solves OPTIMAL
replication on new seeds 21–22 (n=26): M6 − M0 = +0.77, p<0.001
trust-gate ablation: M6-ng +0.42 vs M6 +0.23   ← the gate is now the binding constraint
```
**Tests: 122.**

### Increment 8 — a fair test for the trust gate
Adversarial modes, authority-of-change rule, max-relatedness conflict filter.
```
FACT_LEVEL trust sweep: θ ≤ 0.30 → +0.42 (5 UPDATEs);  θ ≥ 0.45 → +0.23
ADVERSARIAL (first version): M6 − M0 = −1.11   ← M6 was suppressing the TRUE documents
```
**Tests: 131.**

### Increment 9 — suppression needs its own guard
Authority dominance; corrected adversarial exposure; one-sided escalation target.
```
ADVERSARIAL_LOW, 5 seeds, all 150 cases:  M6 − M0 = +0.08 (0.03, 0.15)   M6 − M6-v8 = +0.34
ADVERSARIAL (peer), all 150 cases:          M6 − M0 = −0.43 (−0.55, −0.32)  ← documented limitation
20k documents, FACT_LEVEL:                 M6 − M0 = +0.70 (0.30, 1.20), p = 0.001
```
**Tests: 137.**

### Step 1 (increment 10) — ablation matrix
| Ablation | Effect vs M6 | Reading |
|---|---|---|
| `M6-strict` (distrust peer edits) | FACT_LEVEL −1.23; peer attack +0.55 | Safe under attack, but useless for legitimate updates |
| −trust gate | FACT_LEVEL +0.19 | Gate blocks beneficial rewrites; no attack benefited |
| −authority dominance | attack −0.30 | Essential under attack |
| TRACE or PPR alone | same quality, ⅓ cost under attack | BM25 alone over-links (−0.30) |
| −learned reliability, plain CRH, −memory, −γ, −closure | ≈ 0 | Inert at this corpus scale (few claims per fact, short change streams) |

**Tests: 144.**

### Step 2 — remaining baselines
M2 periodic batch reindex, M3 append-only (LightRAG-style), B1 update-all, B5 co-retrieval.
```
FACT_LEVEL exposed:  M2 = M3 = M0 = −0.54   (cost 469 / 0.5 / 0)      M6 − each = +0.77, p<0.001
E1, 200 cases:       BM25 PR-AUC 0.688 · TRACE/PPR F1 0.438 · co-retrieval ≈ 0 · B1 recall 1.0 (precision ~1/20,000)
```
**Finding:** every reindexing / append-only variant leaves stale content in place. **Tests: 149.**

### Step 3 — supervised impact estimator (B9)
LightGBM (or HistGradientBoosting fallback) on mutation-engine labels, document-level split, leakage-safe features, with and without fact features. **Tests: 156.**

### Step 4 — native questions, collateral damage, contradiction-in-top-k
Scores the benchmark's own questions (retrieval, answer-fact recall, EM/F1 with an LLM reader); applies change streams cumulatively to measure side effects of maintenance on unrelated questions; adds contradiction-in-top-k to the oracle. On the fixture, query-time filtering (M7) leaves both values in the context in 100% of cases, M6 in 0%.
```
corpus: contradiction-in-top-k (FACT_LEVEL exposed)  M0/M1/M2/M4/M5/M7 50%  →  M6 4%      INJECTED: M3 append-only 45% > M0 42%
native questions (258): doc_hit@5 0.840 (corrected) · answer-fact recall in context 0.620
collateral damage: 60 cumulative changes, 130 suppressions — 254 unrelated questions identical before/after
```
**Tests: 165.**

### Step 5 — calibration, procedural memory, the feedback loop
Labelled resolution decisions → mode-balanced RankNet priority weights and logistic trust β → Brier/ECE and resolution accuracy before/after on held-out seeds → versioned procedural store loaded with `--procedural`. ```
corpus, held-out resolution accuracy:  0.41 → 0.69   (ADVERSARIAL_LOW 0.00 → 1.00; FACT_LEVEL, INJECTED stay 1.00; peer stays 0.00)
fitted weights: authority 0.93 · reliability 0.00 · recency 0.07        — learning rediscovers authority dominance
trust β: Brier 0.213 → 0.177 but ECE 0.103 → 0.279  → guarded by validation-seed selection (default β kept)
trust AUC 0.89: attack winners median 0.33, legitimate winners median 0.38  — trust carries the signal, wired to the wrong decision
```
**Tests: 173.**

### Step 5d — trust-gated resolution
The handoff's trust gate only blocks rewrites; attacks did their damage through *accepted winners and suppressions*. `M6-tr@θ` escalates any resolution whose winning claim has trust < θ and, when that winner is the triggering edit, withholds the edit itself (lifting its protection) — including tied escalations, the mechanism behind M6's peer-attack damage. ```
sweep, seeds 21–22:      plateau θ = 0.34–0.35 — FACT_LEVEL = M6; peer attack −0.30 → +0.13; θ ≥ 0.36 erodes FACT_LEVEL
confirmed, seeds 31–35 (θ = 0.345 fixed in advance, 150 cases/mode):
  peer attack, all cases   M0 +0.11 · M6 −0.25 · M6-TR +0.14     poisoned answers 10 · 16 · 5
  FACT_LEVEL exposed       M6 − M0 = +0.74 (p<0.001) · M6 − M6-TR = +0.06 (n.s.)  →  ~92% of the gain kept
  one tier below / INJECTED   M6-TR ≡ M6
```
**Tests: 178.**

### Step 6 — change detector, event queue, worker, router + access control
Snapshots are diffed into CREATE/UPDATE/DELETE events (with a typed-fact diff), published to an idempotent offset queue, and consumed by a worker that applies, plans, executes and only then commits. Access control is enforced inside ranking; soft routing boosts in-domain chunks. ```
corpus stream (30 updates, 10 creates, 10 deletes):  detection 50/50 · fact diff 29/30 · re-detection adds 0 events
                                                     final-state probes: stale 10 → 2, CRAG −0.30 → +0.07
access control (sales role):   pre-filter 5.00 hits, 0% leak, answer-fact recall 0.633
                               post-filter 3.48 hits, 0.567 · no filter 30.5% of hits leaked
soft domain routing:           negative — doc_hit 0.840 → 0.831 (kept off by default)
```
**Tests: 189.**

### Step 7 — NLI conflict detection, calibrated on ContraDoc (E3)
A DeBERTa-v3 NLI cross-encoder scores sentence pairs (max over both orders); its threshold is chosen on one half of ContraDoc by document and tested on the other; the free-text audit applies it to gold-blind candidate pairs from near-duplicate documents.
```
ContraDoc test half (threshold 0.995):  P 0.426 · R 0.556 · F1 0.482 · AUC 0.718   (numeric 0.75, negation 0.70 … perspective 0.38)
corpus audit, Conflicting Info recall:  typed 5/20 → union 9/20 (4 found only by NLI)
lift: 89% of conflicting-question document pairs flagged vs 35% of sibling pairs — 2.5×, p = 0.0015
bottleneck: candidate generation — only 9 of those pairs reach NLI, and 8 of them are flagged
```
**Tests: 200.**

### Step 8 — RAGBench (E4) and TemporalWiki (E5)
E4 runs the typed and NLI audits on RAGBench TechQA, a real technical-support corpus. E5 replays real Wikidata changes from TemporalWiki through the maintenance stream. Building it exposed that UPDATE could not rewrite entity values (fixed, span-limited). Inspecting the real probes then showed they are **additions on multi-valued relations**, not replacements — which exposed the system's single-valued-attribute assumption: plain M6 rewrote true facts away ("characters: Atom Ant" → "Scooby-Doo"). Fix: cardinality learned from the data, multi-valued attributes exempt from conflicts.
```
hand-made check — same-key facts still stated after an addition:
  multi-valued:  M0 1.0 · M6 0.0 · M6+card 1.0        functional (should be replaced):  M0 1.0 · M6 0.0 · M6+card 0.0
```
**Tests: 208.**

### Step 9 — regenerator, CP-SAT verification, report tables
REBUILD of a generated summary now regenerates it from its current sources, fact by fact, deterministically ("above $500" → "exceeding $750"); without a regenerator the executor refuses rather than pretending. A verification script compares CP-SAT with HiGHS on random problems with the real structure. HiGHS is now the default even when OR-Tools is installed, so verifying CP-SAT cannot silently change other results. `make_report_tables` assembles every saved result into `docs/RESULTS.md`. **Tests: 215.**

---

## 7. Evaluation methodology

* **Mutation cases.** FACT_LEVEL edits the most authoritative holder of a fact and scores against its natural copies; INJECTED plants chat/email copies; ADVERSARIAL_LOW / ADVERSARIAL plant a wrong edit one tier below / at the same tier as the truth.
* **Probes and oracle.** One question per changed fact; exact numeric comparison with canonical units — no LLM judge. Labels: CORRECT, STALE (POISONED in adversarial modes), MIXED, WRONG, REFUSED; CRAG score +1 / −1 / −1 / −1 / 0.
* **Strategies.** M0 none · M1 full reindex · M2 periodic batch · M3 append-only · M4 EraRAG-style bucket re-embed · M5 threshold rule · **M6 this system** · M7 query-time authority filter · M8 M6 + M7.
* **Statistics.** 2–5 seeds, paired bootstrap on identical cases (M6 minus X), 95% CI and share of resamples where M6 is not better.
* **Leakage rules.** Exposure weights from a question split disjoint from evaluation; efficacy calibrated on seeds 11–15 and applied to 21+; mutation gold never derived from inferred links.

---

## 8. Limitations and threats to validity

* **Subset.** 5k (and 20k) of 511,962 documents, as the project brief prescribes for laptop hardware. Retrieval is easier than in the full corpus (fewer distractors), and the stratified quotas oversample Confluence/Drive. At 20k, fewer cases are exposed (10/60 vs 26/60) while the paired effect holds.
* **Controlled reader.** Results use a deterministic extractive reader; LLM-reader results are not yet reported.
* **Peer-authority attacks** are mitigated, not eliminated: trust-gated resolution relies on a narrow threshold plateau (θ = 0.34–0.35) tied to the current trust model; authority alone cannot separate them.
* **Inert components at this scale:** learned reliability (N3), precedent memory (N5), γ and closure showed no measurable effect.
* **Audit recall** is 9 of 20 Conflicting Info questions with the NLI path (typed alone: 5); the remaining 11 are lost at candidate generation (title-sibling rule). Corpus precision labels for both audits are pending.
* **Synthetic changes.** Replacement events come from the mutation engine; TemporalWiki supplies real ADDITIONS only. The GitLab Handbook adds real replacements from git history, but yields only 4 usable cases (a case study, not a statistical result; see `docs/SECOND_CORPUS.md`).
* **Entity-resolution precision** on real mentions (0.67, n = 9 merges) rests on labels made by an LLM, not a human, and on few merges.
* **Placeholders** remain for some thresholds and weights (documented in the validity review).

---

## 9. Remaining work

| Step | Item |
|---|---|
| runs | bge embeddings + semantic links; LLM reader; τ-sweep Pareto figure; human labels |
| Phase 2 | reviewer decisions into the trust score, cost model (P2-8), span actions + verification (P2-9), active learning (P2-10) |

---

## 10. References

Core references (identifiers verified; see `docs/VALIDITY_REVIEW.md` §A for the full audit):

* Li, Q. et al. (2014). *Resolving Conflicts in Heterogeneous Data by Truth Discovery and Source Reliability Estimation* (CRH). SIGMOD.
* Dong, X. L., Berti-Equille, L., Srivastava, D. (2009). *Integrating Conflicting Data: The Role of Source Dependence*; and *Truth Discovery and Copying Detection in a Dynamic World*. PVLDB 2(1).
* Rasmussen, P. et al. (2025). *Zep: A Temporal Knowledge Graph Architecture for Agent Memory*. arXiv:2501.13956.
* Sun et al. (2026). *EnterpriseRAG-Bench*. arXiv:2605.05253.
* Yan, S.-Q. et al. (2024). *Corrective Retrieval Augmented Generation*. arXiv:2401.15884.
* Asai, A. et al. (2023). *Self-RAG*. arXiv:2310.11511.
* Yang, X. et al. (2024). *CRAG — Comprehensive RAG Benchmark*. arXiv:2406.04744.
* Guo, Z. et al. (2024). *LightRAG*. arXiv:2410.05779.
* Zhang, F. et al. (2025). *EraRAG*. arXiv:2506.20963.
* Cohen, R. et al. (2024). *Evaluating the Ripple Effects of Knowledge Editing*. TACL. arXiv:2307.12976.
* Jang, J. et al. (2022). *TemporalWiki*. EMNLP. arXiv:2204.14211.
* An, S. et al. (2026). *FRESCO*. arXiv:2604.14227.
* Broder, A. (1997). *On the Resemblance and Containment of Documents*.
* Robertson, S., Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond*.
* Page, L. et al. (1999). *The PageRank Citation Ranking*.
* Burges, C. et al. (2005). *Learning to Rank using Gradient Descent* (RankNet). ICML.
* Sumers, T. et al. (2023). *Cognitive Architectures for Language Agents*. arXiv:2309.02427.

---

*Dataset licence:* EnterpriseRAG-Bench is distributed under its own licence on Hugging Face; the data is downloaded at run time and **not** included in this repository.
