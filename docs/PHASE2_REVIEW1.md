# Phase 2 — Review 1 increment: cross-source linking (M3) and entity resolution (M4)

> Every corpus result in this file links to its stored run under [`results/`](../results/README.md).

This increment implements F0 (contracts), M3 (cross-source knowledge linking) and M4 (cross-document entity
resolution) from the Phase 2 plan, plus the evaluation that produces the "evidence to be produced" list of
report §4.2 and §4.3. Phase 1 behaviour is unchanged unless a linker is explicitly run.

## Files

| ID | File | Change | Purpose |
|---|---|---|---|
| F0 | `contracts/models.py` | modified | `CONTAINS`, `SIMILAR_TO`, `SAME_ENTITY` edge types; `LINK_EDGES`. `DEPENDENCE_EDGES` unchanged, so copy-aware CRH is unchanged |
| F0 | `p3_optimization/impact.py` | modified | TRACE/PPR weights for the new edges (CONTAINS 0.9, SIMILAR_TO 0.4, SAME_ENTITY 0.0) |
| M3 | `p2_estimation/containment.py` | new | Broder containment over an inverted shingle index: batch `build_containment_edges`, online `link_new_chunk`, `ContainmentEstimator`; paraphrase-tolerant `SentenceAnchorEstimator` + `changed_sentence` |
| M3 | `p2_estimation/embed_links.py` | new | `SIMILAR_TO` edges from embeddings (top-k, mutual, cross-document), online linking, `SimilarityLinkEstimator` |
| M3 | `p2_estimation/edge_builder.py` | extended | `build_link_edges` (one opt-in entry point) and `link_report` (edges by type, cross-document edges, edges per chunk, seconds) |
| M3/M6 | `p2_estimation/conflict_detector.py` | extended | `linked_fact_pairs`: conflict candidates from link edges (passed as `context_pairs`, no change to `detect`) |
| M4 | `p2_estimation/entity_resolver.py` | new | normalise → block → compare → decide (prior or fitted logistic weights) → union-find with a version guard; `resolved_fact_pairs`, `build_same_entity_edges`, `pairwise_prf` |
| eval | `eval/link_eval.py` | new | candidate-pool recall before/after on the **same INJECTED test cases as Phase 1 E1** (seed 7), verbatim and paraphrased copies, BM25-on-edited-sentence ablation, runtime and memory |
| eval | `eval/entity_resolution_eval.py` | new | construction-derived alias benchmark with hard negatives, dev/test split by base entity, four systems compared; adjudication export |
| eval | `eval/synthetic_corpus.py` | new | small offline corpus for tests and smoke runs (never for reported numbers) |
| script | `scripts/run_link_eval.py` | new | runs everything on the cached ERB subset and writes JSON evidence |
| tests | `tests/test_phase2_linking.py` | new | 18 tests; full suite 241 passed, 1 skipped |

## Design decisions (and why)

1. **Containment, not Jaccard.** A planted copy is one sentence of a ~256-token chunk, so its 3-shingle Jaccard
   with the origin is about 0.05 and MinHash-LSH tuned to Jaccard ≈ 0.5 never pairs them. Containment
   c(A,B) = |S(A)∩S(B)| / |S(A)| is close to 1 for a sentence pasted out of B, whatever B's length (Broder 1997).
2. **Containment alone is brittle to rewording.** In the offline smoke run, 3-shingle containment found 72% of
   gold chunks for verbatim copies but 4% for reworded copies. `SentenceAnchorEstimator` queries with the
   **edited sentence** (from the diff of old and new content, never from gold) over an idf-weighted unigram index,
   so the codename, number and unit carry the weight and survive paraphrase.
3. **Honest ablation.** Plain BM25 queried with the same edited sentence matched the anchor estimator on the
   synthetic corpus. If that also holds on ERB, the finding to report is "query with the edited sentence, not the
   whole chunk", and the anchor index is not needed. `recall_bm25_focus_only` reports it.
4. **Same-entity is not an impact path.** FACT_LEVEL gold is "same (subject, attribute, value)"; propagating impact
   along same-entity edges would approximate the label (the `same_key` leak of Phase 1). SAME_ENTITY feeds conflict
   blocking only (TRACE weight 0).
5. **Entity resolution guards learned from the smoke run.** Title-fallback subjects share boilerplate tokens
   (`atlas_batch_operations_guide_part_1` vs `lyra_cache_operations_guide_part_1`), and every service shares
   attribute types. The first version merged them. Token overlap is now idf-weighted, character features are
   computed on the tokens the names do **not** share, and attribute context has a low prior weight. Unit test
   `test_shared_title_boilerplate_does_not_merge` keeps it fixed.
6. **No circularity.** Gold impact labels come only from the mutation engine; gold entity clusters come only from
   the alias generator or hand adjudication. Thresholds are frozen on dev seeds (7) before held-out seeds (41–45).

## Offline smoke results (synthetic corpus — NOT reportable, they only show the pipeline works)

108 chunks, 60 INJECTED cases, Phase 1 E1 protocol.

| Copy style | Pool recall before | after | Planted-copy recall before → after | 3-shingle containment only | Anchor only | BM25 on edited sentence |
|---|---|---|---|---|---|---|
| verbatim | 0.24 | 1.00 | 0.00 → 1.00 | 0.72 | 1.00 | 1.00 |
| paraphrased | 0.24 | 1.00 | 0.00 → 1.00 | 0.04 | 1.00 | 1.00 |

Alias benchmark (15 test entities, 105 mentions, versioned siblings as hard negatives), pairwise F1:
exact string 0.00, normalised 0.76, prior weights 0.87, fitted weights 0.96 (precision 1.00 for all).
Blocking recall 0.98.

Scale check: 4,048 chunks → containment index 2.0 s, batch CONTAINS pass 0.24 s, 2.5 ms (containment) and
18 ms (anchor) per change, versus 48 ms for the Phase 1 candidate pool.

## How to produce the Review 1 numbers (on your machine, with the cached ERB subset)

```bash
python -m unittest discover -s tests -t .                                   # 241 tests, 1 skipped
python -m scripts.run_link_eval --cache-from data/erb --cases 150           # dev seed 7 = Phase 1 E1 test cases
python -m scripts.run_link_eval --cache-from data/erb --cases 150 --seed 41 --out data/erb_links_s41   # held-out
python -m scripts.run_link_eval --cache-from data/erb --cases 150 --embed bge  # + SIMILAR_TO (sentence-transformers)
```

Fill report Table 5.4 from `data/erb_links/`:

| Table 5.4 row | Source |
|---|---|
| Cross-source linking: edges per chunk | `link_report.json` → `edges_per_chunk`, `cross_document` |
| Cross-source linking: candidate-pool recall | `link_eval_verbatim.json` and `link_eval_paraphrased.json` → `recall_before`, `recall_after`, `recall_gain_ci95` (Phase 1 reference: 0.3317) |
| Link precision | `containment_precision_vs_gold`, `anchor_precision_vs_gold` (lower bound) + hand-checked sample |
| Runtime / memory | `runtime` block in the link-eval JSON |
| Entity resolution: pairwise P/R/F1 | `entity_resolution.json` → `systems` (alias benchmark) + labelled `er_adjudication.csv` |
| Conflict-detection effect | `conflict_audit.json` → conflict-question recall before/after (Phase 1: 5/20 typed) |

## Known limits (say these in the review)

* Verbatim INJECTED copies make containment look perfect; the paraphrased number is the one to defend, and the
  paraphraser is a lexical template, not an LLM rewrite. The cross-source benchmark (M1/M2) should add LLM
  paraphrases and number-format changes (`$1,500` vs `1.5k USD`).
* Copies that name no entity and no distinctive number cannot be anchored; Phase 1 already found query-time
  filtering is needed for those.
* Link precision against construction gold is a lower bound: a link to a non-gold chunk can be a genuine relation.
* The alias benchmark tests the variation it generates; real precision needs the adjudicated ERB sample.

## EnterpriseRAG-Bench results (5,003 documents, Phase 1 E1 INJECTED test cases, seed 7, n = 150)

Stored run: [`01_link_eval_handset.log`](../results/2026-12-21/01_link_eval_handset.log) (hand-set thresholds). With learned thresholds: [`04_calibrate_link_maintenance.log`](../results/2026-12-21/04_calibrate_link_maintenance.log) (verbatim 0.35 → 0.95, paraphrased 0.33 → 0.96).

| Setting | Pool recall before | after (Review 1 pool) | gain CI95 | planted-copy recall | pool size |
|---|---|---|---|---|---|
| verbatim copies | 0.3317 (= Phase 1) | 0.9161 | +0.51 to +0.66 | 0.25 → 0.90 | 18.2 → 20.3 |
| reworded copies | 0.3089 | 0.9111 | +0.53 to +0.67 | 0.23 → 0.90 | 18.1 → 20.3 |

Generator ablation, reworded copies (recall of gold chunks by each generator alone):
**BM25 queried with the edited sentence 0.965**, 3-shingle containment 0.763, sentence-anchor index 0.504.

Reading: the Phase 1 ceiling was caused by querying with the whole changed chunk. Querying with the edited
sentence ("edit-focused retrieval", `EditFocusEstimator`) is the main generator from now on; containment is
kept because it yields CONTAINS edges for the graph estimators; the anchor index is an ablation only.
`recall_after_focus` in the link-eval JSON reports the recommended pool (Phase 1 ∪ containment ∪ edit focus).

Other outputs: 1,020 subject mentions → 958 entities (16 merged; 62 pairs exported for adjudication); alias benchmark
pairwise F1 exact 0.00 / normalised 0.75 / prior 0.87 / fitted 0.91; link edges CONTAINS 24, SAME_ENTITY 300,
DUPLICATES 2 (natural cross-document copies are rare in ERB, consistent with the Phase 1 scope note).
Conflict audit: typed conflicts 11 → 16, **conflict-question recall unchanged at 5/20** — the added candidates do not
touch the gold documents of the conflicting-information questions (negative result; report it).

# Phase 2 P2-1 / P2-2: provenance and the cross-source benchmark

| File | Purpose |
|---|---|
| `config/provenance.yaml` | simulated roles, per-source author mixes (the hidden world; estimators never read it) |
| `p1_data/provenance.py` | `EditRecord` (PROV-DM-style: artifact, author, role, channel, kind, parent), append-only `ProvenanceLog` with `origin_of`, `copies_of`, `independent_groups`; deterministic `EditGenerator` |
| `p1_data/cross_source.py` | `CrossSourceGenerator`: copy styles VERBATIM / REWORDED / REFORMATTED / EMBEDDED, attacks UPDATE / CONTRADICT / ADVERSARIAL, gold impacted sets, conflict pairs, lineage, truth value |
| `eval/cross_source_eval.py` | dev (train docs, VERBATIM + REWORDED) and held-out (test docs, all four styles) cases; recall per attack, per style, per generator; naive vs lineage-aware majority; optional training-example collection |
| `p2_estimation/graph_dataset.py` | GNN input: chunk graph with typed symmetric adjacency (DUPLICATES, CONTAINS, SIMILAR_TO, SAME_ENTITY, CITES, SIBLING), node features, per-case extensions, `case_view`, `normalized` |
| `p2_estimation/containment.py` | + `EditFocusEstimator` |
| `p2_estimation/lgbm_estimator.py` | `FeatureBuilder.build(extra_candidates=…)` (default unchanged); split key handles `xs:` copies |
| `scripts/run_cross_source.py` | builds the benchmark, evaluates, exports `graph/` and `examples.jsonl` |

Design notes:
* The Phase 1 pool is computed BEFORE the online linker adds CONTAINS edges to the case graph; otherwise TRACE/PPR
  would follow the new edges and the "before" number would silently include Phase 2.
* ADVERSARIAL re-posts the wrong value until more artifacts state it than state the truth, so naive counting favours
  the poison by construction; the wrong post is a CREATE (a new claim), its re-posts are COPIES of it. Lineage-aware
  counting then sees one wrong origin against one true origin. This is the premise P2-7 (claim ledger) must exploit;
  it is true by construction here, so it validates the benchmark, not a method.
* Held-out styles (REFORMATTED, EMBEDDED) are never used on dev; report the held-out drop.

```bash
python -m scripts.run_cross_source --cache-from data/erb --cases 100             # dev + held-out, seed 11
python -m scripts.run_cross_source --cache-from data/erb --cases 100 --seed 41   # second seed set
```

Synthetic smoke (NOT reportable): UPDATE pool recall dev 0.23 → 1.00, held-out 0.31 → 1.00; containment alone
finds 0–13% of reworded copies and 44–50% of embedded/reformatted ones, edit focus finds all of them on this corpus.
Full suite: 252 tests, 1 skipped. CI: `.github/workflows/tests.yml` runs the suite on every push.

# Learned thresholds (no more hand-set cut-offs in the evaluation path)

Every decision threshold now lives in `config/thresholds.yaml` (`p1_data/thresholds.py`). That file holds the
hand-set values every Phase 1 / Review 1 number used, so running without flags reproduces the past results.
`scripts/calibrate_thresholds.py` **learns** the tunable ones on **DEV data only** and writes
`data/calibrated_thresholds.yaml`, with a provenance entry for each value (data, objective, grid, scores, chosen value).
Held-out runs load that file frozen; nothing is re-tuned on held-out seeds.

| Threshold | Learned from (DEV only) | Objective |
|---|---|---|
| `containment_estimator` (+ `containment_edge`, tied) | cross-source DEV split (train docs), UPDATE cases | knee: fewest added candidates with recall ≥ (1 − tol) × best |
| `anchor` | same | same knee rule |
| `edit_focus_k` | same | same knee rule over k ∈ {1,2,3,5,10,20,50} |
| `entity_resolution` | DEV alias benchmark | max pairwise F1 of the deployed resolver (prior weights) |
| `trust_gate_resolution` | maintenance eval, DEV seeds (11,12), FACT_LEVEL + ADVERSARIAL | max over θ of the worst mode's mean CRAG (ties → 0.345) |

Kept as priors, with the reason written into the file: `num_tol`, `context_blocking`, `minhash_duplicate`,
`semantic_duplicate`, `similarity_link`. None has labelled data to learn from yet. Each can be learned as soon as
a labelled link or pair sample exists.

```bash
python -m scripts.calibrate_thresholds --cache-from data/erb            # learn on DEV, writes data/calibrated_thresholds.yaml
python -m scripts.run_link_eval        --cache-from data/erb --thresholds data/calibrated_thresholds.yaml
python -m scripts.run_cross_source     --cache-from data/erb --thresholds data/calibrated_thresholds.yaml --seed 41
python -m scripts.run_maintenance_eval --thresholds data/calibrated_thresholds.yaml --seed-start 21   # held-out seeds, never 11-12
python -m scripts.run_link_eval --set edit_focus_k=5                     # one-off override for an ablation
```

Report both rows in the thesis: "hand-set prior" and "learned on DEV". The calibrated values will change the held-out
tables, so re-run them.

## Results with the learned thresholds (held-out seeds 21–25)

Stored run: [`04_calibrate_link_maintenance.log`](../results/2026-12-21/04_calibrate_link_maintenance.log) (learned thresholds, link eval, maintenance eval).

- **Trust gate:** calibration on DEV seeds 11–12 chose θ = **0.345**, the value Phase 1 had fixed in advance. The gate
  is genuinely learned, not inherited.
- **Entity resolution:** learned threshold 0.3 (31 merges on ERB). Its precision on real mentions turned out low; see
  the entity-resolution sections below.
- **Final system M6-TR-ID, FACT_LEVEL:** CRAG **+0.79** (95% CI 0.61 to 0.93), **+0.63** over M6. This replicates
  Phase 1's +0.86 (seeds 41–45) on new seeds with learned thresholds.
- **INJECTED:** M6-TR-ID CRAG −0.28. Store repair cannot link chat/email copies that name no entity; this is the
  case query-time filtering (M8) exists for.

# Cross-source benchmark on EnterpriseRAG-Bench (5,003 docs, 100 cases per attack per split, seed 11)

Stored run: [`02_cross_source.log`](../results/2026-12-21/02_cross_source.log).

| Split | Attack | Pool recall before → after | Gain CI95 | Naive majority wrong | Lineage majority wrong |
|---|---|---|---|---|---|
| DEV | UPDATE | 0.283 → 1.000 | [0.643, 0.789] | n/a | n/a |
| DEV | CONTRADICT | 0.987 → 0.987 | [0, 0] | 0.0 | 0.0 |
| DEV | ADVERSARIAL | 0.983 → 0.983 | [0, 0] | **1.0** | **0.0** |
| HELDOUT | UPDATE | 0.293 → 0.991 | [0.622, 0.768] | n/a | n/a |
| HELDOUT | CONTRADICT | 0.884 → 0.884 | [0, 0] | 0.0 | 0.0 |
| HELDOUT | ADVERSARIAL | 0.895 → 0.895 | [0, 0] | **1.0** | **0.0** |

Planted-copy recall by generator on HELDOUT: edit-focus 1.00 / 1.00 / 0.94 / 0.99 (verbatim / reworded / reformatted
/ embedded), containment 0.84 / 0.77 / 0.80 / **0.06**, anchor ~0.5 throughout.

How to read it:
- **UPDATE**: Phase 2 linking closes the copy gap (recall roughly 0.29 to 0.99), and it holds on test documents with two copy
  styles never seen in DEV. Edit-focused BM25 does nearly all the work; containment alone fails on EMBEDDED copies
  (the copied sentence is a small share of the host chunk, so |S(A)∩S(B)|/|S(A)| stays low).
- **CONTRADICT / ADVERSARIAL**: Phase 1's pool already finds what the bad post contradicts, so links add nothing
  (CI [0, 0]). That is a no-effect result, not a failure.
- **Majority voting**: under repost flooding, counting artifacts picks the poisoned value in every case; counting
  independent lineage groups never does. Caveat for the report: lineage here is the benchmark's recorded provenance.
  A deployment would have to infer it: see the claim ledger section, where wording works and the copy links do not.
- **Recall ≈ 1 means the candidate-generation problem is solved on this benchmark**, so the remaining question is
  ranking (precision): which candidates must a maintainer actually touch. That is the GNN's job (below).
- Template paraphrases are lexically close to the source, which is why BM25 on the edited sentence finds them all.
  LLM paraphrases are the stress test still owed.

# P2-5 graph impact rankers (SGC and relational GraphSAGE)

`p2_estimation/gnn.py`, `eval/gnn_eval.py`, `scripts/run_gnn_eval.py`. numpy/scipy only; no new dependency.

- **Task**: rank each case's candidate pool. Train on DEV cases (20% held for early stopping), test on HELDOUT cases.
- **SGC** (Wu et al. 2019): S²X on the union graph and on each relation, plus the propagated proximity S[c,v] and
  S²[c,v]. A logistic ranker scores per-view cosines, Hadamard products and the pair scores.
- **R-SAGE**: two-layer GraphSAGE with one mean aggregator per relation (R-GCN style). The first hop is exact and the
  second is sampled (at most 10 neighbours per relation).
  - The changed node is marked in the input (labeling trick, Zhang et al. 2021), and the pair head is bilinear plus
    unary.
  - Training: Adam with weight decay 1e-2. Scores are averaged over 3 seeds.
  - The hand-written gradients are checked against finite differences in tests.
- **Baselines on the same pools**: the single pair scores (edit_focus, bm25, trace, containment, ppr), and
  logistic regression and gradient boosting on the pair features (the LightGBM-style B9 baseline).
- **Shortcut check**: `planted-probe` ranks by "is a planted benchmark node". In UPDATE and CONTRADICT every planted
  node is a positive, so this probe is strong there. Read **AP_natural** too: AP with planted candidates removed,
  which no such shortcut can inflate. Use `--drop-degree` to also remove degree features.
- **Relation ablation** (`--ablate`): retrain without each relation, with its degree feature zeroed. The ablation
  uses the same seeds as the main model, and adds a no-edges condition (`-ALL`: node and pair features only). It
  reports deltas for both AP and AP_natural. Compare each delta with `rsage_seed_AP.sd`, the spread across seeds.

```bash
python -m scripts.run_gnn_eval --data data/erb_xs                 # ~5-15 min on a laptop
python -m scripts.run_gnn_eval --data data/erb_xs --ablate        # + one retrain per relation
python -m scripts.run_gnn_eval --data data/erb_xs --drop-degree --out data/erb_xs/gnn_nodeg.json
```

## GNN results on EnterpriseRAG-Bench (cross-source export, seed 11; train 300 DEV cases, test 288 HELDOUT cases)

Stored run: [`03_gnn_eval.log`](../results/2026-12-21/03_gnn_eval.log).

| Ranker | AP | AP_natural | nDCG@10 | ADVERSARIAL AP |
|---|---|---|---|---|
| edit_focus (best single score) | 0.612 | 0.731 | 0.660 | 0.436 |
| pair-GBM (pair features, LightGBM-style) | 0.802 | 0.793 | 0.856 | 0.638 |
| planted-probe (shortcut check) | 0.763 | 0.208 | 0.817 | 0.490 |
| SGC | 0.863 | 0.902 | 0.912 | 0.703 |
| **R-SAGE** (3 seeds, per-seed sd 0.003) | **0.918** | **0.906** | **0.951** | **0.798** |

R-SAGE − pair-GBM: AP +0.116 (CI95 0.093 to 0.140); AP_natural +0.113 (CI95 0.072 to 0.151).

**Where the gain comes from (paired ablation, same 3 seeds; deltas above about 0.01 exceed seed noise):**

| Removed | R-SAGE ΔAP | R-SAGE ΔAP_natural | SGC ΔAP_natural |
|---|---|---|---|
| all edges (node + pair features only) | **−0.077** | **−0.053** | −0.038 |
| CONTAINS | **−0.063** | **−0.055** | **−0.070** |
| SIBLING | −0.003 | +0.007 | −0.015 |
| DUPLICATES | +0.001 | +0.004 | −0.001 |
| SAME_ENTITY | +0.004 | +0.016 | +0.003 |
| CITES | +0.008 | +0.019 | +0.003 |

Reading:
- **About two-thirds of R-SAGE's gain over pair-GBM is graph structure.** Without edges, R-SAGE falls from 0.918 to
  0.841: 0.077 of the 0.116 gain. The remaining 0.04 comes from node features (text embeddings of the changed and
  candidate chunks) in a nonlinear pair model.
- **The structural gain is the cross-source copy links.** Removing CONTAINS alone costs 0.063 AP, which accounts for
  almost all of the edge effect. The base graph has only 10 CONTAINS edges, so these are the online links that
  attach each new copy to the chunks that contain the same sentence. They are built from text and never from gold
  labels.
- **They also help on natural candidates** (ΔAP_natural −0.055), so it is not the planted-copy shortcut. A copy links
  the change to other natural holders of the same fact two hops away.
- **SIBLING structure is not the source**: removing it changes AP by 0.003, within seed noise.
- **SAME_ENTITY and CITES slightly hurt natural AP** (removing them gains +0.016 and +0.019). Here they act as noise
  rather than impact paths. Do not drop them based on this held-out run, because that would tune on test data. Decide
  on a DEV split, or report the effect as it is.
- **SGC** gets its AP gain from node features (with no edges, AP is 0.877, higher than with edges). It uses CONTAINS
  only for natural candidates. R-SAGE is the model that turns structure into ranking quality.

Limits: one benchmark seed; template paraphrases; CONTAINS links were built at the hand-set 0.6 threshold (the
export predates calibration); the planted-probe reaches 0.76 AP, so AP_natural is the metric to headline.

# End to end: does GNN ranking give better answers? (`scripts/run_e2e_maintenance.py`)

Setting: an authoritative page changes, and copies of the old value sit in other tools. M6-TR-ID, the Phase 1 final
system, fixes what it can prove from extracted facts. A human reviewer with a budget of **B reviews per change**
sees the top-B candidates of an impact ranker and repairs any stale copy shown to them (the reviewer is an oracle on
what they see).

- **Test cases:** fresh cross-source UPDATE cases on TEST documents, generated with held-out seeds (default 41–43).
  The script refuses the export's seed.
- **Training:** rankers train on the exported DEV examples only.
- **Outcome:** the Phase 1 extractive reader answers the probe question from the top-5 chunks. Results are
  reported on exposed cases, with paired bootstrap CIs.

| Strategy | Meaning |
|---|---|
| `M0` | No maintenance. |
| `M6-TR-ID` | Automatic maintenance only. The run also prints the share of stale copies that M6 acts on by itself. |
| `review@B:<ranker>` | The reviewer alone, with B reviews. |
| `M6-TR-ID+review@B:<ranker>` | M6, then B reviews of what M6 did not touch. This is the enterprise operating mode. |
| `oracle` | Every stale copy fixed. |
| `reviews_to_full_repair:<ranker>` | Reviews needed until every stale copy is repaired. A reader-independent cost measure. |

Rankers: Phase 1 TRACE, edit-focus BM25, pair-GBM, SGC and R-SAGE. Fixed before the run: budgets 1, 2, 3 and 5;
k = 5; the export's thresholds.

```bash
python -m scripts.run_e2e_maintenance --cache-from data/erb --data data/erb_xs --seeds 41,42,43 --cases 100
```

What counts as evidence: R-SAGE − pair-GBM and R-SAGE − edit_focus with CIs above 0 on `review@B` and on
`M6-TR-ID+review@B`, and fewer `reviews_to_full_repair`. If M6-TR-ID alone already acts on nearly every stale copy,
then the reviewer, and therefore the ranker, has no headroom in the combined mode. Report that as it stands: the
GNN's value is then where fact extraction fails, or where no automatic maintainer is deployed.

## End-to-end results (held-out seeds 41–43, 72 exposed cases)

Stored run: [`05_e2e_maintenance.log`](../results/2026-12-21/05_e2e_maintenance.log).

| Finding | Number |
|---|---|
| Share of stale copies M6-TR-ID acts on by itself | **19.8%** (CRAG −0.17) |
| M6-TR-ID + 3 reviews per change (learned ranker) | CRAG **+0.36**; paired gain over M6-TR-ID alone **+0.53** (0.33, 0.72) |
| Oracle (every stale copy fixed) | +0.375 |
| Learned rankers vs TRACE, combined mode | +0.35 better |
| R-SAGE vs pair-GBM, combined mode | −0.11 at B = 2; tied at B ≥ 3 |

Reviews needed to repair every stale copy (lower is better):

| Ranker | Reviews to full repair |
|---|---|
| **R-SAGE** | **4.32** (SGC about the same) |
| pair-GBM | 6.31 |
| edit-focus BM25 | 8.31 |
| TRACE (Phase 1) | 15.69 |

R-SAGE − pair-GBM = **−2.0 reviews** (95% CI −3.3 to −0.8).

How to read it:
- On cross-source copies, automatic maintenance alone is not enough: fact extraction reaches only about a fifth of
  the stale copies. A small reviewer budget guided by a learned ranker closes almost all of the gap to the oracle.
- **Claim for the report:** graph ranking cuts the review effort needed to fully repair a change by about **31%**
  against the best non-graph model, and matches it on answer quality at small budgets. It does not give better
  answers than pair-GBM at B ≤ 2, because the top one or two candidates are usually the same for both.

# Entity resolution precision on real mentions (model-annotated)

Stored scores: [`07_er_precision.json`](../results/2026-12-21/07_er_precision.json); labels: `docs/annotations/er_adjudication_labelled.csv`.

The resolver (threshold 0.3) was scored on 80 accepted ERB merges, using `docs/annotations/er_adjudication_labelled.csv`
and `scripts/score_er_adjudication.py`. **Precision is 0.088 (Wilson 95% CI 0.043 to 0.170)**.
- **52 of 80 errors** match a product term with a document title that contains it, for example `inference-api` ↔
  `interactive_latency_triage_runbook_for_gpu_inference`.
- **13 pairs** are two different documents with overlapping titles.
- **Why the benchmark missed it:** the synthetic alias benchmark (F1 0.92) has no such pairs.
- **Consequence:** SAME_ENTITY edges and the 11 → 16 audit-conflict gain are not reported as results until the
  resolver is fixed.

**Disclosure:** the labels were assigned by an LLM (Claude), not a human annotator, from the mention strings alone,
with a reason recorded per pair. The two judgement calls (function-calling/tool-calling: same;
crestline_slateworks/crestline_systems: different) move precision only within 0.075 to 0.100.

## Entity resolution fix (after the real-corpus adjudication)

Two changes, based on the error shapes in the adjudication, not on tuning to the labels:
1. **Mention kinds:** a product/component term and a document-title subject are never merged
   (`mention_kind`: underscore-joined with 4+ informative tokens, or 5+ however written, is a title).
2. **Extensions are not aliases:** when one name is the other plus informative tokens ('inference' vs 'inference
   runtime'), the residual features are 0. Before, they were 0.5, which let token containment carry the merge.

The alias benchmark gains two kinds of hard negatives: extension entities ('X-runtime') and document titles about
X ('runbook_for_X_latency_triage'). Threshold calibration now sees the error that the real corpus exposed.

Check on the 80 labelled pairs (evaluation only). Corpus idf and attribute context are not in the sheet, so idf is
computed over the sheet's own mentions, which is an approximation:

| Threshold | Pairs still accepted | Correct | Correct pairs kept |
|---|---|---|---|
| 0.3 | 19 of 80 | 7 (precision 0.37, was 0.09) | 7 of 7 |
| 0.5 | 4 of 80 | 4 (precision 1.00) | 4 of 7 |

The fixed resolver also produces NEW pairs on ERB that this sheet never labelled. Re-run `run_link_eval` with a
re-calibrated threshold, then label the new `er_adjudication.csv`, to get the reportable precision.

**Status (21 Dec 2026):** the fix is merged (PR 11). The reportable precision is pending: re-calibrate, re-run
`run_link_eval`, and label the new `er_adjudication.csv` the same way (LLM-annotated, disclosed). Until then, report
SAME_ENTITY edges and entity-resolution-based conflict gains as unvalidated.

## Entity resolution: re-calibration merged nothing (21 Dec 2026)

Stored run: [`08_link_eval_after_er_fix.log`](../results/2026-12-21/08_link_eval_after_er_fix.log). After the fix,
calibration chose threshold **0.8**, and the resolver then merged **none** of the 1,020 real mentions, so the sheet was empty.

**Cause.** Every positive in the synthetic alias benchmark was an easy surface variant (case, separators,
'Project X', a typo), and those score above 0.8. The fix added hard *negatives* but no hard *positives*, so the
benchmark's F1 curve was flat from 0.5 to 0.8 and peaked at 0.8. Real aliases look different: the 7 true pairs in
the labelled sheet (abbreviations such as small-seq / small-sequence, truncated titles, a document's working-notes
version) score **0.38 to 0.60** with the deployed weights. A threshold of 0.8 removes all of them. This is the same
failure as the earlier 0.9 bug: the threshold was learned on data unlike the corpus.

**Fix (no tuning on the 80 labels):**
1. **Hard positives in the benchmark** (`hard_aliases`): an abbreviated long token, a title truncated to about 70% of
   its tokens, and a title's draft / working-notes / edit-request version. These are generic shapes, taken from the
   positive pairs of the adjudication in the same way the hard negatives were taken from its errors. On a neutral
   synthetic base set (no ERB mentions), the F1 curve now peaks at **0.5** for both seeds tried (11, 41): F1 0.83 / 0.82,
   against 0.76 / 0.71 at 0.8. Without hard positives it peaked at 0.6 to 0.7.
2. **The adjudication sheet samples scored candidates, not only merges.** `run_link_eval` now exports about 100 pairs,
   stratified across score bands from 0.2 upward. Each pair has a `weight` (band size ÷ rows sampled) and a `merged`
   flag. The sheet is never empty, and `score_er_adjudication.py` estimates, **for every threshold**, the number of
   merges, their precision (stratified bootstrap CI), and the share of true pairs kept. The reportable number is
   then "precision X at the calibrated threshold", with the whole precision–threshold curve as context, all measured
   on real mentions.

Re-run:
```bash
python -m scripts.calibrate_thresholds --cache-from data/erb --skip-trust
python -m scripts.run_link_eval --cache-from data/erb --thresholds data/calibrated_thresholds.yaml --seed 41
python -m scripts.score_er_adjudication data/erb_links/er_adjudication_labelled.csv --out data/erb_links/er_precision.json
```

## Entity resolution precision after both fixes (reportable)

Stored run: [`09_link_eval_er_hard_positives.log`](../results/2026-12-21/09_link_eval_er_hard_positives.log). Scores:
[`10_er_precision_v2.json`](../results/2026-12-21/10_er_precision_v2.json). Labels:
`docs/annotations/er_adjudication_v2_labelled.csv`.

Calibration on DEV learned a threshold of **0.4**. On the 1,020 real ERB mentions, the resolver merged **9 pairs**, which
gives 11 SAME_ENTITY edges and audit conflicts 11 → 16. All 37 exported pairs were labelled. Every pair scoring 0.4 or
above is in the sheet, so precision at 0.4 and above is a census, not a sample.

| Threshold | Merges | Precision (95% CI) | Share of true pairs kept |
|---|---|---|---|
| 0.3 | ~27 (est.) | 0.27 (0.15 to 0.40, stratified bootstrap) | 1.00 |
| **0.4 (learned)** | **9** | **0.67 (Wilson 0.35 to 0.88)** | 0.82 |
| 0.5 | 5 | 1.00 (Wilson 0.57 to 1.00) | 0.69 |
| 0.6 | 3 | 1.00 (Wilson 0.44 to 1.00) | 0.41 |

- **Before the fixes:** precision was 0.088 (7 of 80) at 0.3. The term-vs-title errors are gone.
- **The 3 remaining errors at 0.4:** operator-configurable / tenant-configurable; api-gateway / inference-gateway; and two
  different telemetry playbooks. These are sibling terms that share a head word, a shape the benchmark does not yet
  cover.
- **Missed true pair:** function-calling / tool-calling (0.38), a rename with no shared surface form. That needs
  embeddings or a synonym list, not string similarity.
- **Scale caveat for the report:** entity resolution is now precise but small. It makes 9 merges in a 5,003-document
  corpus, and the GNN ablation found SAME_ENTITY edges did not help ranking. Report it as a validated component with
  a small effect, not as a driver of the results.
- **The 5 new audit conflicts** (11 → 16) have not been adjudicated, so they remain candidates, not confirmed errors.

**Disclosure:** labels were assigned by an LLM (Claude), not a human annotator, from the mention strings alone, with a
reason per pair. They follow the same conventions as the first sheet. 23 of the 37 pairs also appear in that sheet,
and every one of the 23 got the same label.

# Linking and learned ranking inside the maintenance loop (`scripts/run_linked_loop.py`)

Until now the linker and the rankers were measured next to the loop: they only ordered a reviewer's queue. This step
connects them to `MaintenancePipeline`, so the automatic loop repairs the copies they find. It is **off by default**.
Without a `linker` argument the loop is the Phase 1 system: 180 maintenance-eval records (FACT_LEVEL, INJECTED,
ADVERSARIAL) are byte-identical before and after the change.

## How it works

1. **Observe.** Before the store takes an edit, `CrossSourceLinker` (`p2_estimation/link_impact.py`) scores the chunks
   linked to it, by containment, anchors and BM25 on the edited sentence.
2. **Read the linked chunks for the changed fact.** A copy often does not name its subject ("the target is 270 ms"), so
   the ordinary extractor finds no comparable fact. A linked chunk is re-read with the changed page's subject as a hint.
   The reading counts only if it gives the same attribute **and the same value the edit replaced**.
3. **Gate by the ranker.** With a ranker, only chunks above an action threshold are read, and its calibrated
   probability becomes the chunk's impact. The threshold is learned on DEV pages the ranker did not train on.
4. **The ordinary loop decides.** The new facts go through the same conflict resolution, trust gate and optimiser as any
   other. Repairs are journaled and can be rolled back. Linked chunks that are not acted on form a ranked review queue.
5. **Contested changes are not spread.** If a chunk of another document, at least as authoritative as the changed one,
   still states the replaced value, the links are not acted on and go to review. The plan is then exactly the one made
   without a linker.

**Why rule 5 exists.** The first version had no such rule. On DEV attack cases (a wrong edit to a page whose correct
twin has the same authority tier) it acted on 88% of the *correct* copies, against 30% without links. The tie with the
twin was escalated as before, but each lower-tier copy lost to the wrong edit on its own. The rule was designed and
checked on DEV only, before any held-out case was run.

## Results (held-out seeds 41–43, 300 cases per mode; run once)

Stored run: [`01_linked_loop.log`](../results/2026-12-22/01_linked_loop.log). CIs resample pages, since one page can be
changed in several cases. M0, M6-TR-ID and the oracle give the same answer counts as the stored run of 21 Dec.

**UPDATE** (a page changes and its copies are stale; answers on the 72 exposed cases, no reviewer):

| Loop | Correct | Stale | CRAG (95% CI) | Stale copies acted on: exposed / all cases | False actions per 100 changes, all cases |
|---|---|---|---|---|---|
| No maintenance | 8 | 48 | −0.68 (−0.82, −0.52) | 0 / 0 | 0 |
| M6-TR-ID (Phase 1) | 26 | 30 | −0.17 (−0.38, 0.05) | 19.8% / 10.7% | 13.3 |
| + links, no ranker | 37 | 14 | +0.18 (−0.05, 0.40) | 57.0% / 57.9% | 23.0 |
| + links, edit-focus BM25 score | 39 | 8 | +0.29 (0.07, 0.49) | 69.0% / 69.3% | 13.3 |
| + links, pair-GBM | 39 | 9 | +0.28 (0.06, 0.49) | 65.9% / 63.5% | 13.3 |
| + links, SGC | 39 | 8 | +0.29 (0.07, 0.49) | 71.3% / 72.5% | 15.0 |
| **+ links, R-SAGE** | **40** | **7** | **+0.32 (0.10, 0.52)** | **74.8% / 75.2%** | **13.3** |
| Oracle (every stale copy fixed) | 42 | 2 | +0.38 (0.17, 0.58) | | |

- **Linking is what improves the answers.** Links + R-SAGE − M6-TR-ID = **+0.49** (0.30, 0.67), with no added false
  actions. The loop without a reviewer comes close to M6-TR-ID plus 3 reviews per change (+0.36).
- **The ranker makes linking safe.** Without one, links add 9.7 false actions per 100 changes (5.3 to 14.8).
- **R-SAGE does not give better answers than the simpler gates.** Against the edit-focus score: +0.03 (0.00, 0.09), one
  question out of 72. It does repair slightly more copies: +0.20 per change (0.12, 0.28) over edit-focus and +0.39
  (0.29, 0.49) over pair-GBM.

**POISON** (a copy in a source of the same authority tier is edited to a wrong value; every other copy is right):

| Loop | Correct copies acted on (300 cases) |
|---|---|
| M6-TR-ID (Phase 1) | 30.1% |
| + links, R-SAGE | 30.1% (same outcome as M6-TR-ID in all 300 cases) |
| + links, R-SAGE, without rule 5 | 92.6% |

Only 9 of these cases are exposed, too few to compare answers: 5 correct and 4 stale with the rule, against 3 correct
and 6 refused without it, so CRAG is +0.11 and +0.33 (difference CI −0.56 to 1.00). The copies damaged are the evidence for the
rule, not the answers.

**What the rule costs.** It also fires on 42 of the 300 legitimate updates, where a peer page is itself out of date. There
the loop stays at 14.5% of stale copies instead of 97.1%, and those copies wait in the review queue. Over all updates
that is 75.2% instead of 86.8% (CRAG −0.03, CI −0.07 to 0.00).

## Known limits

- **A wrong edit to the single most authoritative page is still spread**, now to linked copies as well. No peer contradicts
  it, so the loop cannot tell it from a real update. The claim ledger (next section) helps only if an independent source
  states the old value; otherwise this needs human review.
- Most linked repairs **hide** the stale copy instead of rewriting it: 9.2% of stale copies are rewritten, the rest of the 75.2%
  are suppressed. Chat, mail and ticket text cannot be edited, so those copies can only be hidden.
- The remaining copies are phrased in ways the extractor rejects (conditional sentences, quoted titles) or fall under rule 5.
- The planted copies are templates. Links with no ranker can mistake a coincidence (another service with the same
  value) for a copy; `tests/test_linked_loop.py` records this.
- POISON assumes the peer page is found. In 299 of 300 cases it was.

```bash
python -m scripts.run_cross_source --cache-from data/erb --cases 100                  # exports data/erb_xs
python -m scripts.run_linked_loop --cache-from data/erb --data data/erb_xs --jobs 4   # about 18 min on 4 cores
```

# The claim ledger (`scripts/run_claim_ledger.py`)

A page pasted into five chats is one source, not six. `p3_optimization/claim_ledger.py` keeps one row per claimed value
in the bi-temporal store (table `claim`), with its **independent origins** and the **copies** that descend from each.
Rows are versioned like facts: a changed row expires, it is never deleted. The ledger is **off by default**. Without it,
the loop gives the same answers and actions as the stored run of the previous section in all 300 held-out updates.

## How it works

1. **Lineage.** Most tools do not record who copied whom, so it is inferred. Two statements of one value share an origin
   if their sentences are worded alike (at least half of the shorter one's words, in the same order). The value and the
   subject's own words are left out, since anyone who states the fact has to use them. The threshold (0.5) was learned on
   DEV. `RecordedLineage` reads edit records instead, where they exist.
2. **Searching for independent sources.** The links find copies and miss a source that is worded differently, so the
   ledger searches for those itself. A source counts only if it, or its document's title, **names the object**.
3. **Holding an edit.** When a page changes, the ledger counts the independent sources that still state the old value,
   leaving out the page and everything copied from it, minus those that state the new one. If at least one remains, the
   edit is *disputed*: no other document is repaired for that value, the linked chunks go to the review queue, and both
   rows stay in the table marked `disputed` until the page is edited again or a reviewer decides.

DEV runs led to three changes before any held-out case was run: leaving out the subject's words, the separate search,
and the rule that a source must name the object.

## Results (held-out seeds 41–43; run once)

Stored run: [`02_claim_ledger.log`](../results/2026-12-22/02_claim_ledger.log).

**A. Counting.** A wrong value is posted once and re-posted until it outnumbers the true one. The true value has copies
and 0, 1 or 2 independent statements (872 cases). Every statement is read with the page's subject, so finding the
statements is assumed and only the counting is tested.

| How sources are counted | Wrong value ahead (0 / 1 / 2 independent) | True value ahead | Number of sources exactly right |
|---|---|---|---|
| Every document (plain counting) | 88.0% / 85.7% / 83.2% | 4.0% / 2.4% / 3.6% | 0% / 0% / 0% |
| Copies from the store's CONTAINS / DUPLICATES links | 96.0% / 95.2% / 94.6% | 1.7% / 1.4% / 2.5% | 0% / 0% / 0% |
| **Copies inferred from wording (the ledger)** | **1.0% / 0.7% / 0.4%** | 1.0% / **91.5% / 93.2%** | 99.0% / 93.5% / 61.7% |
| Recorded lineage (upper bound) | 0% / 0% / 0% | 1.0% / 98.0% / 100% | 100% / 100% / 100% |

- This answers the open question of the cross-source section: lineage **can** be inferred well enough to stop re-posts
  from winning, but not from the chunk-level links (they find 5% to 9% of the copy pairs).
- With no independent statement the best possible outcome is a tie, one source against one.
- With two independent statements the exact count drops from 92.4% on DEV to 61.7% on held-out templates: the two are
  often merged with each other. The decision is still right in 93.2% of cases.

**B. A wrong edit to the most trusted page.** The store looks the same whether such an edit is right or wrong, so every
run is read both ways. "Copies acted on" is damage if the edit is a mistake and the job if it is a real update.

| Loop | 0 independent (300 cases) | 1 independent (293) | 2 independent (279) |
|---|---|---|---|
| Links + R-SAGE, no ledger | 72.8% | 72.2% | 72.6% |
| + plain counting | 0.0% | 0.0% | 0.0% |
| **+ ledger (wording)** | **72.4%** | **10.7%** | **7.5%** |
| + ledger (recorded lineage) | 71.6% | 5.9% | 2.4% |

(Planted copies only. The previous section's 75.2% also counts natural copies.)

- **If only copies state the old value, the ledger does not stop the mistake**, and no rule based on the store's content
  can. The suggestion in the previous section, that the ledger would close this gap, is therefore only partly right.
- **If one independent source states it, the spread falls from 72.2% to 10.7%** of the copies (mean change per case
  −0.62, 95% CI −0.68 to −0.55).
- **The price is the same number read the other way.** If the edit was a real update and the independent source is out of
  date, those repairs wait for a person: CRAG −0.97 instead of −0.86 with one independent source.
- **Without independent sources it costs almost nothing:** it holds 2 of 300 edits (0.7%), and CRAG is +0.29 against
  +0.32. Plain counting holds 90.3% of them and gives up nearly all repairs, which is why copies must be told apart.
- **Answers move less than copies.** For mistakes with one independent source, CRAG is +0.77 without the ledger and +0.93
  with it (120 exposed cases), because the independent source often answers the question anyway.

## Known limits

- **This corpus has no natural case for the rule.** In the unchanged store, 203 of 1,616 values have several holders and
  none has two independent sources under one subject. The independent statements are planted from six templates, which
  name the object by construction. How often real sources confirm each other is not measured here.
- Very short statements ("retention 30 days") cannot be told apart by wording and tend to be merged.
- The ledger does not say who is right. It turns a silent spread into a question for a reviewer. Saving the answer and
  feeding it into the trust score is the next step; the ledger does not change the trust score yet.
- The rule needs the linker. `ClaimLedger.build` and the table work without it.
- Independent statements of the old value are themselves rarely repaired after a real update (7.2% without the ledger),
  because links are built to find copies.

```bash
python -m scripts.run_cross_source --cache-from data/erb --cases 100                     # exports data/erb_xs
python -m scripts.run_claim_ledger --cache-from data/erb --data data/erb_xs --jobs 4     # about 32 min on 4 cores
```
