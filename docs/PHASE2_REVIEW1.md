# Phase 2 — Review 1 increment: cross-source linking (M3) and entity resolution (M4)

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
