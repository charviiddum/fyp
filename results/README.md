# Stored experiment runs

Every number reported in `README.md`, `docs/PHASE2_REVIEW1.md` and `docs/SECOND_CORPUS.md` should trace back to a
run stored here. `data/` is git-ignored (corpora, caches, large per-case files), so each run is kept as:

- `results/<date>/NN_<name>.log`: the console output, with a header giving the command, machine, code version and
  where the full outputs were written;
- `results/<date>/outputs/<data sub-path>/`: the small summary files (JSON/CSV/YAML), copied by
  `python -m scripts.collect_results`, with `MANIFEST.json` recording the git commit and a checksum per file.

## How to store a new run

```bash
mkdir -p results/$(date +%F)
python -m scripts.run_e2e_maintenance ... 2>&1 | tee results/$(date +%F)/e2e_maintenance.log
python -m scripts.collect_results                  # copies data/*/ summaries into results/<today>/outputs/
git add results && git commit -m "Results $(date +%F)"
```

Commit or stash code changes first, so that `MANIFEST.json` records a clean commit.

## 2026-12-21 (ERB 5,003-doc subset and WixQA, run on charvi's laptop)

The logs were pasted into the project chat. The exact local commit was not recorded, so each header gives the last
`main` commit at the time of the paste. The summary JSON files are not stored yet: run
`python -m scripts.collect_results --date 2026-12-21` on the machine that ran them, then commit.

| Log | What it supports |
|---|---|
| [`01_link_eval_handset.log`](2026-12-21/01_link_eval_handset.log) | Linking with hand-set thresholds: recall 0.33 → 0.92 (verbatim), 0.31 → 0.91 (paraphrased); 16 ER merges; audit conflicts 11 → 16. Superseded by 04. |
| [`02_cross_source.log`](2026-12-21/02_cross_source.log) | Cross-source benchmark: UPDATE pool recall 0.29 → 0.99 held-out; naive majority 100% wrong vs lineage 0%; containment on EMBEDDED 0.06. Also the GNN dataset export. |
| [`03_gnn_eval.log`](2026-12-21/03_gnn_eval.log) | GNN: R-SAGE AP 0.918 vs pair-GBM 0.802 (+0.116, CI 0.093 to 0.140); paired edge ablation (no edges −0.077, −CONTAINS −0.063). |
| [`04_calibrate_link_maintenance.log`](2026-12-21/04_calibrate_link_maintenance.log) | Learned thresholds (trust gate 0.345, ER 0.3); linking 0.35 → 0.95 / 0.33 → 0.96; M6-TR-ID FACT_LEVEL +0.79 (0.61, 0.93) on held-out seeds 21–25; INJECTED −0.28. ER numbers are from the resolver before the PR 11 fix. |
| [`05_e2e_maintenance.log`](2026-12-21/05_e2e_maintenance.log) | End to end: M6-TR-ID acts on 19.8% of stale copies; +3 reviews → +0.36 vs oracle +0.375; reviews to full repair 4.32 (R-SAGE) vs 6.31 (pair-GBM). |
| [`06_wixqa.log`](2026-12-21/06_wixqa.log) | WixQA (real Wix Help Center text), seeds 11–15: M6 − M0 +0.88 (0.71, 1.05) FACT_LEVEL, +0.26 (0.13, 0.41) INJECTED. |
| [`07_er_precision.json`](2026-12-21/07_er_precision.json) | ER precision on 80 real merges, old resolver: 0.088 (Wilson 0.043 to 0.170). Labels in `docs/annotations/er_adjudication_labelled.csv` (LLM-annotated, disclosed). |
| [`08_link_eval_after_er_fix.log`](2026-12-21/08_link_eval_after_er_fix.log) | Re-calibration after the resolver fix chose ER threshold 0.8 and merged nothing (0 SAME_ENTITY edges, audit conflicts 11 → 11). Linking recall unchanged. Cause and fix in PHASE2_REVIEW1. |
| [`09_link_eval_er_hard_positives.log`](2026-12-21/09_link_eval_er_hard_positives.log) | After PR 16: ER threshold learned at 0.4; 9 merges among 1,020 mentions; 37 scored pairs exported. |
| [`10_er_precision_v2.json`](2026-12-21/10_er_precision_v2.json) | **Reportable ER precision on real mentions:** 6 of 9 merges correct at 0.4 = 0.67 (Wilson 0.35 to 0.88); 5/5 at 0.5. Labels in `docs/annotations/er_adjudication_v2_labelled.csv` (LLM-annotated, disclosed). |

## 2026-12-22 (ERB 5,003-doc subset, run in a cloud container on a clean commit)

| Log | What it supports |
|---|---|
| [`01_linked_loop.log`](2026-12-22/01_linked_loop.log) | Linking and R-SAGE inside the automatic loop: UPDATE stale copies acted on 19.8% → 74.8% (exposed cases), CRAG −0.17 → +0.32 (paired +0.49, CI 0.30 to 0.67); POISON same as M6-TR-ID in all 300 cases. Outputs in `2026-12-22/outputs/erb_loop/`. |
| [`02_claim_ledger.log`](2026-12-22/02_claim_ledger.log) | Claim ledger: re-posted wrong value ahead in 83% to 88% of attacks by plain counting, 0.4% to 1.0% with lineage inferred from wording. A wrong edit to the most trusted page reaches 72.2% → 10.7% of the copies if one independent source contradicts it, 72.8% → 72.4% if none does. Outputs in `2026-12-22/outputs/erb_ledger/`. |

Phase 1 runs (before this folder existed) are summarised in `docs/RESULTS.md`, which `scripts/make_report_tables.py`
generates from the saved run outputs; those raw outputs are not in the repository.
