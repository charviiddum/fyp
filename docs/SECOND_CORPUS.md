# Second corpus: WixQA and the GitLab Handbook

EnterpriseRAG-Bench (ERB) is LLM-generated, and all of its change events come from our mutation engine. Two adapters test the system on **real** company text:

| | WixQA | GitLab Handbook |
|---|---|---|
| What | 6,221 Wix Help Center articles + 400 human / real-dialogue questions | GitLab's public company handbook, with its git history |
| Source | Hugging Face `Wix/WixQA` (arXiv:2505.08643) | `gitlab.com/gitlab-com/content-sites/handbook` |
| Licence | MIT | Content CC BY-SA 4.0 (attribute GitLab); code MIT |
| Download | ~60 MB | ~600 MB blob-limited clone (history from 2023-01) |
| Changes | planted by the mutation engine (as on ERB) | **real** value replacements from commits |
| Answers | does the result hold on real text? | does it hold on real changes? |

## How to run

```bash
# WixQA
python -m scripts.build_wixqa_cache                                            # -> data/wixqa/
python -m scripts.run_erb_audit --from-cache --cache-from data/wixqa --out data/wixqa --e1-cases 100
python -m scripts.run_maintenance_eval --cache-from data/wixqa --out data/wixqa_eval --seeds 5
python -m scripts.run_native_qa --cache-from data/wixqa --out data/wixqa_qa

# GitLab Handbook
git clone --shallow-since=2023-01-01 --filter=blob:limit=512k --no-checkout --single-branch \
    https://gitlab.com/gitlab-com/content-sites/handbook.git data/gitlab-handbook
python -m scripts.build_handbook_cache --repo data/gitlab-handbook --t0 2025-05-01 --t1 2026-12-20   # -> data/ghb/
python -m scripts.run_real_history_eval --cache-from data/ghb --out data/ghb_eval
```

`KGEVO_CORPUS` selects an extraction profile (`p2_estimation/corpus_profiles.py`). A cache folder switches its own profile on: `load_documents_jsonl` reads it from `subset_plan.json`, and a clashing `KGEVO_CORPUS` is an error. ERB caches have no profile, so extraction there is unchanged. For the Handbook, the profile is chosen when the cache is built (`--profile handbook` or `handbook_lines`). The line-fact results below need `--profile handbook_lines --windows …`; the default builds the typed, single-window cache.

Choose T0 at least ~4 months after the clone's `--shallow-since` date: a shallow clone's first-parent chain starts later than the date given. The handbook repository only received most pages from 2024 onwards (2,620 pages in Dec 2023, 3,146 in Feb 2024), so T0 should not be before 2024-02.

## Declared assumptions (state these in the report)

* **WixQA source tiers.** Article → `confluence` (tier 1), known issue → `jira`, feature request → `linear` (tier 3). This reuses `config/erb`.
* **Handbook source.** Every page → `confluence` (tier 1). GitLab declares the handbook its single source of truth, and it is a single system. INJECTED / adversarial modes still plant Slack/Gmail copies.
* **Extraction profiles** add attributes only (WixQA: plan price, fees, refund/trial windows, payout and processing times, item limits; Handbook: ticket SLAs, leave, notice, probation, expense limits, approval thresholds, deadlines, compensation). They were written from domain vocabulary **before** any maintenance or E1 run. The only number checked while writing them was fact yield. Do not edit them after seeing results.
* **Real cases (Handbook).** A commit's replaced lines are paired, and a typed (subject, attribute) whose value differs is one real replacement. The case applies the author's own edit to the T0 chunk. If the line was reworded since T0 but T0 states the same old value as the same fact, the edit is applied at that fact's span (`REAL_EDIT_REBASED`). Gold copies are the ERB FACT_LEVEL rule **plus history copies**: other pages where the same attribute was replaced by the same old → new values, in the same commit or later.

## Results (first runs, 2026-12-21)

### WixQA: the headline result replicates on real text

Extraction with the ERB vocabulary finds **38 typed facts in 6,216 articles**. With the `wixqa` profile it finds **250**. In a random sample of 14 accepted facts, all were real policy values; one had the wrong unit (`$0.15 CAD` read as USD). Runs without the profile are **not valid**. With only 38 facts, FACT_LEVEL has a pool of 6 facts, and the same cases repeat across seeds. A WixQA cache now switches the profile on by itself (from `subset_plan.json`).

Maintenance eval, **5 seeds (11–15)**, 30 cases per mode per seed, BM25 top-5, extractive reader:

| Mode (exposed cases) | M0 CRAG | M6 CRAG | M6 − M0 paired (95% CI) | answers M0 → M6 (correct / stale / refused) | M6 cost / M1 cost |
|---|---|---|---|---|---|
| FACT_LEVEL (n = 84) | −0.60 | **+0.29** | **+0.88 (0.71, 1.05)**, p < 0.001 | 17/63/0 → 38/8/32 | 3.8 / 6,804 |
| INJECTED (n = 69) | +0.13 | **+0.39** | **+0.26 (0.13, 0.41)**, p < 0.001 | 32/21/14 → 37/7/22 | 1.9 / 6,804 |

* **Same pattern as ERB.** Reindexing in any form (M1, M2, M4) and append-only merging (M3) equal or trail M0. Store repair is the only thing that removes stale answers (FACT_LEVEL 63 → 8). The size is close to ERB's (+0.77 there, +0.88 here).
* **Most of M6's gain on FACT_LEVEL is refusals, not repaired answers.** 32 of 84 cases end refused: M6 invalidates stale copies more often than it can rewrite them. This is the increment-5 pattern on ERB, before intra-document propagation (M6-TR-ID) turned suppressions into rewrites. Running the final M6-TR-ID ablation on WixQA would test whether that transfers.
* **Threshold baseline:** M5 recovers about a third of the gap (−0.31). M6 − M5 = +0.60 (0.45, 0.75). The increment-6 formulation is weaker (M6 − M6-v1 = +0.11, (0.04, 0.19)).
* **Query-time filtering is complementary only weakly here.** On INJECTED, M7 = +0.16 vs M0 +0.13, and M8 − M6 = +0.03 (n.s.). On ERB, M8 − M6 = +0.52. WixQA has one source system for most facts, so authority filtering has little to choose between.
* **Action efficacy** (210 single-action interventions): UPDATE **0.81** (0.73, 0.89), INVALIDATE **0.37** (0.30, 0.43). Both are inside the ERB range (0.67–0.88 / 0.33–0.39).
* **Memory and the trust gate are inert** (0 precedent hits; M6-ng = M6 in CRAG), as on ERB.
* **E1 impact estimation** (100 cases): FACT_LEVEL PR-AUC TRACE 0.64, PPR 0.62, BM25 0.53; INJECTED BM25 0.24, TRACE 0.06. The graph estimators help where copies share facts, and lexical search helps for planted chat copies. This is the same split as on ERB.
* **Native QA retrieval is harder on real questions:** doc_hit@5 is 0.47 (expert-written 0.54, from real dialogues 0.40), vs 0.79 on ERB. State this, because it caps any end-to-end QA number.
* **Natural conflicts:** 7 typed conflicts, so the "use injection" gate fires, as on ERB.

### GitLab Handbook: the pipeline runs on real history, but yields few cases

Window 2025-05-01 → 2026-12-20: 3,492 pages at T0, 6,533 commits, 11,670 page edits, 1,196 renames followed.

* **25 typed value replacements** found. For comparison, **256 replaced lines differ only in a number** (one-year window). Many of those are real fact changes the extractor misses, for example parental leave 16 → 19 weeks, unpaid leave after 12 → 26 weeks, and "Stage 4 and over 300k" without a `$`. **Extractor recall on real edits is the bottleneck, not the history.**
* 4 usable cases with a copy (11 old values were no longer in the T0 text, 9 changes had no copy). Example: one merge request lowered the Customer Success Plan threshold from $300k to $100k ARR in **three pages at once**. The history marks those 6 copy links as `propagated_same_commit`: real evidence that the copies needed the change.
* All strategies tie on these 4 cases: no stale copy reached the top-5 for the probe question (0 exposed). The copies sit on pages with different titles, so they also have different extractor subjects. That is the same-object limitation (VALIDITY_REVIEW §Y), now seen on real data.
* A three-year window (T0 2024-02-01) gives 33 replacements but only 2 cases: the old values of most later changes did not exist yet at T0.

### GitLab Handbook with line facts and rolling windows

`--profile handbook_lines` replaces the lexicon with **line facts** (`p2_estimation/line_facts.py`). Every typed value is a fact whose attribute is the words around it, so a sentence that changes only its number is a real replacement. The definition was fixed before any result on this path was seen. `--windows` builds one snapshot per half year (Feb 2024 → Dec 2026, 5 windows). Content created after a window's T0 is then caught by the next window.

```bash
python -m scripts.build_handbook_cache --repo data/gitlab-handbook --profile handbook_lines \
    --windows 2024-02-01,2024-08-01,2025-02-01,2025-08-01,2026-02-01,2026-12-20 --out data/ghb_lines
python -m scripts.run_real_history_eval --cache-from data/ghb_lines --out data/ghb_lines_eval
```

Same 5 windows, both extractors:

| | typed (lexicon) | line facts |
|---|---|---|
| real value replacements found | 39 | **608** |
| usable cases (old value at T0 and ≥ 1 copy) | 5 | **28** |
| exposed (a stale copy in the M0 top-5) | 0 | **14** |
| M6 − M0, exposed, paired (95% CI) | n/a | **+0.36 (0.00, 0.79)**, p = 0.035 |
| M6 − M0, all cases | +0.00 | +0.18 (0.00, 0.39), p = 0.043 |
| stale answers M0 → M6, exposed | n/a | 3 → 0 (one became a refusal) |
| M6 cost per change / full reindex | 3.2 / ~11,000 | 1.8 / 11,162 |

* Full reindex, periodic batch, EraRAG-style, threshold and query-time filtering (M1–M5, M7) all equal M0 on every case.
* Of the 28 copy links, 20 are inside the same page. 8 cross page boundaries: 4 were propagated by the author in the same merge request, and 4 still held the old value at T1 (candidate real stale copies, for manual check in `copy_labels.csv`).
* Line facts are broad. Some cases are real policy values (a tax benefit raised from €1,200 to €2,000, backup retention shortened from 14 to 7 days, a quote window from 15 to 30 days). Others are lab "estimated time to complete" values or fiscal-year dates. Report the case list (`cases.csv`) with the result.
* **Reading:** on real edits the direction and the cost advantage match ERB and WixQA, but n = 14 exposed cases gives a wide CI whose lower bound touches 0. This supports a "consistent with" claim, not a headline.

## What this means for the paper

1. **Claim you can add:** on a real enterprise knowledge base (WixQA, 5 seeds), store repair beats every alternative after a change: FACT_LEVEL +0.88 (0.71, 1.05), n = 84, and INJECTED +0.26 (0.13, 0.41), n = 69. This comes at about 1/2,000 of the cost of a full reindex, with action efficacies inside the ERB range. Caveat: on FACT_LEVEL the gain is mostly stale answers turned into refusals (32/84), not repaired answers.
2. **On real version history** (GitLab Handbook, line facts, 5 windows): M6 − M0 = +0.36 (0.00, 0.79) on 14 exposed real changes, at about 1/6,000 of the cost of a full reindex. The effect has the same direction as on ERB and WixQA, but the sample is small. The lexicon extractor alone gives only 5 cases.
3. **Remaining limitation:** most real copies live on differently titled pages, and the extractor's subject comes from the page title. Cross-page matching of subjects is the next step for more cross-document cases.
