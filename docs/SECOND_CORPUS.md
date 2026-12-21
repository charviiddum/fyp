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
KGEVO_CORPUS=wixqa python -m scripts.run_erb_audit --from-cache --cache-from data/wixqa --out data/wixqa --e1-cases 100
KGEVO_CORPUS=wixqa python -m scripts.run_maintenance_eval --cache-from data/wixqa --out data/wixqa_eval --seeds 5
KGEVO_CORPUS=wixqa python -m scripts.run_native_qa --cache-from data/wixqa --out data/wixqa_qa

# GitLab Handbook
git clone --shallow-since=2023-01-01 --filter=blob:limit=512k --no-checkout --single-branch \
    https://gitlab.com/gitlab-com/content-sites/handbook.git data/gitlab-handbook
python -m scripts.build_handbook_cache --repo data/gitlab-handbook --t0 2025-05-01 --t1 2026-12-20   # -> data/ghb/
python -m scripts.run_real_history_eval --cache-from data/ghb --out data/ghb_eval
```

`KGEVO_CORPUS` selects an extraction profile (`p2_estimation/corpus_profiles.py`). Unset, extraction is exactly the ERB extractor, so no ERB number changes. The two handbook scripts set `handbook` themselves.

Choose T0 at least ~4 months after the clone's `--shallow-since` date: a shallow clone's first-parent chain starts later than the date given. The handbook repository only received most pages from 2024 onwards (2,620 pages in Dec 2023, 3,146 in Feb 2024), so T0 should not be before 2024-02.

## Declared assumptions (state these in the report)

* **WixQA source tiers.** Article → `confluence` (tier 1), known issue → `jira`, feature request → `linear` (tier 3). This reuses `config/erb`.
* **Handbook source.** Every page → `confluence` (tier 1). GitLab declares the handbook its single source of truth, and it is a single system. INJECTED / adversarial modes still plant Slack/Gmail copies.
* **Extraction profiles** add attributes only (WixQA: plan price, fees, refund/trial windows, payout and processing times, item limits; Handbook: ticket SLAs, leave, notice, probation, expense limits, approval thresholds, deadlines, compensation). They were written from domain vocabulary **before** any maintenance or E1 run. The only number checked while writing them was fact yield. Do not edit them after seeing results.
* **Real cases (Handbook).** A commit's replaced lines are paired, and a typed (subject, attribute) whose value differs is one real replacement. The case applies the author's own edit to the T0 chunk. If the line was reworded since T0 but T0 states the same old value as the same fact, the edit is applied at that fact's span (`REAL_EDIT_REBASED`). Gold copies are the ERB FACT_LEVEL rule **plus history copies**: other pages where the same attribute was replaced by the same old → new values, in the same commit or later.

## Results (first runs, 2026-12-21)

### WixQA: the headline result replicates on real text

Extraction with the ERB vocabulary: **38 typed facts in 6,216 articles**. With the `wixqa` profile it finds **250 facts**. In a random sample of 14 accepted facts, all were real policy values; one had the wrong unit (`$0.15 CAD` read as USD).

Maintenance eval, seeds 11–12, 30 cases per mode per seed, BM25 top-5, extractive reader:

| Mode (exposed cases) | M0 CRAG | M6 CRAG | M6 − M0 paired (95% CI) | stale answers M0 → M6 | M6 cost / M1 cost |
|---|---|---|---|---|---|
| FACT_LEVEL (n = 33) | −0.52 | **+0.45** | **+0.97 (0.67, 1.27)**, p < 0.001 | 23 → 4 | 3.8 / 6,804 |
| INJECTED (n = 28) | +0.14 | **+0.39** | **+0.25 (0.04, 0.50)**, p = 0.015 | 7 → 2 | 1.7 / 6,804 |

* Full reindex (M1), periodic batch (M2), EraRAG-style (M4) and query-time filtering (M7) all equal M0, as on ERB.
* Measured action efficacy: UPDATE **0.76** (0.61, 0.88), INVALIDATE **0.39** (0.28, 0.51). This is inside the ERB range (0.67–0.88 / 0.33–0.39).
* Difference from ERB: on INJECTED, M8 = M6 (on ERB, M8 − M6 = +0.52). Query-time filtering adds nothing here.
* Natural conflicts: 7 typed conflicts, as on ERB (the "use injection" gate fires on both corpora).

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

1. **Claim you can add:** the main FACT_LEVEL / INJECTED result replicates on a real enterprise knowledge base (WixQA), with similar effect sizes, costs and action efficacies.
2. **On real version history** (GitLab Handbook, line facts, 5 windows): M6 − M0 = +0.36 (0.00, 0.79) on 14 exposed real changes, at about 1/6,000 of the cost of a full reindex. The effect has the same direction as on ERB and WixQA, but the sample is small. The lexicon extractor alone gives only 5 cases.
3. **Remaining limitation:** most real copies live on differently titled pages, and the extractor's subject comes from the page title. Cross-page matching of subjects is the next step for more cross-document cases.
