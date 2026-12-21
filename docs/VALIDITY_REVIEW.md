# Validity Review — Trust-Aware Knowledge Maintenance for Enterprise RAG

> Phase 1 results. Phase 2 (cross-source linking, GNN impact ranking, end-to-end reviewer budget, learned thresholds) is in [`PHASE2_REVIEW1.md`](PHASE2_REVIEW1.md); the second corpus is in [`SECOND_CORPUS.md`](SECOND_CORPUS.md).

Reviewed: 25 Sep 2026, against the build handoff (v3 architecture). Verdict at the end.

Legend: **✔ verified** (fetched this session) · **◐ verified with correction** · **○ known, not re-fetched** · **✘ unverified — do not cite yet**

---

## A. Citation audit

### A.1 IDs the handoff flagged, or that post-date common knowledge

| Ref | Status | What was checked / correction required |
|---|---|---|
| P7 EraRAG, arXiv:2506.20963 | ◐ | Authors: Fangyuan Zhang, Zhengjun Huang, Yingli Zhou, Qintian Guo, Zhixun Li, Wensheng Luo, Di Jiang, Yixiang Fang, Xiaofang Zhou. Abstract claims "up to an order of magnitude" savings in update time and tokens. **The 57.6 % / 77.5 % figures in the handoff were not found in what I checked — locate them in the paper body or drop them.** EraRAG targets *growing* corpora (insertions); see B12. |
| P11 EnterpriseRAG-Bench, arXiv:2605.05253 | ◐ | Sun, Rahmfeld, Weaver, Chen, Desai, Huang, Butler (Onyx / UC Berkeley), May 2026; v2 19 May 2026. HF dataset card lists MIT licence, 500 questions. **The nine source types are Slack, Gmail, Linear, Google Drive, HubSpot, Fireflies, GitHub, Jira, Confluence** — not "policy docs / wikis / FAQs". `sources.yaml` must be mapped onto these. The corpus is generated with cross-document coherence, so organic conflicts may be scarce: risk row 1 in §13.4 is likely to fire. |
| P20 FRESCO, arXiv:2604.14227 | ✔ | Sohyun An, Hayeon Lee, Shuibenyang Yuan, Chun-cheng Jason Chen, Cho-Jui Hsieh, Vijai Mohan, Alexander Min (Meta / UCLA). Finding: re-rankers favour older, semantically rich but obsolete documents. The Pareto framing is over *instructions* balancing evolving vs. non-evolving tasks — phrase the citation that precisely. |
| P21 RepoDoc, arXiv:2604.26523 | ✔ | Dong Xu, Mingwei Liu, Xiwen Wang, Jianfeng Zhong, Zibin Zheng. Bidirectional semantic impact propagation over a repository KG. |
| P22 arXiv:2501.11823 | ◐ | Full title: *Toward Scalable Graph Unlearning: A Node Influence Maximization based Approach*, Xunkai Li, Bowen Fan, Zhengyu Wu, Zhiyu Li, Rong-Hua Li, Guoren Wang. Cite as theory only. |
| §4.2 arXiv:2409.15337 | ✔ | Ouyang et al., *Revisiting the Solution of Meta KDD Cup 2024: CRAG*. Uses a Domain Router and a Dynamism Router. |
| §4.2 arXiv:2501.14998 | ◐ | Shojaee et al., *Federated RAG for Multi-Product QA* (MKP-QA, Adobe). Probabilistic federated search across domains confirmed. **"Entropy-based adaptive threshold" was not visible in the abstract — verify in the body before attributing that mechanism.** |
| §4.2 arXiv:2501.07813 | ◐ | Feijie Wu et al. **v1 (Jan 2025) is RopMura; v2 (Apr 2026) renames it RIRS and retitles the paper.** Cite the version you mean. The sovereignty / non-centralisation argument holds in both. |
| HoH, arXiv:2503.04800 | ✔ | Ouyang et al. 2025, confirmed via an independent citing paper. |
| Joshi & Verma 2026, DOI 10.70315/uloap.ulirs.2026.0301008 | ✘ | Not checked. Unknown venue; verify it resolves and is peer-reviewed, or move it to background. |
| Paulheim 2017 quote "could be of great value" | ✘ | The paper is real (○). **The exact quote was not verified** — paraphrase unless you locate the sentence. |
| ContraDoc numbers (near-random, recall 0.2 %) | ✘ | Paper ○; the specific figures were not re-checked. |

### A.2 Well-known references (○ — real, but re-verify per handoff §14 Q5)
P1 CRH (SIGMOD 2014) · P2 truth-discovery survey (arXiv:1505.02463) · P3 CRAG method (2401.15884) · P4 Self-RAG (2310.11511) · P6 LightRAG (2410.05779) · P8 Zep (2501.13956) · P9 Paulheim (SWJ 8(3)) · P10 Lewis et al. (NeurIPS 2020) · P12 RAGBench (2407.11005) · P13 TemporalWiki (2204.14211) · P14 ContraDoc (2311.09182) · P15 WikiContradiction (2111.08543) · P16 CRAG benchmark (2406.04744) · P17 Wang et al. (EMNLP 2024) · P18 Xu et al. (2403.08319) · P19 RippleEdits (2307.12976) · CoALA (2309.02427).

### A.3 Housekeeping
* **P5 is a duplicate of P2.** Renumber.
* **Name collision:** "CRAG" is two different papers (P3 *Corrective RAG*; P16 *Comprehensive RAG Benchmark*). Always write the full name at first use in each section.

### A.4 Added references (load-bearing for fix B1)
* Dong, X. L., Berti-Equille, L., Srivastava, D. (2009). *Integrating Conflicting Data: The Role of Source Dependence.* PVLDB 2(1):550–561. ✔
* Dong, X. L., Berti-Equille, L., Srivastava, D. (2009). *Truth Discovery and Copying Detection in a Dynamic World.* PVLDB 2(1):562–573. ✔

---

## B. Methodological defects (each fixed in code; file shown)

**B1 — Plain CRH picks the stale value in the project's own demo scenario. (Critical.)** CRH assumes independent source errors. Enterprise copies violate that by construction. After $500→$750 in the master, the FAQ and Slack still say $500; plain CRH crowns $500 and gives the master reliability ≈ 0.0 — it punishes the one source that updated. Dong et al. (2009) name exactly this failure: copying makes a false value look like the majority. *Fix:* copy-aware (lineage groups over DUPLICATES/DERIVED_FROM/CITES; the newest assertion is the group's vote; disagreeing members are stale copies at weight 0.1) and time-aware (only currently valid facts). Copy multipliers affect voting only, never the loss. Reproduced in `demo/run_demo.py` §2 and `tests/test_core.py::TestTruthDiscovery`. → `p3_optimization/truth_discovery.py`

**B2 — The τ constraint charges unimpacted artifacts.** The draft used `eff[a,k]` with RETAIN = 0 for every artifact, so the quality floor demanded work on artifacts that were never touched. *Fix:* `q(a,k) = (1−p)·keep(k) + p·eff(type,k)`. → `conflict_graph.expected_quality`

**B3 — Action-space holes.** (a) REBUILD had efficacy 1.0 on primary chunks, so the optimiser used it to escape the trust gate; re-ingesting a stale Slack message yields the same stale message. REBUILD is now offered only for derived artifacts. (b) No closure for INVALIDATE: suppressing a chunk while its vector stays live re-surfaces it via similarity search. Added `x[emb,INVALIDATE] ≥ x[chk,INVALIDATE]`. (c) The triggering change's own embedding was never re-embedded, because closure only covered optimiser-initiated UPDATEs. Added `forced` actions. → `optimizer.py`, `pipeline.py`

**B4 — Trust logistic is uncentred.** Default β=(0,1,1,1,0.5) maps every input in [0,1] into [0.50, 0.97]; a zero-evidence artifact scores 0.5, so θ_low=0.6 is almost unreachable from below. *Fix:* β₀ = −½Σβᵢ (range ≈ 0.15–0.85). → `trust_scorer.py`

**B5 — The gate scores the wrong object.** The handoff gates on `Trust(a)` for the artifact being rewritten, while its own policy table uses `Trust(winner)`. The risk of UPDATE is writing a wrong value *into* a, so the gate must score the evidence for that value. *Fix:* `update_trust()` scores the winning source. → `trust_scorer.py`, `priority_resolver.py`

**B6 — Criticality in the priority score.** Within a domain, both facts share criticality, so δ cancels in the margin. Across domains, a fact is not truer because its domain matters more. Criticality belongs in thresholds (it already drives τ/γ/margins). δ defaults to 0; keep it only as an ablation. → `priority_resolver.py`

**B7 — Leakage paths.** (a) Exposure weights (which feed γ) estimated on the eval query set. (b) Trust β fit on "did the action improve the oracle" over those same queries. *Fix:* deterministic hash split of the query log (`split_queries`); fit β and calibrate efficacy on a calibration split only. The handoff's document-level split for LightGBM stays.

**B8 — Policy table and optimiser both decide.** "ESCALATE ⇒ both INVALIDATEd" can violate τ with no relaxation path. *Fix:* the policy emits `ResolutionDirective` constraints; CP-SAT is the only decision maker. ESCALATE forbids UPDATE on both sides and leaves suppression to the γ term. → `contracts/models.py`, `priority_resolver.py`

**B9 — Asymmetric numeric tolerance.** `|a−b|/|a|` makes conflict(a,b) ≠ conflict(b,a). *Fix:* divide by `max(|a|,|b|)`. → `conflict_detector.py`

**B10 — Impact scores are used as probabilities.** TRACE/PPR output ranking scores; the quality model treats them as P(stale). *Fix now:* confirmed conflict losers get P(stale)=0.9 (fact-level evidence dominates). *Required before reporting:* isotonic calibration of each estimator on mutation-engine labels (calibration split). → `pipeline.LOSER_STALENESS`

**B11 — KII cannot score M7 by construction.** KII is store-level; query-time filtering (M7) never changes the store. Claiming "no baseline can move KII" is therefore true but uninformative against M7. Report `served_inconsistency` (contradiction rate in the context actually passed to the generator) as the M6-vs-M7 metric, with KII as the store-level metric.

**B12 — M4 must be a fair EraRAG adaptation.** EraRAG is designed for insertions into growing corpora. For modifications, implement delete-plus-reinsert through its LSH partitioning, and state that adaptation in the paper. Otherwise M4 is a strawman and the "must beat M4" claim is weak.

**B13 — CRH is unidentifiable with two claims per object.** With two disagreeing claims, losses are symmetric; the result is driven entirely by the prior. Enterprise objects often have exactly two restatements. Report the share of objects with ≥ 3 *independent* (post-copy-collapse) claims; below that, say the winner came from the authority prior, not from learning.

---

## C. Design additions (project decisions — [DESIGN — no citation])
* **Immutable source types** (CHAT, EMAIL, TICKET): UPDATE is infeasible regardless of trust; suppression is the only repair. This is also the cleanest N4 demonstration.
* **UPDATE requires a known target value** (no winner ⇒ nothing to write).
* **Culprit-aware relaxation ladder:** feasibility probes identify which family (τ, γ, budget) is binding, so the reported relaxations are the ones that mattered.
* **M5 respects physical feasibility**, so it is not credited with quality from actions that cannot execute.
* **Cross-domain conflicts** are charged to the stricter domain's γ.

---

## D. Still open
1. Calibrate `NUM_TOL`, NLI threshold (ContraDoc, precision ≥ 0.85), `LOSER_STALENESS`, and the efficacy table on the calibration split.
2. Replace the offline stand-ins (lexical NLI scorer, hashing embedder) with `roberta-large-mnli` / DeBERTa-v3-MNLI and `bge-small-en-v1.5` before any reported number.
3. Retrieval weights currently proxy to source criticality; replace with query-log retrieval frequency.
4. Install `ortools` and run the CP-SAT backend against HiGHS on the same models (both consume one `LinearModel`); report agreement.

---

## E. Verdict
The research gap is real and defensible, and all load-bearing IDs resolve. Three corrections are needed before Review 1: the EnterpriseRAG-Bench source-type description, the RopMura/RIRS version, and the unverified figures (EraRAG, ContraDoc, the Paulheim quote). The most serious technical problem was B1: as specified, the learned-trust component (N3) would have selected the stale value in the project's own canonical scenario. With the copy- and time-aware version, the demo resolves correctly, and the fix strengthens the paper — **"plain truth discovery is fooled by enterprise copying"** is now a result, and it gives the `−copy-awareness` ablation a concrete story. With B1–B13 addressed, the project is feasible and methodologically sound for its scope.

---

## F. Findings from increment 2 (EnterpriseRAG-Bench integration)

Source for schema facts: dataset card, huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench.

**F1 — Gold must not come from inferred edges.** The corpus has no links, so DUPLICATES/CITES edges are inferred with MinHash — the same signal as baseline B3. Deriving gold impact labels from those edges would make E1 circular. Gold comes only from the mutation engine: FACT_LEVEL (same subject/attribute/value; inherits extractor errors) and INJECTED (planted copies; exact by construction). Report both.

**F2 — No timestamps.** Documents carry only doc_id/source_type/title/content. World time is proxied from "effective / as of / last updated <date>" phrases; the dated share is reported in `audit_summary.json`. For undated facts, (a) succession (SUPERSEDES) cannot be detected — every value difference is treated as a conflict, and (b) copy-aware CRH cannot tell which lineage member is fresh, so it falls back to the atemporal dependence discount (one vote per lineage group, split across distinct values; nobody declared stale). This is Dong et al.'s core idea without their temporal extension.

**F3 — Subject resolution caps recall.** With no entity metadata, a fact's subject is a codename or, failing that, its document title. Two documents restating the same fact under different titles are then never compared (caught in the fixture: a Jira ticket and a DR policy disagreeing on RTO). Added a context-window second blocking pass (same attribute + unit, context token Jaccard ≥ 0.3), scored ×0.8. Its precision must be measured on the adjudication sheet before the numbers are reported.

**F4 — Pairwise conflicts grow quadratically.** n restatements of one fact with k values yield O(n²) pairs; one synthetic run produced 15,077 pairs from 13 real disagreements. Reports and the adjudication sheet now use conflict clusters (connected components). Open: the γ constraint and exposure are still pair-level; moving them to cluster level would shrink the MIP substantially and is the right unit for "a conflict left open".

**F5 — Sampling bias.** The subset includes all question gold docs, their title siblings, and a quota fill that oversamples fact-dense sources (Confluence, Drive) relative to the corpus (~56 % Slack). Quotas are saved in `subset_plan.json` and must be stated with every result.

**F6 — Short injected copies defeat resemblance-based linking.** A one-sentence copy has low Jaccard resemblance with the 256-token chunk it came from, so MinHash never proposes the pair and B3/TRACE cannot find it. Containment (Broder, 1997, covers both resemblance and containment) would, but needs a different candidate index. Expect BM25/PPR to do comparatively better in INJECTED mode — a result to report, not a bug to hide.

**F7 — Fixed during integration:** rollback now restores facts (re-asserted as new records) and vectors; UPDATE re-extracts facts from rewritten text (previously the rewritten chunk vanished from the fact graph); "64 H100s" had been parsed as 100 seconds.

---

## G. First real-data adjudication and the precision fix (increment 3)

**Result of increment 2 on real data.** Top-100 conflict clusters from the 5k-document EnterpriseRAG-Bench audit, labelled provisionally (labeller: Claude; must be re-labelled independently by two team members, report Cohen's κ): **2 true / 98 false, precision ≈ 2 %.** The 8,249 conflicts reported by increment 2 must not be cited.

Failure categories (tests/fixtures/erb_adjudication_v1.csv, column `failure_category`):

| Category | Rows | Cause |
|---|---|---|
| SUBJ_GENERIC | 77 | hyphenated modifiers (per-token, customer-facing, us-east) taken as entity names, merging unrelated facts into clusters of up to 375 pairs |
| VALUE_MISBIND | 7 | HTTP codes ('429s') read as seconds, '10s of GPUs', numbers bleeding across bullet lists |
| CHANNEL_TITLE | 6 | Slack channel / email thread title used as subject |
| RELATIVE_CONDITIONAL | 4 | relative changes ('by 20%') and trigger thresholds ('if errors >30%') |
| DIFF_ENTITY | 3 | competitor vs own offer; 12- vs 24-month tiers |
| TIMELINE | 1 | successive states in one incident thread |
| TRUE | 2 | a stale runbook copy (450 ms "was 500 ms" vs 500 ms) and a date contradiction |

**Fixes ([DESIGN], each covered by tests/test_precision.py):**
1. Entities need corpus evidence: marked (**bold**/`code`) somewhere, or recurring in ≥3 documents — and never generic-shaped (modifier prefixes/suffixes, regions, versions, URL paths).
2. No title-as-subject for conversational sources (Slack, Gmail, Fireflies).
3. Only NORMATIVE statements become typed facts (targets, limits, prices, policies); measurements and observations legitimately differ over time. Inherently normative attributes (price, RTO, retention, rate limit, …) need no cue word.
4. Conditional clauses, relative changes, ranges, HTTP codes and 'tens-of' are rejected; per-attribute unit whitelist; value must sit within 8 tokens of the attribute word; bullets/semicolons/table cells are separate clauses.
5. Rollout ramps removed as an attribute; same-document pairs excluded from the cross-source audit (counted separately).
6. **New: in-text update evidence.** "450ms (was 500ms)" yields an InTextUpdate(old=500 ms, new=450 ms). Any other document still stating 500 ms for that attribute is reported as a *stale copy with a text-given winner* (`stale_copies.csv`). On an undated corpus this is the only direct supersession evidence, and it is the paper's target phenomenon.

**Replay benchmark** (eval/adjudication_benchmark.py; the 100 real sentence pairs rebuilt offline):

| Detector | Flags on the 98 false pairs | True pairs kept | Replay fidelity |
|---|---|---|---|
| increment 2 (faithful legacy path) | 37 | 1 / 2 | reproduces 38 of the original 100 flags |
| increment 3 (precision mode) | **0** | 1 / 2 (the stale runbook, with correct winner) | — |

**What this does and does not show.** It shows the specific failure modes are gone. It does NOT establish corpus-level precision: the new detector will surface different conflicts that were never in this sheet, and recall has certainly dropped (the date contradiction is lost; the no-cue/no-entity statements are now invisible). Corpus precision must come from a fresh adjudication of the new detector's output, and recall from the Conflicting-Info question check. Replay fidelity is partial because sheet sentences are truncated and cluster context cannot be rebuilt from two sentences.

---

## H. Second real-data adjudication (increment 3 → 4)

**Increment 3 on the 5k corpus:** 30 cross-document conflicts in 17 clusters (was 7,341 / 884); Conflicting-Info recall 5/20 (was 6/20); 41 in-text updates → 316 stale-copy candidates.

**17-row sheet (provisional labels, `tests/fixtures/erb_adjudication_v2.csv`):** 1 certain true (runbook 450 vs "was 500"), 4 likely true (draft vs published / cross-source copies of the same page), 12 false. Every true or likely pair was a pair of **sibling documents** (normalised-title token Jaccard 0.55–0.90); every false pair was unrelated (0.00–0.07) — different customers, generic hyphenated words, a threshold vs a target.

**316 stale candidates:** ≈1–3 real. All rows had `subject_match=False`; matching used attribute + value only, and three extraction bugs let observations through as "updates": (a) the normative-cue regex matched `>` inside `->` arrows, so every arrow looked normative; (b) rollout ladders (`5% -> 25% -> 100%`) were read as transitions; (c) `\b` after "e.g." never matches, so examples passed.

**Export bug:** adjudication sentences were cut at ". " only; since chunks keep newlines, the sheet showed chunk starts instead of the fact's clause. Fixed (`clause_around`).

**Fixes ([DESIGN], tests/test_precision.py::TestIncrement4OnRealSheets):**
1. **Same-object rule** for every cross-document comparison (conflicts and stale copies): sibling documents (title similarity ≥ 0.5) or a shared entity the corpus explicitly marks. On the 17-row sheet it keeps all 5 true/likely pairs and drops all 12 false ones.
2. Arrow-safe comparators; ladders rejected; "e.g."/"i.e."/scenario/load-test/benchmark clauses rejected.
3. An in-text update needs an explicit change verb or marker (updated/reduced/raised/"was"/previously…) and no observation cue. On the 17 distinct real update sentences: 3 accepted (all genuine policy changes), 14 rejected (ladders, symptoms, deltas, examples, a load-test scenario).
4. Unmarked snake_case (config keys) and more modifier suffixes (-like, -depth, -trip, -batch, -gen, …) are not entities.

**Known recall costs (state them):** (i) conflicts between non-sibling documents — e.g. a support ticket contradicting a policy page — are no longer detected unless they share a marked entity (the fixture's Jira-vs-DR-policy RTO case is now dropped and counted in `cross_doc_dropped_not_same_object`); (ii) genuine config changes stated without a normative cue (an LB idle-timeout increase, a lease-window change) are not recorded as updates; (iii) the certain true positive sits at title similarity 0.55, close to the 0.5 threshold — sweep the threshold (0.4–0.7) and report precision/recall at each point rather than presenting 0.5 as tuned.

---

## I. L8 core: measured answers (increment 5)

**What was built.** Probe questions from mutation cases (TemporalWiki-style changed-fact probes; RippleEdits framing), an exact oracle (CORRECT / STALE / MIXED / WRONG / REFUSED with CRAG scoring, refusal 0 > wrong −1), retrieval (incremental BM25; dense bge-small with exact inner-product search, equivalent to FAISS IndexFlatIP), readers (deterministic extractive reader; optional Ollama LLM at temperature 0), an EvalView that separates *index state* from *reader content* (so UPDATE-without-RE_EMBED is measurable), and a harness comparing M0, M1, M5, M6, M7, M8 on identical changes. M2–M4 are not yet implemented.

**Defects found while building it (all fixed, all tested in tests/test_l8.py):**
1. **UPDATE was a silent no-op for non-currency facts** (known bug 1). Now span-based and unit-preserving ("2s" → "10s"); an UPDATE that changes nothing raises instead of reporting a repair.
2. **Recency used ingest time for undated facts**, contradicting handoff §7 L6 ("recency on t_valid, not t_created"): every undated copy looked brand-new and beat freshly edited sources. Unknown world time is now neutral (0.5).
3. **Flaw B1 returned without copy links.** Three unlinked copies of the old value outvoted the updated source. New signal (Dong et al., *Truth discovery and copying detection in a dynamic world*, PVLDB 2(1):562–573, 2009): a claim that states a value its own source has *replaced* is weighted as a stale copy, and such conflicts are always kept (same fact by construction).
4. **CRH truth gated decisions where it has no support** (B13). Truth agreement now counts only with ≥ 2.5 effective votes.
5. **Exposure was zero for every change-created conflict** (sparse 250-question log), making γ vacuous. Smoothing prior `exposure_prior × w_a × w_b` ([DESIGN]; sweep it).
6. **Optimiser infeasibility by construction:** (a) forced RETAIN on the changed chunk vs a directive forbidding RETAIN — forced now overrides; (b) the changed chunk received loser-staleness 0.9 — the triggering change is never stale; (c) conflicts resolvable only through a forced artifact are human-review cases, kept out of γ (`unresolvable_by_maintenance`); (d) τ and γ can be *jointly* binding — the ladder now retries τ rungs with γ relaxed.
7. **EvalView revert leaked INVALIDATE across strategies** (revert read index membership, which it had just changed). Would have contaminated every strategy after the first.
8. **Oracle unit bug:** "0.19 s" was scored WRONG against "190 ms". Canonical fast path now only for canonical units.

**Experimental-design corrections:** mutations target the **most authoritative holder** of a fact (handoff §0 definition of propagated staleness); planted copies no longer inherit the source's subject unless their text names an entity (inheriting it handed the detector the answer).

**Early (fixture-scale, NOT reportable) observation:** query-time filtering (M7) is robust to copies that name no entity — the reader extracts values from any retrieved text — whereas store-time repair (M6) must first link the copy to the fact. This is the expected motivation for M8 (M6 + M7) and should be tested on the corpus, not assumed.

**Still placeholders:** efficacy table (calibrate from these runs: ΔCRAG per action type), exposure prior, LOSER_STALENESS, hashing embedder in tests. Report with the extractive reader as a *controlled reader*; LLM-reader results separately.

---

## J. Increment 6: robustness, ablation, semantic links, M4, efficacy, tau sweep

**First corpus result (increment 5, 1 seed, BM25, extractive reader).** FACT_LEVEL, 12 exposed cases: M0 stale 10/12, CRAG −0.83 (−1.00, −0.50); M6 stale 0/12, CRAG +0.42 (0.00, +0.75), cost 2.1 vs 11,253 for full reindex (M1), which changed no answer. M6's gain was half refusals (5/12). INJECTED, 13 exposed: M6 −0.54 → −0.38, CIs overlapping (not significant).

**Added:**
* `paired_vs` — paired bootstrap on identical cases (M6 minus X), 95 % CI and the share of resamples where M6 is not better. Handoff §11.3 asks for paired tests; marginal CIs over-state uncertainty for paired designs.
* Action breakdown per strategy (UPDATE / INVALIDATE / RE_EMBED totals) — tells whether M6's gains are repairs or suppressions.
* `M6-ng` — the '−trust gate' ablation (handoff §10.3): high-margin losers always rewritten; immutable sources still cannot be.
* **M4 (EraRAG-style)**: random-hyperplane LSH buckets over chunk embeddings; a modification re-embeds the changed chunk's bucket (delete + re-insert adaptation, §B12). It repairs no content by design. With `--embed none` the buckets use hashing embeddings, which only affects M4's cost, not its correctness.
* **Semantic DUPLICATES links + 'Semantic similarity' estimator** (embedding cosine, top-k, other documents). Addresses the root cause of three red boxes (near-duplicates are paraphrases; MinHash found 2 links in 5,000 docs). The threshold is uncalibrated: the runner prints links per chunk and warns above 1.0.
* **Efficacy calibration from single-action interventions**: for each exposed case, each stale copy in the M0 top-k gets UPDATE-only (with its closure re-embed) or INVALIDATE-only; Δ CRAG / max Δ, bootstrap CI (`efficacy.json`). Feed back with `--efficacy-in` — on a DIFFERENT seed range or split, never the evaluation cases (leakage, §B7).
* **tau sweep** (M6@τ re-solves the optimiser only) and `pareto.csv` / `pareto.png` (E2).

**Observations on synthetic data (not reportable, but design-relevant):**
1. The τ sweep can be flat: M6's actions are dominated by conflict directives (a high-margin loser may not RETAIN), and τ only governs the remaining impacted chunks. If flat on the corpus too, sweep γ or the exposure prior instead, and say so.
2. Measured efficacy can sit far below the priors (synthetic: UPDATE ≈ 0.37, INVALIDATE ≈ 0.02 vs priors 0.9 / 0.6): with several stale copies, suppressing one rarely changes the answer. This is the C4 gap made measurable.

**Performance:** `BiTemporalGraph.fork()` (structural copy, records shared — they are frozen) replaces deepcopy; change-scoped detection runs only on the changed facts' keys (identical by construction: key blocking only pairs equal keys); de-quadratic loops; PPR output capped at its top 500. Verified: fork and deepcopy give identical records on 40 case×strategy rows; ~2× faster end to end.

---

## K. Increment 7: the decision model now chooses repair over suppression when it pays

**Corpus result that motivated it (increment 6, 5 seeds, 300 cases).** FACT_LEVEL exposed (n=59), paired M6 − X: +0.73 (0.51, 0.95) vs M0, M1, M4, M5 and M7, all p < 0.001; stale answers 41/59 → 4/59; M6 cost 2.3 vs 29 (M4) and 11,253 (M1). INJECTED exposed (n=65): M6 − M0 = +0.18 (0.06, 0.32); M8 best (M8 − M6 = +0.28, CI excludes 0). Measured efficacy (184 single-action interventions): UPDATE 0.77 (0.66, 0.87), INVALIDATE 0.34 (0.27, 0.41) vs priors 0.90 / 0.60.
**But:** M6 performed 348 INVALIDATE and 0 UPDATE; M6-ng and every M6@τ were identical to M6; WRONG rose 5 → 13 and REFUSED 0 → 15 (suppression without repair lets an unrelated value surface, or leaves nothing to answer from).

**Diagnosis.** (1) The domain-level τ was diluted by thousands of untouched chunks and never bound. (2) The consistency constraint counted any resolving action as a full resolution, so the cheapest one (INVALIDATE 1.5 vs UPDATE 3.5 incl. closure) always won. Together these made τ, the trust gate and the τ sweep inert.

**Changes ([DESIGN], tests/test_increment7.py):**
1. **Efficacy-weighted consistency:** an action resolves a conflict by its efficacy (`resolution_credit`); slack is the continuous unresolved fraction; γ requires resolving ≥ γ of the *achievable* resolution (a suppress-only conflict can never be fully resolved — the plain form was infeasible by construction).
2. **Conflict-local, achievable-normalised τ** (`quality_scope="conflicts"`): expected quality over the artifacts in conflict must reach τ × their best achievable quality. Worked example (test): with measured efficacies, a rewritable loser must be UPDATEd iff τ > 0.768; an immutable chat copy never causes infeasibility.
3. **ESCALATE suppresses pending review**, restoring handoff §7 L6 (my B8 softening made τ and γ jointly infeasible — synthetic: 100/100 escalated conflicts → GREEDY; after: 16/16 OPTIMAL).
4. **REBUILD removed for GENERATED artifacts**: no generator exists; the efficacy-weighted model "bought" full resolution with a REBUILD the executor cannot perform (demo: KII stayed 0.36). Credit for REBUILD now comes from the efficacy table, not a hard-coded 1.0.
5. **Honest solver status:** OPTIMAL only when HiGHS/CP-SAT proves optimality within `mip_rel_gap = 1e-3`; a time-limited incumbent is FEASIBLE (strict) or RELAXED. Increment 6 solved to gap 0.0 with 10 s limits and labelled time-limited incumbents OPTIMAL.
6. **Speed:** gap 1e-3, 3 s limit, COO matrix assembly, τ sweep off by default, ablation re-planned only when the trust gate is active (identical by construction otherwise). Synthetic: ~0.5 s/case (from ~3 s; the user's corpus run averaged ~150 s/case).

**Reproducibility of the old result:** `M6-v1` re-solves each case with the increment-6 formulation (domain τ, unweighted resolution), so the effect of the change is measured on identical cases.

**Leakage rule for efficacy:** calibrate on one seed range, evaluate on another (`--efficacy-in … --seed-start 21`). Never feed back efficacy measured on the evaluation cases.

---

## L. Increment 8: the trust gate gets a fair test

**Result that motivated it (increment 7, seeds 21–22, disjoint from the efficacy-calibration seeds 11–15).** The main result replicated: FACT_LEVEL exposed (n=26), paired M6 − X = +0.77 vs M0/M1/M4 and +0.85 vs M7 (all p < 0.001); stale 17/26 → 0/26. Efficacy replicated on new cases: UPDATE 0.67 (0.52, 0.82), INVALIDATE 0.33 (0.23, 0.45) vs 0.77 / 0.34 before. But M6 = M6-v1 (still 0 UPDATE), while M6-ng made 5 UPDATEs and scored higher (+0.42 vs +0.23; paired −0.19, CI (−0.42, 0.00)). The second blocker was the trust gate.

**Why that comparison was unfair to the gate.** In FACT_LEVEL / INJECTED the mutation engine always edits the most authoritative holder, so the winning evidence is correct by construction. A gate that blocks rewrites based on *wrong* evidence can then only show a cost. **ADVERSARIAL mode** edits a NON-authoritative holder (a draft, a ticket) to a wrong value; the truth stays the old value; an answer stating the edit is *poisoned* (labelled STALE in records; the runner prints it as "poison").

**Security flaw found and fixed — the authority of the change.** Three protections introduced in increments 5–7 assumed every change is trustworthy: forced RETAIN on the changed chunk, the superseded-value copy signal (which treats claims of the old value as stale copies — under attack, the old value is the TRUTH), and ESCALATE suppressing every unprotected endpoint (the good copy) while the forced poison survived. On the fixture, M6 amplified the poison. Rule now: **an edit is presumptively valid only if its source is at least as authoritative as every source it contradicts.** Otherwise it gets no forced RETAIN, no superseded signal, its staleness is not zeroed, and it may be suppressed or reverted. Authoritative edits behave exactly as before (test: forced RETAIN unchanged in FACT_LEVEL).

**Fixture evidence (not reportable; it shows the mechanism):** ADVERSARIAL — gated M6 (θ = 0.9) 0 poisoned answers; ungated / θ ≤ 0.5 rewrote a good document with the poison (1 poisoned). FACT_LEVEL — lower θ converts suppressions into repairs. This is the benefit-versus-harm trade-off the trust-threshold sweep (`--trust-sweep`, strategies `M6@thθ`) measures on the corpus. Choose θ on calibration seeds, report on others.

**Observations to carry into the report:** M5 avoids poison only because it never rewrites; M7 (authority filter at query time) is strongest under attack because it prefers the system of record.


**Increment 8b — after the first corpus attempt.** The corpus run produced 0 ADVERSARIAL cases (silently): natural copies of one fact held by different-authority documents with the same subject do not occur on EnterpriseRAG-Bench. Changes:
* **Planted attacks** (`make_poison_case`): copy an authoritative fact into another source with neutral wording, then EDIT that copy to a wrong value — the edit is the newest, dated claim. Detection is assumed (the copy inherits the subject), isolating the trust decision.
* Two attack strengths. **ADVERSARIAL** — poison in a PEER source (same authority tier), any-tier facts. **ADVERSARIAL_LOW** — poison exactly ONE tier below: a dated edit can out-rank an undated truth on recency, so resolution is contested. (Two or more tiers below, authority alone wins — fixture: Slack/Jira poison never won.)
* **Defect fixed (affects INJECTED too):** the conflict filter judged relatedness by the confidence-weighted MEAN impact; estimators blind to an unlinked copy (TRACE, PPR) dragged a clear BM25 match (0.88) to 0.22 and the conflict was dropped. Relatedness now uses the strongest single estimator; the mean is still used for staleness.
* The runner now warns when a mode yields 0 cases and reports skipped cases.

**Fixture outcome (mechanism only, not reportable):** ADVERSARIAL_LOW — M0 poisoned 4/4, M6 0/4 (authority-aware resolution + authority-of-change rule defend). ADVERSARIAL (peer) — every strategy poisoned (M6 4/5, M7 3/5), and the trust gate is inert: the poison's source is as reliable as the truth's, and the gate scores trust per SOURCE. **Limitation to state: N4 as designed cannot defend against an equal-authority malicious edit**; that needs claim-level evidence (independent corroboration, edit history), not source reliability.

---

## M. Increment 9: suppression is not a safe default when the evidence is wrong

**Corpus result that motivated it (increment 8b, seeds 21–22).** Under planted attacks M6 was far WORSE than doing nothing. ADVERSARIAL (peer poison), exposed n=28: M0 +0.71, M6 −0.39, paired M6 − M0 = −1.11 (−1.36, −0.82); correct 24 → 2, refused 0 → 13. ADVERSARIAL_LOW (one tier below): M0 +0.36, M6 −0.04; correct 19 → 7, refused 0 → 13. Without maintenance the poison rarely reached the answer (retrieval ranks the authoritative chunk above a one-line planted copy); M6's suppressions (166 / 269) removed the TRUE documents. The trust-gate sweep was flat because the gate governs rewrites, and the harm came from suppressions.

**Diagnosis.** (1) LOW: the handoff rule "ESCALATE → suppress both pending review", restored in increment 7, withheld the system of record whenever a dubious lower-authority edit contradicted it. (2) PEER: an equal-authority edit is, by authority alone, indistinguishable from a legitimate update; M6 handles it as one — the same behaviour that earns +0.77 in FACT_LEVEL.
**Design finding for the paper:** the handoff treats INVALIDATE as the safe action (CRAG: refusal > wrong answer). That holds only when the evidence is correct; with wrong evidence, suppression destroys correct content as surely as a bad rewrite. The trust gate guards rewrites only.

**Fix ([DESIGN], tests/test_increment9.py) — authority dominance:** (a) a less authoritative winner never acts automatically on a more authoritative loser; the conflict is escalated and only the lower-authority claim is withheld pending review; (b) ESCALATE withholds only the least authoritative side (both only when tied). Legitimate updates come from the most authoritative holder, so they are unaffected by construction (test: FACT_LEVEL labels identical with and without the rule). Mutation-checked: with the rule off, the test catches the system of record being withheld under attack. `M6-v8` re-plans each case without the rule, so its effect is measured on identical cases.

**Measurement fix:** adversarial "exposed" now means the poisoned chunk reached the M0 top-k. Before, cases where only the truth was retrieved were counted too, inflating M0.

**Limitation to state (peer attacks):** report as a measured trade-off — gain when equal-authority edits are legitimate (FACT_LEVEL), loss when they are malicious (ADVERSARIAL). A deployment must pair M6 with edit provenance (approval workflow, edit history) for peer-authority changes; source-level trust cannot separate them.

**Why a 5k-document subset (state in the report).** Handoff §5.2 prescribes 5k–20k documents; the full 511,962-document corpus (~2.3 M chunks, ~5 M graph nodes) exceeds laptop memory and would take many hours to embed. The subset contains every question's gold documents (722), their title siblings (223) and a stratified fill. Costs: retrieval is easier than in the full corpus (fewer distractors), the source mix is skewed towards Confluence/Drive by the quotas, and copies outside the subset are invisible. Mitigation: repeat the headline runs on a 20k subset (`run_erb_audit --n-docs 20000 --out data/erb20k`, then `--cache-from data/erb20k`).

**Increment 9 corpus result (seeds 21–22).** ADVERSARIAL_LOW exposed (n=6): M0 −0.67 (5 poisoned), M6-v8 +0.17 (5 refused), **M6 +0.67** (4 correct, 0 poisoned); paired M6 − M6-v8 = +0.50 (0.17, 0.83), p = 0.016. FACT_LEVEL M6 ≡ M6-v8 (legitimate updates unaffected, as designed); main result unchanged (+0.77 vs M0). With the corrected exposure definition the poisoned chunk reached the top-5 in only 4/60 (peer) and 6/60 (low) cases: without maintenance the planted attack rarely reaches answers, so the increment-8b "−1.11" was mostly M6 damaging cases the poison never touched. Consequences: (1) adversarial modes must be judged on ALL cases (harm can occur where the poison is never retrieved) — the runner now prints all-case tables and paired tests for adversarial modes; (2) ~5 exposed cases per seed pair is too few — use 5 seeds.

**Bug introduced by the dominance rule and fixed:** a one-sided escalation still targeted BOTH sides in the consistency constraint, so γ pushed to suppress the system of record while the local τ kept it — jointly infeasible, GREEDY in 58/60 corpus ADVERSARIAL_LOW cases. The resolution target of a one-sided escalation is now the withheld side (test: no GREEDY under attack).

---

## N. Roadmap step 1 (increment 10): ablation matrix, M6-strict, persistent memory

**Corpus results that closed increment 9 (5 seeds).** ADVERSARIAL_LOW, all 150 cases: M6 − M0 = +0.08 (0.03, 0.15), p = 0.001; M6 − M6-v8 = +0.34 (0.23, 0.45); poisoned answers 8 → 1. ADVERSARIAL (peer), all 150 cases: M6 − M0 = −0.43 (−0.55, −0.32) — correct 60 → 14, refused 57 → 84, wrong 25 → 40 (the damage is mostly suppressing the truth, not the poison itself). 20k documents: FACT_LEVEL M6 − M0 = +0.70 (0.30, 1.20), p = 0.001; ADVERSARIAL_LOW OPTIMAL 60/60 after the 9b fix.

**Added (`--ablations all` or a comma list):** `M6-strict` (equal-authority edits are unconfirmed: escalated, the edit withheld pending review — the peer-attack operating point); `M6-unirel` (−learned reliability: all sources 0.5, no truth discovery — handoff §10.3's "most important" ablation); `M6-plainCRH` (CRH without copy/supersession awareness, flaw B1 on the corpus); `M6-nomem` (fresh memory per change); `M6-noclose` (−RE_EMBED closure); `M6-nogamma` (−conflict constraint); estimator swap `M6-est:TRACE|PPR|BM25|SEM`.

**Memory now persists.** Every earlier run created a fresh precedent store per change, so precedents could never fire and a −memory ablation would have been meaningless. The main M6 now keeps one memory across all changes of a run; each ablated variant plans from a snapshot of that memory taken before the change (no write-back), so it differs from M6 in exactly one respect. Precedent lookups/hits are reported per mode.

**Not measurable in this harness, by design:** '−debt audit'. Per-change evaluation scopes conflicts to the change, i.e. already assumes a clean t0 for unrelated debt; the audit's value is measured by E4 (precision/recall), not here.

**Fixture (mechanism only):** under the peer attack, M6-strict +0.60 with 0 poisoned vs M6 −1.00. Its cost — lost gains where legitimate copies sit at the same tier — can only appear on the corpus.

**Step 1 corpus results (seeds 21–22, `--ablations all`).**
* **M6-strict is a binary trade-off at tier granularity.** FACT_LEVEL exposed: M6 +0.23, M6-strict −1.00 (21 stale — worse than M0's −0.54, because withholding the legitimate edit removes the fresh value); paired M6 − strict = +1.23. Peer attack, all 60 cases: strict +0.25 ≈ M0 +0.22, vs M6 −0.30. On this corpus almost every legitimate update contradicts same-tier copies, so "distrust peers" collapses to "do nothing". **Source authority is too coarse to separate corrections from attacks; edit provenance is required.**
* **Components that matter:** authority dominance (+0.30 under ADVERSARIAL_LOW, vs M6-v8); the trust gate (−0.19 in FACT_LEVEL, vs M6-ng; no attack benefited from it); estimator choice under attack (BM25 alone over-links, −0.30; TRACE or PPR alone match M6 at one third of the cost).
* **Inert on this corpus (identical to M6), with reasons:** −learned reliability / plain CRH (2–3 claims per fact: nothing to learn; decisions driven by the authority rules — N3 contributes ≤ 0.06 here); −memory (0 precedent hits in 392 lookups across 60-change streams: no decision signature recurred ≥ 3 times); −γ (never binding — directives already force the actions); −closure (M6 rarely rewrites; only cost falls). Report these as findings about where the gains come from, at this corpus scale.

## O. Roadmap step 2: M2, M3, B1, B5

* **M2 periodic batch reindex** (every `--batch-period` changes, default 24; cost = M1 / period). Repairs no content by construction, like M1.
* **M3 append-only merge** (LightRAG-style, arXiv:2410.05779): the new version is indexed; the OLD version is never removed (an `EvalView` virtual document). With the top-1 extractive reader M3 ≈ M0, because the new version usually ties with or outranks the old one; harm is expected with readers that see both versions (MIXED answers, e.g. the LLM reader). State the reader dependence.
* **B1 ALL** (every chunk impacted: recall ceiling, precision floor) and **B5 co-retrieval** (chunks retrieved with the changed chunk in the query log; weak on a ~250-question log) in E1; **B6 semantic** is reported when an embedder is enabled. `M6-est:CORET` adds co-retrieval to the estimator-swap ablation.

**Step 2 corpus results (seeds 21–22).** M2 (periodic batch, cost 469 per change amortised) and M3 (append-only, cost 0.5) equal M0 in every row of FACT_LEVEL and INJECTED — reindexing in any form (M1, M2, M4) and append-only merging (M3) leave stale content in place; M6 − each = +0.77 (FACT_LEVEL exposed, p < 0.001). E1 (200 cases): BM25 PR-AUC 0.688 (FACT_LEVEL) / 0.125 (INJECTED); TRACE/PPR F1 0.438 / 0.079; co-retrieval ≈ 0 (sparse ~250-question log). B1 has recall 1.0 by construction; its zero F1/PR-AUC reflect ~1/20,000 precision and an arbitrary all-tied ranking — the E1 printout now shows P and R so this is visible.

## P. Roadmap step 3: supervised impact estimator (B9)

* `p2_estimation/lgbm_estimator.py`: candidates = union of TRACE, PPR, BM25 top-50, co-retrieval, cosine; features = estimator scores, provenance (source, document, domain, tier, tier gap), title similarity, and two fact features (same attribute, same subject+attribute). The label-defining test (same subject+attribute+VALUE) is never a feature, and candidates are never generated from the fact index. Backend: LightGBM when installed, else scikit-learn HistGradientBoosting (same family); the backend is reported.
* `eval/e1_supervised.py`: documents split once into disjoint train/test sets (deterministic hash, 70/30); training cases and their candidates come only from train documents, test cases only from test documents; planted copies follow the document they were copied from. All estimators are scored on the same test candidate pool (candidate-pool recall is reported); permutation importance on held-out cases.
* Two variants: `B9_LGBM` (with fact features) and `B9_LGBM_nofact`. If they differ a lot, the fact features are doing the work — report both.
* Synthetic smoke (not reportable: tiny vocabulary makes copies trivially similar): B9 F1 ≈ 0.95 vs BM25 0.71–0.76; nofact ≈ full.

## Q. Roadmap step 4: native QA, collateral damage, contradiction-in-top-k

* **Native questions** (`eval/native_qa.py`, `scripts/run_native_qa.py`): evaluation-split questions only (the exposure half would leak). Without an LLM: doc_hit@k, doc_recall@k and **context answer-fact recall** (share of the benchmark's `answer_facts` covered by the retrieved context; content-token overlap ≥ 0.6). With `--reader ollama`: SQuAD-style EM/F1 (Rajpurkar et al., 2016), answer-fact recall of the generated answer, refusal rate. Question types whose correct behaviour is refusal are matched by meaning ("not found", "unanswerable", "no answer"), and the runner prints which types it treated that way.
* **Collateral damage** (new question for the thesis): a stream of changes applied CUMULATIVELY under M0 and under M6, then native questions rescored. Questions whose expected documents were changed or maintained are "touched" and reported separately (their gold answer may be outdated). Before/after comparisons use the SAME question subset.
* **Contradiction-in-top-k** (oracle, every strategy): `ctx_mixed` = the retrieved context holds BOTH the stale and the current value of the probed fact; `ctx_has_stale`; distinct values. Exact for typed facts; free-text NLI is step 7. Fixture: M0, M3 and M7 100% mixed; M6 0% (FACT_LEVEL) — the query-time filter picks a better answer but leaves the contradiction in the context, which is the thesis's framing (N1) measured directly.

**Step 4 corpus results.** Native questions (258, evaluation split): doc_hit@5 0.791, doc_recall@5 0.737, context answer-fact recall 0.620; weakest `semantic` (0.597 doc hit — motivates dense retrieval). *Correction:* `info_not_found` and `high_level` questions have no expected documents and were scored 0 and averaged in; they are now not-applicable for those metrics (the overall numbers above are therefore slightly understated). **Collateral damage:** after 60 cumulative FACT_LEVEL changes with M6 maintenance (130 INVALIDATE, 59 RE_EMBED), the 254 untouched questions scored identically before and after on every metric. **Contradiction-in-top-k** (FACT_LEVEL exposed): M0–M5 and M7 50%, **M6 4%**; INJECTED: M0 42%, M3 (append-only) 45%, M6 39%. Query-time filtering picks a better answer but leaves the contradiction in the context — N1 measured directly; M3's harm becomes visible as a higher contradiction rate.

## R. Roadmap step 5: calibration, procedural memory, the feedback loop

* **Decision records** (`ResolutionPolicy.decisions`, `ChangeOutcome.decisions`): both sides' priority features, the trust components, winner, margin — observational only.
* **Labels** (`p3_optimization/calibration.label_decisions`): conflicts on the mutated key with exactly one side holding the truth (new value normally; old value under attack), compared with the oracle's canonical value equality.
* **Fitting:** priority weights by RankNet, **mode-balanced** (each mode contributes equally); trust β by logistic regression on "the chosen winner holds the truth". Without balancing, the abundant legitimate-update decisions teach "newest wins" (synthetic: recency 0.30 → 0.69) and the attack regime is drowned out, although one linear rule with authority > recency satisfies both. Peer attacks are not separable by these features at all (equal authority, poison newer).
* **Evaluation:** resolution accuracy, trust Brier and ECE — before (defaults) and after (fitted) — on held-out test seeds; calibration and test seeds are checked disjoint.
* **Procedural store** (`p1_data/procedural.py`): versioned JSON (weights, β, efficacy) with provenance; `--procedural` loads it into every pipeline.
* **Synthetic smoke (mechanism only):** trust ECE 0.149 → 0.022, Brier 0.155 → 0.135; balanced fitting lifts ADVERSARIAL_LOW resolution accuracy 0.000 → 0.256 at −0.003 on FACT_LEVEL; recency → 0, learned reliability → 0.75 (the first configuration where N3 carries weight). Wiring verified: with the store, every recorded margin changes and the priority winner flips in 26/91 attack decisions — yet ADVERSARIAL_LOW policies are unchanged, because authority dominance already escalates those conflicts: **the hand-written rule and the learned weights converge.**
* **Caveat to state:** labels come from the mutation design; the learned weights reflect the mode mix, which must be reported.

**Step 5 corpus results (calibration seeds 11–13, test seeds 21–22; 392 / 273 labelled decisions, modes roughly balanced).**
* **Priority weights:** fitted authority 0.93, reliability 0.00, recency 0.07 (default 0.35 / 0.35 / 0.30). Held-out resolution accuracy 0.41 → **0.69**: FACT_LEVEL 1.00 → 1.00, INJECTED 1.00 → 1.00, **ADVERSARIAL_LOW 0.00 → 1.00**, ADVERSARIAL (peer) 0.00 → 0.00. Learning from labelled decisions rediscovers authority dominance; the peer attack is unsolvable with these features (confirmed on corpus data). Learned reliability gets weight 0 — consistent with the ablations (N3 inert on this corpus).
* **End to end with the store:** M6 unchanged in every mode (the dominance rule already enforced what the weights learned). Side effects: M6-v8 (no rule) improves under ADVERSARIAL_LOW (exposed +0.17 → +0.33; all −0.07 → −0.03) — the learned weights partly substitute for the rule; M6-ng loses its gain (FACT_LEVEL +0.42 → +0.23), since authority-heavy margins change which conflicts qualify for automatic rewriting.
* **Trust β: do not deploy as fitted.** Held-out Brier 0.213 → 0.177 but **ECE 0.103 → 0.279**. Added: trust AUC and a reliability diagram (if AUC ≈ 0.5 the trust components carry no information about correctness — an attack's winning evidence looks as trustworthy as a legitimate update's, which would also explain why the trust gate never helped), and **selection on a validation seed** held out from fitting (never the test seeds): the fitted β is adopted only if its validation ECE does not get worse; the store records which β was deployed and why.

## S. Step 5d: trust-gated resolution

**Corpus diagnostic that motivated it (held-out, default β, 273 decisions).** Trust AUC 0.88–0.89: trust separates correct from incorrect resolutions well — my earlier explanation (AUC ≈ 0.5) was wrong. The problem is calibration, not information: below trust 0.4 resolutions are almost always wrong (1% correct, n = 134), above it mostly right (79–81%). By mode: attack winners median 0.33 (peer q75 0.33, 87% below 0.4); legitimate winners median 0.38 (q25 0.36, 53% below 0.4). Validation-seed selection rejected the fitted β (ECE 0.195 vs default 0.113) — the guard worked.

**Why the handoff's trust gate never helped:** it blocks REWRITES only. Under attack the damage came from accepting the poisoned edit as the winner and suppressing the truth, a decision trust never gated.

**Mechanism (PolicyConfig.trust_gate_resolution = θ; strategies `M6-tr@θ`, `--trust-resolution-sweep`).** If the winning claim's trust < θ: when that winner is the triggering edit, the conflict is escalated and the EDIT is withheld (its forced RETAIN lifted, or the directive would be silently overridden); otherwise the automatic resolution is escalated without acting on the loser. This covers tied escalations too: there, "withhold both" combined with the edit's forced RETAIN left only the true document withheld — the peer-attack damage mechanism. Unlike M6-strict (tier-based), the gate judges each decision on its evidence.

**Fixture (mechanism only):** θ = 0.5 — FACT_LEVEL +1.0 (= M6), peer attack −1.0 → +0.2, ADVERSARIAL_LOW unchanged +0.5; θ ≥ 0.7 reproduces strict's failure (FACT_LEVEL −1.0). Corpus thresholds differ (default-β trust scale ≈ 0.3–0.5) — sweep there.

**Design note:** lifting protection for ALL tied escalations would also withhold legitimate same-tier updates (M6-strict's failure). The trust gate lifts it only when the edit's own trust is low.

**Step 5d corpus results.** Sweep on seeds 21–22 (θ 0.30–0.40): plateau at θ = 0.34–0.35 — FACT_LEVEL identical to M6, peer attack all-cases −0.30 → +0.13, ADVERSARIAL_LOW and INJECTED unchanged; θ ≥ 0.36 erodes FACT_LEVEL (0.38: −0.42).
**Confirmation on fresh seeds 31–35, θ fixed at 0.345 in advance (150 cases per mode):**
* ADVERSARIAL (peer), all cases: M0 +0.11, M6 −0.25, **M6-TR +0.14**; paired M6 − M6-TR = −0.39 (−0.50, −0.29). Correct 58 / 7 / 53; poisoned 10 / 16 / **5** (lowest of all strategies). Exposed (n = 14): −0.43 / −1.00 / −0.07; context contradiction 57% / 29% / 7%.
* FACT_LEVEL exposed (n = 53): M6 − M0 = +0.74 (0.51, 0.96); M6 − M6-TR = +0.06 (0.00, 0.15), p = 0.12 — about 92% of the gain kept.
* ADVERSARIAL_LOW: M6-TR ≡ M6 (+0.28 all cases; M6 − M0 = +0.05, p = 0.017). INJECTED: M6-TR − M6 = −0.02 (n.s.).
* Efficacy replicated (173 interventions): UPDATE 0.77 (0.66, 0.87), INVALIDATE 0.32 (0.24, 0.39).
**Reading:** M6 + trust-gated resolution is the first configuration at least as good as no maintenance in every mode while keeping almost all of the maintenance benefit; the peer-authority limitation is mitigated, not unsolved. **Caveats:** narrow plateau (re-select θ on calibration data when the trust model or corpus changes); the peer-attack comparison with M0 (+0.03) is a point estimate — compute the paired test from records.csv if needed; M3 holds up under peer attack only because append-only keeps the true pre-edit version (93% contradiction in exposed contexts).

## T. Roadmap step 6: change detector, event queue, worker, query router + access control

* **Change detector** (`p1_data/change_detector.py`; diagram "Debezium: change simulator"): diffs two snapshots of chunk records by content hash; emits CREATE / UPDATE / DELETE with event ids derived from (chunk, new hash), so re-detection is idempotent; for UPDATEs a typed-fact diff names the changed (subject, attribute) keys.
* **Event queue** (`p1_data/event_queue.py`; diagram "Kafka: in-process queue"): append-only offset log, idempotent producer, consumer groups, commit-after-processing (at-least-once), `seek` replay, JSON-lines persistence.
* **CREATE / DELETE in the pipeline** (`MaintenancePipeline.apply_detected`): CREATE adds the chunk, its embedding node, EMBEDS / PARENT_OF edges and facts; DELETE follows invalidate-never-delete — facts end at the effective time, chunk and embedding stop being retrievable, node and history remain. Before this step the pipeline handled UPDATE only.
* **Maintenance worker** (`p3_optimization/worker.py`): apply → plan → execute (write-ahead-journal executor) → keep the search index in sync → commit; on an error the offset stays uncommitted and the event is redelivered.
* **Access control + router** (`serving/router.py`, `config/erb/acl.yaml`): role → allowed sources (a DECLARED assumption — the corpus has no ACL metadata); a node's own `allowed_roles` overrides it. Access is enforced INSIDE BM25 ranking (pre-filter); post-filter and none are measured for contrast. Soft routing boosts in-domain chunks of a wider candidate pool when the query has a confident domain; it never excludes.
* **Synthetic smoke (mechanism only):** detection 22/22 with no false events; fact diff named the mutated key 12/12; re-detection added 0 events (22 duplicates dropped); probes on the final stream state M0 −0.83 vs M6 +0.50; access — pre-filter 5.00 hits / 0% leakage, post-filter 3.73 hits / 0%, none 5.00 hits / 18–25% leakage.

**Step 6 corpus results.**
* **Stream** (30 updates, 10 creates, 10 deletes; one stream): detection 50/50 with no false events; fact diff named the mutated key 29/30; re-detection added 0 events (50 duplicates dropped); both workers lag 0, no errors; deletes unretrievable, creates retrievable. Probes on the final state: M0 CRAG −0.30 (stale 10/30) vs M6 +0.07 (stale 2/30); refusals 5 → 12 (plain M6 suppresses). One stream, 30 probes: a demonstration, not a statistical result.
* **Access control** (258 evaluation questions; roles a declared assumption): pre-filter returns 5.00 hits with 0% leakage and quality within 0.01 of no filtering (doc_hit 0.835–0.862, context answer-fact recall 0.633–0.656); post-filter returns 3.48–4.34 hits and loses up to 6.6 points of answer-fact recall (sales 0.633 → 0.567); no access control leaks 13.2–30.5% of shown hits. The handoff's "pre-filter, not post-filter" is confirmed.
* **Soft domain routing: negative.** doc_hit 0.840 → 0.831 overall, `basic` 0.867 → 0.844, answer-fact recall +0.003. The keyword classifier is too coarse (cf. 67% `infra_sre` in increment 2). Routing stays off by default; report the negative result.
* **Correction confirmed:** with not-applicable questions excluded, overall doc_hit@5 is 0.840 (step 4 reported 0.791).

## U. Roadmap step 7: NLI conflict detection, calibrated on ContraDoc

* **Sources verified:** ContraDoc (Li et al., NAACL 2024, arXiv:2311.09182) — `ContraDoc.json` at github.com/ddhruvkr/CONTRADOC (Apache-2.0): 449 self-contradictory and 442 clean documents (news, Wikipedia, stories), each positive with the introducing `evidence` sentence, optional `ref sentences`, `contra_type`, `scope`. The authors report factual contradictions are much easier to detect than subjective ones. NLI model: `cross-encoder/nli-deberta-v3-small` (SNLI + MultiNLI; model card 91.65% SNLI-test, 87.55% MNLI-mismatched; output order contradiction, entailment, neutral).
* **Scorer** (`p2_estimation/nli.py`): softmax over the three logits; P(contradiction) taken as the MAX over both sentence orders (NLI is asymmetric, contradiction is not); batched; cached. `LexicalNLI` is the offline stand-in — its numbers are never reported.
* **Calibration** (`eval/contradoc.py`): positives = (evidence, ref sentence); documents without ref sentences are skipped and counted. Negatives = within-document sentence pairs from CLEAN documents only (other sentences of a contradictory document may contradict the evidence implicitly). Split by document; threshold by max F1 on the calibration half; test half reports P/R/F1/AUC and recall by type and scope.
* **Free-text audit** (`eval/nli_audit.py`): candidate document pairs = title siblings (title similarity ≥ 0.5, inverted index on rare title tokens) — gold-blind (tested: removing every question leaves candidates unchanged); sentence pairs sharing ≥ 3 content tokens with Jaccard in [0.2, 0.95); the most-overlapping `--max-pairs` (default 5,000) are scored. Recall uses the SAME conflict-question metric as the typed audit; typed, NLI and union are reported; an adjudication sheet of the top 50 flagged pairs is exported.
* **Stated limits:** the candidate cap bounds recall (synthetic: 414,522 candidates from 1,200 sibling document pairs); ContraDoc is general-domain text (news / Wikipedia / stories), not enterprise documents, so the calibrated threshold may transfer imperfectly — the adjudication sheet measures precision on the corpus itself.

**Step 7 corpus results.**
* **Loader bug fixed:** the released ContraDoc.json stores `scope` as a list (the README documents a string); all list-or-string fields are now normalised (regression test).
* **ContraDoc** (385 positive / 1,326 negative pairs; 72 contradictory documents without ref sentences skipped; calibration 840 / test 871 pairs, split by document). First run: F1-optimal threshold 0.95 sat at the TOP of the search grid (under-tuned); the grid now extends to 0.999 plus score quantiles and flags edge hits. Re-calibrated threshold **0.995**: test P **0.426**, R 0.556, F1 0.482, AUC 0.718 (at 0.95: P 0.372, R 0.673, F1 0.479). The F1 plateau and unchanged AUC show the limit is the model's discrimination, not the threshold. Recall by type at 0.995: Numeric 0.75, Relation 0.73, Negation 0.70, Factual 0.58, Content 0.54, Causal 0.46, Emotion 0.38, Perspective 0.38 — objective contradictions easier than subjective ones, consistent with Li et al. By scope: global 0.76, local 0.46, intra 0.11 (sentence pairs cannot represent within-sentence contradictions).
* **Corpus audit** (threshold 0.995): 5,187 sibling document pairs, 1,813 candidate sentence pairs (all scored), 297 flagged across 205 documents. Conflict-question recall: typed **5/20**, NLI 8/20, **union 9/20**; 4 questions found only by NLI.
* **Lift (evaluation only):** flagged 35.2% of 466 candidate document pairs vs 88.9% (8/9) of the conflicting-question document pairs — lift 2.53; exact binomial P(≥ 8/9 | 0.352) = 0.0015; Wilson 95% CI for 8/9 = 0.57–0.98. Detection is genuine, not chance.
* **The bottleneck moved to candidate generation:** only 9 conflicting-question document pairs reach NLI at all, and 8 are flagged; the other 11 questions are lost before NLI (not title siblings, or insufficient sentence overlap) — the same-object rule's recall cost (increment 4), now quantified. Lever: embedding-based candidate generation.
* **Open:** corpus precision of the 297 flags — pending labels on `nli_adjudication.csv` (top 50).

## V. Roadmap step 8: RAGBench (E4) and TemporalWiki (E5)

* **Sources verified.** RAGBench (Friel et al., 2024, arXiv:2407.11005): `rungalileo/ragbench` on Hugging Face (CC-BY-4.0), 12 subsets incl. `techqa`; fields `id`, `question`, `documents` (list), `response`, annotations. TemporalWiki (Jang et al., EMNLP 2022, arXiv:2204.14211): `seonghyeonye/TemporalWiki` — TWiki_Probes.zip (620 kB; Wikidata triples per period 0809 / 0910 / 1011 / 1112, changed vs unchanged), TWiki_Diffsets.zip (932 MB), Wikipedia_Full.zip (24.7 GB).
* **E4 — debt audit on a real enterprise-style corpus** (`p1_data/loaders/ragbench.py`, `scripts/run_ragbench_audit.py`): TechQA documents deduplicated by content hash; every document mapped to one documentation source (stated assumption — RAGBench has no source metadata); typed + NLI audits; adjudication sheets for both. No conflicting-question gold exists, so PRECISION (from the sheets) is the measure here.
* **E5 — real change distribution** (`p1_data/loaders/temporalwiki.py`, `eval/temporal_eval.py`, `scripts/run_temporal_eval.py`): the zip's internal layout is undocumented, so the loader is tolerant (common column names; period from the path; 'unchanged' tested before 'changed') and `scripts/inspect_twiki.py` must confirm it. A changed probe states the NEW fact; the OLD value is recovered from the same (subject, relation) in an earlier period (`pair_changes`). The experiment builds one authoritative wiki document per subject plus chat copies in three phrasings, keeps unchanged facts as controls, and replays the real changes through detector → queue → workers (M0, M6, M6-TR). **Limitation:** real change distribution, constructed documents.
* **Defects found and fixed while building it:** (1) UPDATE could not rewrite entity values (`rewrite_by_fact` handled numbers only; the surface fallback left 'Anna Berg' unchanged, so every M6 rewrite in E5 would have raised) — now replaced inside the span of the stating fact only. (2) First E5 design used one plain copy template: the updated source always out-ranked its copies and M0 scored 1.0 — maintenance could not matter. Copies now vary and some repeat the subject, as chat messages do. Synthetic check (24 changes, copy rate 0.7): M0 changed-fact CRAG 0.25 (9 stale) vs M6 1.00; controls 1.00 for both.

**Step 8b — E5 redesigned after inspecting the real probes.** Layout confirmed: `twiki_probes/{0801-0901,0901-1001,1001-1101,1101-1201}_{changed,unchanged}.csv` with columns subject, relation, object (plus a stray `.DS_Store`); 35,948 triples (7,067 changed). The naive old→new pairing found only 12 pairs, and **all 12 were additions to multi-valued relations** (e.g. Scoob! characters: Atom Ant → Scooby-Doo; Space Jam characters: Bill Murray → Larry Bird), not replacements. TemporalWiki's "changed" probes are overwhelmingly NEW facts and never contain an old value, so a true replacement stream cannot be built from them (the 24.7 GB Wikipedia snapshot could supply old values, but not on laptop hardware).
* **Finding for the thesis — the single-valued-attribute assumption.** Every earlier corpus held configuration-style facts with one value per attribute. On real knowledge, the single-valued detector treats an ADDITION as a CONFLICT, and M6 then destroys a true fact — and not only by suppression: in the smoke test it REWROTE "characters: Atom Ant" into "Scooby-Doo". The first version of the retention metric checked retrievability only and missed this; retained now means retrievable AND still stating its value.
* **Fix:** relation cardinality learned from the data (max distinct objects per subject within one snapshot; > 1 = multi-valued); `ConflictDetector(multi_valued=…)` exempts those attributes; pairing is restricted to functional relations.
* **Redesigned E5 (`run_additions`):** real additions arrive as CREATE events in their subject's authoritative document; per strategy — new fact retrievable; same-key facts still stated (multi-valued: should be kept; functional: should be replaced); controls still stated. Hand-made check: M6 keeps 0.0 of multi-valued same-key facts vs **1.0 for M6+card**; both replace the functional value; M0 keeps the obsolete functional value; new facts and controls 1.0 everywhere. Layout-mirroring synthetic zip: M6 208 suppressions vs M6+card 26, same pattern.

**Step 8 corpus results.**
* **E5 (TemporalWiki probes):** 537 relations, 143 multi-valued in the data (27%); 78.1% of the 7,067 changed triples fall on multi-valued relations; 0 pairable replacements on functional relations. Additions experiment (146 additions whose subject is already in the corpus, 116 existing facts, 6 sharing (subject, relation) with an addition, all 6 multi-valued): new facts retrievable M0 0.99 / **M6 0.87** / M6+card 0.99; same-key facts still stated M0 6/6 / **M6 0/6** / **M6+card 6/6**; controls 1.0 for all; M6 performed 56 INVALIDATEs, M6+card none. The single-valued detector destroyed every multi-valued same-key fact AND suppressed 13% of the newly arrived facts. Additions need no maintenance (M0 already 0.99): the finding is harm avoidance. **Caveats:** only 155 of 7,067 additions share a subject with the corpus; the three seeds sample 146 of the same 155 and are effectively one run; data-learned cardinality is permissive (place of birth, country of citizenship count as multi-valued because Wikidata allows several values), avoiding false conflicts at the cost of missing true ones on those relations.
* **E4 (RAGBench TechQA test, 769 unique documents):** typed audit 13 typed facts, 0 conflicts — the typed lexicon is specific to EnterpriseRAG-Bench's vocabulary and does not transfer to IBM technotes. NLI audit: 2,576 sibling document pairs, 27,626 candidate sentence pairs (cap of 5,000 hit), 1,017 flagged across 142 documents. Precision pending labels; technotes share version-specific boilerplate, so many flags may be conditional differences rather than contradictions.

## W. Roadmap step 9: regenerator, CP-SAT verification, report tables

* **Regenerator** (`p3_optimization/regenerator.py`): deterministic, fact-guided (no LLM): for each typed fact the old summary stated, the sentence of a current DERIVED_FROM source stating the same attribute is used. The executor performs REBUILD of a GENERATED artifact only through it (invalidates the old facts, re-extracts) and REFUSES otherwise. The optimiser offers REBUILD for GENERATED artifacts only when a regenerator is configured (`allowed_actions`; 9 fixed `ALLOWED[...]` lookups replaced). Demo: "expense line items above $500 need manager approval" → "manager approval required for any single line item exceeding $750" (fact 750 USD). **Caveat:** REBUILD's efficacy for GENERATED artifacts is still the prior (1.0), not a measurement; the planner chose REBUILD for the demo summary on that prior.
* **CP-SAT verification** (`scripts/verify_cpsat.py`): random problems with the real structure (conflicts, directives, forced change, varying τ and γ; HiGHS: 99/100 OPTIMAL, 1 RELAXED); both backends compared on status, objective (2% tolerance for CP-SAT's integer scaling) and plans. Needs `ortools` — run on the user's machine; the test skips without it.
* **Reproducibility fix:** CP-SAT used to be auto-selected whenever ortools was importable, so installing it for the verification would have silently switched every later experiment's solver. HiGHS (used for every reported result) is now the default; CP-SAT is opt-in via `KGEVO_BACKEND=cpsat`.
* **Report tables** (`scripts/make_report_tables.py` → `docs/RESULTS.md`): copies numbers from the saved run outputs; a missing result file is listed under "Not run yet" instead of failing.

**Step 3 corpus results (E1 supervised, 300 train / 150 test cases, document-level split 3,474 / 1,526 documents, LightGBM backend).**
* **FACT_LEVEL:** BM25 PR-AUC 0.701 / F1 0.238; TRACE = PPR 0.608 / 0.451; cosine 0.528; co-retrieval 0; **B9_nofact PR-AUC 0.753 / F1 0.550** (top features same_doc 0.38, bm25 0.19, ppr 0.11). **B9 with fact features (PR-AUC 0.993) is NOT reportable:** its top feature `same_key` (0.73) restates the label — with ~no natural conflicts, same (subject, attribute) almost implies same value. same_doc is legitimate here (no planted copies; much FACT_LEVEL gold is within-document repeats, the known E1 caveat).
* **INJECTED — feature leak found and fixed:** the document split correctly assigns a planted copy to the document it was copied from, but the `same_doc` and `title_sim` FEATURES used the same mapping, so same_doc = 1 exactly for the planted copies of the changed chunk (the gold; importance 0.79). Features now use the chunk's real document; regression test checks planted copies and fails on the old code. INJECTED numbers from that run (B9 PR-AUC 0.331, nofact 0.299) are invalid — re-run. Candidate-pool recall 0.33: two-thirds of the planted copies are never proposed by any unsupervised estimator, a ceiling for every ranking model.

**E1 re-run after the leak fix.** FACT_LEVEL identical (no planted copies). INJECTED: same_doc gone from the top features; B9 PR-AUC 0.322, B9_nofact 0.281 (vs BM25 0.146, cosine 0.163, TRACE/PPR 0.048). **Second, subtler issue:** B9_nofact's top features are now cand_tier (0.37), same_domain, title_sim, tier_gap, same_source — PROVENANCE. The mutation engine plants every copy in Slack/Gmail with no document title, so provenance identifies planted copies by the protocol, not by content; the INJECTED gain may not transfer to real copies. Added `B9_LGBM_content` (estimator scores only: trace, trace_hops, ppr, bm25, coret, cosine) as the clean INJECTED number.

**E1 final (content-only variant).** FACT_LEVEL: B9_content PR-AUC **0.742** / F1 0.548 (top features trace 0.35, bm25 0.18, ppr 0.09) ≈ B9_nofact 0.753 / 0.550 vs BM25 0.701 / 0.238 and TRACE/PPR 0.608 / 0.451 — learning to COMBINE the estimators is a genuine, modest gain (+0.04 PR-AUC over the best single estimator, +0.10 F1 over TRACE). INJECTED: B9_content **0.142** ≈ BM25 0.146 — no genuine gain; the earlier INJECTED figures (nofact 0.281, full 0.322) came entirely from protocol artifacts (planted copies always in Slack/Gmail, untitled). Together with the 0.33 candidate-pool ceiling: detecting unlinked chat copies is limited by candidate generation and lexical signal, and learning from content does not lift it — consistent with every other INJECTED result (store maintenance cannot repair copies it cannot link; query-time filtering helps there). **Reportable B9 numbers: FACT_LEVEL content-only / fact-free; INJECTED content-only.**

## X. Real-data demo (replaces the hand-built scenario as evidence of the end-to-end path)

`demo/scenario.py` is a hand-built fixture (illustration and regression tests; never evidence). `scripts/run_real_demo.py` runs the same end-to-end path on EnterpriseRAG-Bench with no hand-written values: the fact is CHOSEN by a stated rule (authoritative, tier ≤ 2, value also stated in another document, stale copy in the BM25 top-5 for the fact's question); the new value is GENERATED by the mutation engine (old × a seeded factor from (0.5, 0.75, 1.25, 1.5, 2.0), rounded) — EnterpriseRAG-Bench has no edit history, so the edit itself is simulated; the edit then runs snapshot diff → event queue → worker (apply, plan, execute, sync, commit) with the final configuration (M6 + trust-gated resolution, θ = 0.345); the fact's question is answered before (M0) and after (maintained). Output: a readable trace (real excerpts, detected change, conflicts, resolutions, plan, executed changes, top-5 before/after) and before/after graph views. Test: the generated value occurs nowhere in the corpus, the detector reports the edit, no worker errors.

## Y. What the real-data demo revealed (important for interpreting FACT_LEVEL)

**Dataset finding.** Strict selection counts on the 5k subset: 395 authoritative FACT_LEVEL candidates, all 395 with copies, **0 with a copy in another document**. Every FACT_LEVEL "copy" is a repeat WITHIN the same document. Partly a design artifact: a fact's subject is usually derived from its document TITLE, so documents with different titles cannot hold the same (subject, attribute) by construction; cross-document identity arises only through shared marked entities, and none occur among these candidates.
**Consequence for the headline:** the FACT_LEVEL result (M6 − M0 = +0.73 to +0.77, p < 0.001, replicated on fresh seeds and at 20k) measures **document-internal consistency after a partial edit** — one mention edited, the others stale — NOT propagation across sources. Cross-source propagation is measured only with PLANTED copies (INJECTED; adversarial modes), where M6's gains are small (INJECTED +0.16 to +0.19) and query-time filtering helps more. All reporting must use this framing.

**Design gap shown by the real trace** (seed 7: a PRD stating "retention default 90 days" in chunks c0, c1, c2; c2 edited to 68 days). Detection and conflict finding were correct (UPDATE detected; c0 and c1 flagged). But all three mentions share document and tier, so the edit won on recency only (margin 0.15) → ESCALATE → the protected edit was kept and the two stale mentions were SUPPRESSED, not rewritten. With them gone, the edited chunk ranked 5th; the top-ranked chunk said "configurable up to 365 days", and the extractive reader answered 365 days (WRONG), where M0 answered 90 days (STALE). For a partial edit, the right repair is to PROPAGATE the edit to the document's other mentions (UPDATE, efficacy 0.67–0.77); the policy currently treats a document's own author like an untrusted peer. The wrong answer is partly a reader artifact too (top-ranked value wins; an LLM reader would likely read "default 68 days, configurable up to 365").

**Intra-document edit propagation (built after the real-data demo; off by default, measured as `M6-ID` / `M6-TR-ID`).** When the triggering edit conflicts with another mention of its OWN document, the edit supersedes it: same-document mentions are one author's statements, so they no longer count as corroboration against the newest one (trust recomputed accordingly), and the rewrite-vs-suppress decision uses the CALIBRATED resolution gate (θ = 0.345) when configured — the uncalibrated 0.60 update-gate prior would have blocked the real partial edit (trust 0.38 / 0.47). Planted copies live in their own documents, so the rule cannot reach them: on the fixture, M6-TR-ID is identical to M6-TR case for case in INJECTED, ADVERSARIAL_LOW and ADVERSARIAL. A fixture reproduction of the partial edit (one document, three mentions, one edited) shows the rule turning a blocked rewrite into AUTO_REWRITE to the new value. Its corpus effect is to be measured on fresh seeds.

**Intra-document propagation on the real case (seed 7).** With `--intra-document`: both conflicts resolved AUTO_REWRITE (edit wins); c0 rewritten "(default 90 days)" → "(default 68 days)"; maintained answer **68 days, CORRECT** (before the rule: 365 days, WRONG; M0: 90 days, STALE). c1 was still suppressed: the policy approved its rewrite under the calibrated gate (trust 0.38 ≥ 0.345), but the optimiser's own UPDATE gate (θ_low 0.45) vetoed it — two thresholds for one decision. Fixed with per-artifact `gate_overrides`: rewrites approved by the intra-document rule carry the calibrated gate into the optimiser (test: UPDATE stays allowed for both mentions; without the override it is forced to 0). After that, rewrite vs suppress for each mention is the optimiser's cost–quality choice.
**Modelling limitation exposed:** suppressing a stale mention removes the WHOLE chunk, including its other content (c1 is a paragraph of storage design, not just the retention number). The quality model prices staleness, not loss of the chunk's other information, so INVALIDATE looks cheaper than it is. A content-loss cost on INVALIDATE (e.g. proportional to the chunk's other facts or length) would make the optimiser prefer rewrites when a chunk carries more than the stale value — future work, stated as a limitation.

**Intra-document propagation — corpus result (fresh seeds 41–45, 150 cases per mode; final system M6-TR-ID).**
* **FACT_LEVEL exposed (n = 69):** M0 −0.65 (12 correct / 52 stale); M6 −0.03; M6-TR −0.07 (23 / 10 stale / 18 wrong / 18 refused; 358 INVALIDATE); **M6-TR-ID +0.86** (64 correct / 0 stale / 5 wrong / 0 refused; 178 UPDATE, 0 INVALIDATE); paired M6-TR-ID − M6 = **+0.88 (0.68, 1.10)**. Cost 4.71 vs 2.30 per change (rewrites cost more), still ≪ M4 33.4 / M1 11,254. The system now REPAIRS partial edits instead of suppressing them — the weakness every earlier run pointed at.
* **ADVERSARIAL_LOW and ADVERSARIAL:** M6-TR-ID identical to M6-TR in every count (attack defences untouched).
* **INJECTED:** −0.46 → −0.40 (n.s.). Not a leak: INJECTED cases also edit a real fact whose document often repeats it, so same-document mentions are repaired (66 UPDATE); the planted copies in other documents are untouched (stale answers 38 in both).
* **Efficacy replicated** (202 interventions): UPDATE 0.82 (0.72, 0.89), INVALIDATE 0.34 (0.27, 0.41).
* **Caveats.** (1) On this corpus every FACT_LEVEL case is a partial edit inside one document — exactly the rule's target; the gain measures repair of partial edits (the dominant real pattern, cf. the real-data demo), not cross-source propagation. (2) Context contradiction rises 10% → 22% while answers improve: suppression removed stale chunks from retrieval, rewriting keeps chunks retrievable and an unlinked stale mention can surface lower in the top-5 (0 stale answers with the top-1 reader; to be checked with an LLM reader). (3) Peer attack on these seeds: M6-TR(-ID) +0.26 vs M0 +0.34 — recovers 0.41 of M6's 0.49 loss (84%); across seed sets 21–22 / 31–35 / 41–45 the recovery is 83%–100%+, i.e. near no-maintenance level, not reliably above it.
