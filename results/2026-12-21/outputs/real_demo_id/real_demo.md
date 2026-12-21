# Real-data demo (EnterpriseRAG-Bench)

**Selection rule:** authoritative (tier <= 2) fact with a copy elsewhere (RELAXED: same-document copies allowed — the strict rule found none), whose stale copy reaches the BM25 top-5 for the fact's question — seed 7, 5 candidate(s) examined.

**Strict rule counts:** {'authoritative_candidates': 395, 'with_a_copy': 395, 'with_copy_in_other_document': 0, 'stale_copy_in_top_k': 0}

## 1. The fact (real corpus text)

- **customer_network_access_pledge_prd_raw_notes / retention = 90 days** in `dsid_0bf7f084ae2043c5b5be7c8edce2622b#c2` — "Customer Network Access Pledge - PRD (raw notes)" (google_drive, tier 2)
- > - Retention default 90 days; configurable per-tenant up to 365 days. C. Approval gates - Two modes: pre-approval (ticket-based / scheduled) and emergency (break-glass)…

**Real copies of the value (2):**

- `dsid_0bf7f084ae2043c5b5be7c8edce2622b#c0` — "Customer Network Access Pledge - PRD (raw notes)" (google_drive, tier 2, same document)  
  > …d handshake token, and a tamper-evident digest. 3) Expose an API for customers to query audit bundles and a short retention policy (default 90 days) with export capability for legal/compliance reasons. 4) Build an approval gate flow (can be manual or API-driven) that integrates with cus…
- `dsid_0bf7f084ae2043c5b5be7c8edce2622b#c1` — "Customer Network Access Pledge - PRD (raw notes)" (google_drive, tier 2, same document)  
  > …trol plane for fast lookup. - API: GET /customers/{id}/evidence/{operation_id} returns bundle + signed digest metadata. - Retention default 90 days; configurable per-tenant up to 365 days. C. Approval gates - Two modes: pre-approval (ticket-based / scheduled) and emergency (break-glass)…

## 2. The simulated edit (generated, not typed)

- **90 days → 68 days** — old value x a factor drawn with the seed from [0.5, 0.75, 1.25, 1.5, 2.0], rounded
- New text: > - Retention default 68 days; configurable per-tenant up to 365 days. C. Approval gates - Two modes: pre-approval (ticket-based / scheduled) and emergency (break-glass). - Pre-approval flow: customer creates ticket (or uses Redwood concierge) -> ticket includes planned action + pledge reference -> ticket is acknowledged by operator -> operation executed only after acknowledgement payload includes customer_handshake_to…

## 3. Change detection (snapshot diff)

- **UPDATE** `det:dsid_0bf7f084ae2043c5b5be7c8edce2622b#c2:cd993656` — changed facts [('customer_network_access_pledge_prd_raw_notes', 'retention')]; removed [('customer_network_access_pledge_prd_raw_notes', 'retention', '90 days')]; added [('customer_network_access_pledge_prd_raw_notes', 'retention', '68 days')]

## 4. Conflicts the pipeline found (2)

- `dsid_0bf7f084ae2043c5b5be7c8edce2622b#c1` = 90 days  vs  `dsid_0bf7f084ae2043c5b5be7c8edce2622b#c2` = 68 days  (NUMERIC_MISMATCH)
- `dsid_0bf7f084ae2043c5b5be7c8edce2622b#c0` = 90 days  vs  `dsid_0bf7f084ae2043c5b5be7c8edce2622b#c2` = 68 days  (NUMERIC_MISMATCH)

## 5. Resolution

- dsid_0bf7f084ae2043c5b5be7c8edce2622b#c1 = 90 days  vs  dsid_0bf7f084ae2043c5b5be7c8edce2622b#c2 = 68 days → winner `dsid_0bf7f084ae2043c5b5be7c8edce2622b#c2` (margin 0.15, trust 0.384)
- dsid_0bf7f084ae2043c5b5be7c8edce2622b#c0 = 90 days  vs  dsid_0bf7f084ae2043c5b5be7c8edce2622b#c2 = 68 days → winner `dsid_0bf7f084ae2043c5b5be7c8edce2622b#c2` (margin 0.15, trust 0.469)
- directive **AUTO_REWRITE**: winner `dsid_0bf7f084ae2043c5b5be7c8edce2622b#c2`, loser `dsid_0bf7f084ae2043c5b5be7c8edce2622b#c1`
- directive **AUTO_REWRITE**: winner `dsid_0bf7f084ae2043c5b5be7c8edce2622b#c2`, loser `dsid_0bf7f084ae2043c5b5be7c8edce2622b#c0`

## 6. Plan (optimiser status: OPTIMAL) and execution

- **UPDATE** `dsid_0bf7f084ae2043c5b5be7c8edce2622b#c0` — impact=0.90; update_trust=0.47; policy=AUTO_REWRITE (cost 3.0)
- **UPDATE** `dsid_0bf7f084ae2043c5b5be7c8edce2622b#c1` — impact=0.90; update_trust=0.38; policy=AUTO_REWRITE (cost 3.0)
- **RE_EMBED** `emb:dsid_0bf7f084ae2043c5b5be7c8edce2622b#c0` — impact=0.90; closure: chunk rewritten (cost 0.5)
- **RE_EMBED** `emb:dsid_0bf7f084ae2043c5b5be7c8edce2622b#c1` — impact=0.90; closure: chunk rewritten (cost 0.5)
- **RE_EMBED** `emb:dsid_0bf7f084ae2043c5b5be7c8edce2622b#c2` — impact=0.62; closure: chunk rewritten (cost 0.5)

`dsid_0bf7f084ae2043c5b5be7c8edce2622b#c0` (google_drive)
- before: > …r-evident digest. 3) Expose an API for customers to query audit bundles and a short retention policy (default 90 days) with export capability for legal/compliance reasons. 4) Build an approval gate flow (can be manual or API-dr…
- after:  > …r-evident digest. 3) Expose an API for customers to query audit bundles and a short retention policy (default 68 days) with export capability for legal/compliance reasons. 4) Build an approval gate flow (can be manual or API-dr…

`dsid_0bf7f084ae2043c5b5be7c8edce2622b#c1` (google_drive)
- before: > …API: GET /customers/{id}/evidence/{operation_id} returns bundle + signed digest metadata. - Retention default 90 days; configurable per-tenant up to 365 days. C. Approval gates - Two modes: pre-approval (ticket-based / schedule…
- after:  > …API: GET /customers/{id}/evidence/{operation_id} returns bundle + signed digest metadata. - Retention default 68 days; configurable per-tenant up to 365 days. C. Approval gates - Two modes: pre-approval (ticket-based / schedule…

`dsid_0bf7f084ae2043c5b5be7c8edce2622b#c2` (google_drive)
- before: > - Retention default 90 days; configurable per-tenant up to 365 days. C. Approval gates - Two modes: pre-approval (ticket-based / schedule…
- after:  > - Retention default 68 days; configurable per-tenant up to 365 days. C. Approval gates - Two modes: pre-approval (ticket-based / schedule…

## 7. The answer to the fact's question

**Question:** What is the retention period for customer network access pledge prd raw notes?

**M0 (change only, no maintenance):** answer `90 days` → **STALE**

  1. `dsid_0bf7f084ae2043c5b5be7c8edce2622b#c0` (google_drive, tier 2) — states the fact
  2. `dsid_0bf7f084ae2043c5b5be7c8edce2622b#c4` (google_drive, tier 2)
  3. `dsid_0bf7f084ae2043c5b5be7c8edce2622b#c1` (google_drive, tier 2) — states the fact
  4. `dsid_0bf7f084ae2043c5b5be7c8edce2622b#c3` (google_drive, tier 2)
  5. `dsid_37db737f77a6446883ddf996621ff64f#c3` (confluence, tier 1)

**M6-TR (maintained):** answer `68 days` → **CORRECT**

  1. `dsid_0bf7f084ae2043c5b5be7c8edce2622b#c0` (google_drive, tier 2) — states the fact
  2. `dsid_0bf7f084ae2043c5b5be7c8edce2622b#c4` (google_drive, tier 2)
  3. `dsid_0bf7f084ae2043c5b5be7c8edce2622b#c1` (google_drive, tier 2) — states the fact
  4. `dsid_0bf7f084ae2043c5b5be7c8edce2622b#c3` (google_drive, tier 2)
  5. `dsid_37db737f77a6446883ddf996621ff64f#c3` (confluence, tier 1)
