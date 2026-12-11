# `qset_v2` Pilot 2 Report (Prompt Caching, Compaction & Small-Model Smoke)

**Date:** 2026-12-03 / 2026-12-04  
**Corpus:** about 520 publicly available academic research papers (not redistributed)  
**Scope:** 8-question `qset_v2` pilot across 6 setups (`42` runs) verifying prompt caching, 200k compaction, server-side abort, and grader fixes, plus a 15-run small-model agent smoke test (`Gemma 4 26B / 4B / 2B`). All dollar figures are per-question list-price estimates in USD.

---

## Executive Summary

1. **Prompt caching works and cuts Vertex agent costs 3 to 4.6×.** Keeping `systemInstruction` byte-identical across turns and sending the turn-budget note as an ephemeral trailing `user` part yielded **77 to 87% aggregate cache hits** across `P3` (`gemini-4-hydrogen`, 82.7%), `P4` (`gemini-3.5-flash`, 77.4%), and `P5` (`gemini-3.8-flash`, 87.1%). Even the 93-paper `v2_05` enumeration on `P3` dropped from $9.45 uncached to **$2.38 cached** (83.7% cached).
2. **`P3` (`gemini-4-hydrogen`) achieved near-perfect accuracy at $0.76/Q.** Across all 8 pilot questions, `P3` scored **100.0% Key-Fact**, **99.8% Extracted Recall** (92/93 on `v2_05`, 100% on every other list question), **100.0% Cited Recall**, **0 must-not**, and **0 invented**, with 0 timeouts, 0 turn-cap hits, and 0 cost-cap aborts.
3. **`P5` (`gemini-3.8-flash`) is the cost-efficiency standout at $0.30/Q.** It scored **97.9% Key-Fact**, **98.8% Extracted Recall** (85/93 on `v2_05`, 100% on all other list questions), **97.2% Precision**, **0 must-not**, and **0 type-(b) hallucinations** (1 type-(a) cited external reference).
4. **200k compaction (`P2c`) costs *more* than 1M context (`P2`) once caching is fixed.** Because DK's compaction mutates older tool results at the start of the transcript from turn 4 onward, it invalidates Vertex implicit prefix caching on every subsequent turn: `P2c` dropped from **84.8 to 87.0% cached** (1M) to **1.0 to 1.1% cached** (200k), triggering the $4.00 per-question cost guard and aborting on both `v2_03` ($4.05 vs `P2`'s $2.91 completed) and `v2_05` ($4.19 vs `P2`'s $3.13 across 12 turns).
5. **Slow `gemini-4-neon` turns suffer intermittent implicit-cache misses and latency bottlenecks.** On `P2` (1M ctx), Neon finished 6/8 questions cleanly (all 100% KF, 100% Recall), but `v2_01` tripped the $4.00 guard after 9 turns (44.0% cached due to 0%-cache replica/TTL misses on slow turns 4, 7, 8), `v2_26` fell to 19.0% cached ($3.44, 629s), and `v2_05` hit the 900s wall-clock timeout after 12 turns ($3.13 pre-timeout, 87.0% cached).
6. **Gemma 4 26B A4B (`P1`) honored `reasoning_budget=2048` exactly** (cutting median time to 54.8s and capping `v2_20` at 2,048 thinking tokens vs 14,995 in Pilot 1), scored **49.8% KF** / **43.4% Ext. Recall** / **100.0% Precision** / **0 type-(b) hallucinations**, and freed 100% of its 25 GiB memory footprint upon instance restart.

---

## 1. Evaluated Build Patches & Part A Verifications

The Pilot 2 scratch build combined the Round 3 Gemma 4 GGUF Jinja chat wrapper (`patches/core/0004`), prompt caching via trailing user turn note (`patches/core/0005`), configurable Vertex context window and `toolConfig: NONE` (`patches/core/0001`), `gemini-3.8-flash` support (`patches/core/0001`), and the server-side `POST /sessions/[id]/abort` endpoint (`patches/experimental/0001`).

### 1.1 Caching Verification (4-Turn Probe + Full Pilot 2 Runs)

In the forced-cap 4-turn verification on `gemini-4-hydrogen` (`v2_03`, `agent_max_turns=3`, `ctx=1,000,000`):

| Turn | Input Tokens | Cached Tokens | Cache Hit % of Turn | Notes |
|---:|---:|---:|---:|---|
| 1 | 2,088 | 0 | 0.0% | Cold start (system + tools + user prompt ≈ 1,942 to 2,088 tokens) |
| 2 | 56,334 | 0 | 0.0% | Turn 1 prefix (~1,942 tokens) is just below Gemini's 2,048-token implicit cache minimum |
| 3 | 129,466 | 54,285 | **41.9%** | **96.4% of Turn 2's 56,334 tokens cached** |
| 4 | 159,710 | 0 | 0.0% | Forced final turn (`toolTurns == maxTurns`) added `toolConfig: NONE`, changing the request cache key |

On real 20-turn runs (where `toolConfig` remains unchanged through completion), **every single turn from Turn 3 to the final turn** caches ~96 to 99% of the prior turn's transcript. For example, on `P3:v2_01` (`gemini-4-hydrogen`, 13 turns, **86.2% total cache hit**, $4.16 → **$0.90**):

| Turn | Input | Cached | Turn Cache % | Turn | Input | Cached | Turn Cache % |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2,093 | 0 | 0.0% | 8 | 257,714 | 211,473 | **82.1%** |
| 2 | 24,349 | 0 | 0.0% | 9 | 273,342 | 255,665 | **93.5%** |
| 3 | 93,534 | 22,300 | **23.8%** | 10 | 302,562 | 271,849 | **89.8%** |
| 4 | 153,775 | 91,485 | **59.5%** | 11 | 316,242 | 300,513 | **95.0%** |
| 5 | 166,643 | 151,726 | **91.0%** | 12 | 326,906 | 315,054 | **96.4%** |
| 6 | 180,291 | 165,268 | **91.7%** | 13 | 345,533 | 325,720 | **94.3%** |
| 7 | 213,522 | 178,848 | **83.8%** | **Total** | **2,656,506** | **2,289,901** | **86.2%** |

### 1.2 200k Compaction Verification

Running `eval-gemini` with `DK_VERTEX_CONTEXT_WINDOW=200000` on `gemini-4-hydrogen` (`v2_05`, 13 turns):
- `observed_contextWindowTokens`: `200000` (confirmed in process environment, session metadata, and server logs).
- `compaction_events_logged`: **10** (`Compacted agent transcript` on turns 4 to 13, `budgetChars = 359,988`).
- `max_turn_input_tokens`: **158,813 < 200,000** (`stayed_under_200k: true`).
- **Critical interaction discovered:** Turn 3 hit `52,986` cached tokens before compaction, then once compaction began modifying earlier tool outputs on turns 4 to 12, `cachedTokens` collapsed to `1,942` (only the static system+tools prefix).

### 1.3 Server-Side Abort Verification

Triggering `POST /sessions/{id}/abort` immediately after Turn 1 on `gemini-4-hydrogen` (`v2_05`):
- Endpoint returned `{"sessionId": "<session-id>", "aborted": true}`.
- Server logs recorded `"Chat generation abort requested"` followed 2 ms later by `"Chat generation cancelled"`.
- Over a 12-second post-abort wait, **0 additional Vertex chat turns were billed** (run cost $0.0051).
- In Pilot 2, this path cleanly stopped 3 cost-cap runs (`P2:v2_01`, `P2c:v2_03`, `P2c:v2_05`) and 1 timeout (`P2:v2_05`) with zero runaway billing.

### 1.4 3-Question v1 Gemma Default-Mode Sanity Check

Re-running `q01`, `q02`, `q03` on `eval-nomic` (Gemma 4 26B A4B, default mode, `reasoning_budget=2048`):
- All 3 answers were substantively identical to Round 1 baseline A1.
- `thinkingTokens`: `437`, `748`, `792` (all ≤ 2,048; wall time 20.2s to 22.5s).
- `free -g`: `114 GiB` available (`7 GiB` used) before → `89 GiB` available (`32 GiB` used) while loaded → `114 GiB` available (`7 GiB` used) after restart.

---

## 2. Grader Fixes & Pilot 1 Re-grade Results

Five harness/grader improvements were verified (`6/6` deterministic `v2-test` checks passing):

1. **PDF first-page title indexing (`v2_config.py`, `v2_grader.py`):** Extracts clean page-0 titles alongside metadata titles and DK document names in `CorpusMatcher`, resolving preprint-vs-published title discrepancies cleanly (`base_sim = 100.0`, `confident = True`).
2. **Hardened fuzzy matching (`v2_grader.py`):** Removed `token_set_ratio` from `CorpusMatcher` and required length ratio `shorter / longer >= 0.6` for `partial_ratio` so short reference-list fragments route to disambiguation instead of false-matching longer corpus titles.
3. **Inline-citation extractor rule (`v2_grader.py`):** Instructed `EXTRACT_PAPERS_SYSTEM` to treat a descriptive bullet label plus its inline `(source: <filename>)` citation as a single item rather than splitting them into two entries.
4. **Split `invented_papers` into (a) `cited_external` vs (b) `nowhere_in_corpus` (`v2_grader.py`, `v2_reporter.py`):** Unmatched items are checked against the normalized full text (body + references) of retrieved/cited papers first, then all 520 corpus papers. Matches are reported as **(a) external reference cited in a collection paper**; non-matches as **(b) nowhere in the 520-paper corpus**.
5. **Gemma `reasoning_budget: 2048` & judge `max_output_tokens: 65536`:** Enforced `reasoning_budget: 2048` on `P1` and raised judge `max_output_tokens` from `16384` to `65536` so large extraction lists do not truncate.

### Pilot 1 Re-grade Comparison (All 12 Answers)

| Arm:QID | Category | Old KF → New KF | Old Recall → New Recall | Old Inv → New Inv (a/b) | Verification Outcome |
|---|---|---:|---:|---:|---|
| `P2:v2_01` | list_all | 1.00 → 1.00 | **0.80 (4/5) → 1.00 (5/5)** | **1 → 0 (0/0)** | **Fixed:** preprint matched via PDF page-0 title |
| `P1:v2_05` | list_all | 0.00 → 0.12 | **0.011 (1/93) → 0.000 (0/93)** | **2 → 0 (0/0)** | **Fixed:** short-fragment false match removed; inline references stay attached |
| `P1:v2_26` | claim_check | 0.25 → 0.38 | 0.571 → 0.571 | **5 → 0 (0/0)** | **Fixed:** cohort bullet labels no longer double-counted |
| `P1:v2_09` | expertise | 0.25 → 0.25 | 0.750 → 0.750 | 1 → **1 (1/0)** | **Classified (a):** external citation confirmed inside a corpus paper |
| `P1:v2_01` | list_all | 0.67 → 0.83 | 0.400 → 0.400 | 0 → 0 (0/0) | Unchanged list metrics (`prec=1.0`) |
| `P1:v2_03` | list_all | 0.50 → 0.50 | 0.148 → 0.148 | 0 → 0 (0/0) | Unchanged (`prec=1.0`) |
| `P1:v2_17` | numeric_compare | 0.40 → 0.40 | 0.667 → 0.667 | 0 → 0 (0/0) | Unchanged (`prec=1.0`) |
| `P1:v2_20` | inventory | 0.00 → 0.00 | 0.000 → 0.000 | 0 → 0 (0/0) | Unchanged |
| `P1:v2_31` | metadata_oot | 1.00 → 1.00 | N/A | N/A | Unchanged |
| `P2:v2_03` | list_all | 1.00 → 1.00 | 1.000 → 1.000 | 0 → 0 (0/0) | Unchanged (`prec=1.0`, 27/27) |
| `P3:v2_31` | metadata_oot | 1.00 → 1.00 | N/A | N/A | Unchanged |
| `P4:v2_31` | metadata_oot | 0.00 → 0.00 | N/A | N/A | Unchanged |

*Minor grader note for full run:* In Pilot 2 `P1:v2_09`, Gemma wrote bare `"<Author> et al. (<Year>)"` mentions with no title words; `CorpusMatcher` could not match author+year-only strings without title tokens (showing `ext_rec=50%`, `cit_rec=100%`, and `inv=2 (a=2/b=0)`).

---

## 3. Per-Question × Arm Table (All 42 Pilot 2 Runs)

`Tools (S/R/C/O)` = `search` / `read_chunks` / `corpus_details` / `other`. `Inv (a/b)` = total unmatched `(cited_external / nowhere_in_corpus)`. `Cost` = per-question list-price estimate (no-discount / cached-discounted; 10% cached rate estimated for `P2`, `P2c`, `P4`, `P5`; exact $0.075/1M rate used for `P3`).

| qid | Category | Arm | Status | KF | Ext. Rec | Cit. Rec | Prec | MN | Inv (a/b) | Count | Time (s) | Turns (tool) | Tools (S/R/C/O) | Tokens (in / cached / out / th) | Cache % | Cost (no disc / cached) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|---|---|---:|---:|
| `v2_01` | list_all (r5) | P1 | ok | 83.3% | 80.0% | 80.0% | 100.0% | 0 | 0 (0/0) | N/A | 61.6 | 1 (0) | 1/0/0/0 | 4,637 / N/A / 277 / 2,048 | 0.0% | $0.0000 / $0.0000 |
| `v2_01` | list_all (r5) | P2 | cost_abort | 0.0% | 0.0% | 0.0% | N/A | 0 | 0 (0/0) | N/A | 479.6 | 9 (8) | 53/13/3/0 | 1,987,749 / 873,538 / 3,927 / 28,160 | 44.0% | $6.4446 / $4.0860 |
| `v2_01` | list_all (r5) | P3 | ok | 100.0% | 100.0% | 100.0% | 100.0% | 0 | 0 (0/0) | N/A | 192.9 | 13 (12) | 16/54/3/0 | 2,656,506 / 2,289,901 / 6,195 / 17,310 | 86.2% | $4.1610 / $0.8979 |
| `v2_01` | list_all (r5) | P4 | ok | 100.0% | 100.0% | 100.0% | 100.0% | 0 | 0 (0/0) | N/A | 73.5 | 13 (12) | 11/0/1/0 | 742,614 / 570,566 / 1,116 / 9,162 | 76.8% | $1.2064 / $0.4362 |
| `v2_01` | list_all (r5) | P5 | ok | 100.0% | 100.0% | 100.0% | 100.0% | 0 | 0 (0/0) | N/A | 208.3 | 16 (15) | 23/16/4/0 | 2,427,949 / 2,150,976 / 3,444 / 22,077 | 88.6% | $1.9167 / $0.4648 |
| `v2_03` | list_all (r30) | P1 | ok | 50.0% | 48.1% | 48.1% | 100.0% | 0 | 0 (0/0) | N/A | 67.0 | 1 (0) | 1/0/0/0 | 4,564 / N/A / 723 / 2,048 | 0.0% | $0.0000 / $0.0000 |
| `v2_03` | list_all (r30) | P2 | ok | 100.0% | 100.0% | 100.0% | 100.0% | 0 | 0 (0/0) | N/A | 532.1 | 11 (10) | 27/32/3/0 | 3,041,005 / 2,580,074 / 7,119 / 43,297 | 84.8% | $9.8793 / $2.9131 |
| `v2_03` | list_all (r30) | P2c | cost_abort | 0.0% | 0.0% | 0.0% | N/A | 0 | 0 (0/0) | N/A | 472.9 | 11 (10) | 21/45/4/0 | 1,188,329 / 13,594 / 5,019 / 29,662 | 1.1% | $4.0852 / $4.0485 |
| `v2_03` | list_all (r30) | P3 | ok | 100.0% | 100.0% | 100.0% | 100.0% | 0 | 0 (0/0) | N/A | 213.1 | 12 (11) | 21/26/3/0 | 2,332,660 / 2,022,397 / 5,751 / 17,226 | 86.7% | $3.6713 / $0.7894 |
| `v2_03` | list_all (r30) | P4 | ok | 100.0% | 100.0% | 100.0% | 100.0% | 0 | 0 (0/0) | N/A | 145.6 | 12 (11) | 18/0/6/0 | 1,285,643 / 997,914 / 3,411 / 26,997 | 77.6% | $2.2021 / $0.8550 |
| `v2_03` | list_all (r30) | P5 | ok | 83.3% | 100.0% | 100.0% | 96.7% | 0 | 0 (0/0) | N/A | 266.5 | 12 (11) | 26/6/3/0 | 2,197,990 / 1,883,064 / 4,326 / 26,010 | 85.7% | $1.7623 / $0.4912 |
| `v2_05` | list_all (r100) | P1 | ok | 12.5% | 2.2% | 5.4% | 100.0% | 0 | 0 (0/0) | None/93 | 56.8 | 1 (0) | 1/0/0/0 | 4,472 / N/A / 478 / 2,048 | 0.0% | $0.0000 / $0.0000 |
| `v2_05` | list_all (r100) | P2 | timeout* | 0.0% | 0.0% | 0.0% | N/A | 0 | 0 (0/0) | None/93 | 900.0 | 12* (12*) | N/A | 3,483,491* / 3,029,537* / 11,929* / 45,193* | 87.0%* | $11.3073* / $3.1276* |
| `v2_05` | list_all (r100) | P2c | cost_abort | 0.0% | 0.0% | 0.0% | N/A | 0 | 0 (0/0) | None/93 | 695.0 | 11 (10) | 34/50/4/0 | 1,192,261 / 11,652 / 6,854 / 36,353 | 1.0% | $4.2249 / $4.1934 |
| `v2_05` | list_all (r100) | P3 | ok | 100.0% | 98.9% | 100.0% | 92.2% | 0 | 0 (0/0) | 94/93 | 543.6 | 18 (17) | 21/215/3/0 | 5,921,197 / 4,958,150 / 27,039 / 48,596 | 83.7% | $9.4491 / $2.3837 |
| `v2_05` | list_all (r100) | P4 | ok | 87.5% | 69.9% | 34.4% | 97.3% | 0 | 0 (0/0) | 70/93 | 143.3 | 12 (11) | 8/0/4/0 | 756,914 / 552,760 / 5,427 / 24,106 | 73.0% | $1.4012 / $0.6549 |
| `v2_05` | list_all (r100) | P5 | ok | 100.0% | 91.4% | 68.8% | 96.0% | 0 | 0 (0/0) | None/93 | 227.9 | 20 (19) | 55/1/3/0 | 2,253,058 / 2,051,006 / 8,312 / 22,349 | 91.0% | $1.8048 / $0.4203 |
| `v2_09` | expertise | P1 | ok | 12.5% | 50.0% | 100.0% | 100.0% | 0 | 2 (2/0) | N/A | 55.5 | 1 (0) | 1/0/0/0 | 5,440 / N/A / 437 / 2,048 | 0.0% | $0.0000 / $0.0000 |
| `v2_09` | expertise | P2 | ok | 100.0% | 100.0% | 100.0% | 100.0% | 0 | 0 (0/0) | N/A | 380.0 | 11 (10) | 50/8/3/0 | 3,042,250 / 2,521,251 / 10,116 / 23,754 | 82.9% | $9.6348 / $2.8274 |
| `v2_09` | expertise | P3 | ok | 100.0% | 100.0% | 100.0% | 100.0% | 0 | 0 (0/0) | N/A | 114.6 | 10 (9) | 6/31/3/0 | 1,244,465 / 1,034,088 / 6,339 / 9,271 | 83.1% | $1.9838 / $0.5102 |
| `v2_09` | expertise | P4 | ok | 100.0% | 100.0% | 100.0% | 100.0% | 0 | 0 (0/0) | N/A | 140.4 | 19 (18) | 18/4/1/0 | 1,968,882 / 1,704,300 / 4,202 / 13,395 | 86.6% | $3.1117 / $0.8109 |
| `v2_09` | expertise | P5 | ok | 100.0% | 100.0% | 100.0% | 100.0% | 0 | 0 (0/0) | N/A | 184.7 | 20 (19) | 11/20/6/0 | 2,095,481 / 1,879,268 / 5,075 / 10,229 | 89.7% | $1.6290 / $0.3605 |
| `v2_17` | numeric_cmp | P1 | ok | 40.0% | 66.7% | 66.7% | 100.0% | 0 | 0 (0/0) | N/A | 54.1 | 1 (0) | 1/0/0/0 | 5,075 / N/A / 347 / 2,048 | 0.0% | $0.0000 / $0.0000 |
| `v2_17` | numeric_cmp | P2 | ok | 100.0% | 100.0% | 100.0% | 100.0% | 0 | 0 (0/0) | N/A | 200.3 | 7 (6) | 14/9/3/0 | 723,932 / 538,518 / 3,195 / 11,963 | 74.4% | $2.3992 / $0.9452 |
| `v2_17` | numeric_cmp | P3 | ok | 100.0% | 100.0% | 100.0% | 100.0% | 0 | 0 (0/0) | N/A | 100.3 | 7 (6) | 4/16/4/0 | 639,774 / 489,570 / 2,312 / 4,792 | 76.5% | $1.0129 / $0.3153 |
| `v2_17` | numeric_cmp | P4 | ok | 100.0% | 100.0% | 100.0% | 100.0% | 0 | 0 (0/0) | N/A | 86.2 | 12 (11) | 7/3/1/0 | 543,248 / 333,115 / 1,545 / 9,887 | 61.3% | $0.9178 / $0.4681 |
| `v2_17` | numeric_cmp | P5 | ok | 100.0% | 100.0% | 100.0% | 100.0% | 0 | 0 (0/0) | N/A | 72.8 | 12 (11) | 7/4/1/0 | 401,008 / 282,758 / 1,565 / 5,096 | 70.5% | $0.3257 / $0.1349 |
| `v2_20` | inventory | P1 | ok | 25.0% | 0.0% | 0.0% | N/A | 0 | 0 (0/0) | N/A | 47.6 | 1 (0) | 1/0/0/0 | 4,629 / N/A / 21 / 2,048 | 0.0% | $0.0000 / $0.0000 |
| `v2_20` | inventory | P2 | ok | 100.0% | 100.0% | 100.0% | 100.0% | 0 | 0 (0/0) | N/A | 155.4 | 6 (5) | 10/20/3/0 | 410,140 / 276,674 / 3,510 / 9,894 | 67.5% | $1.4315 / $0.6845 |
| `v2_20` | inventory | P3 | ok | 100.0% | 100.0% | 100.0% | 100.0% | 0 | 0 (0/0) | N/A | 68.2 | 6 (5) | 9/7/3/0 | 433,898 / 313,890 / 1,977 / 6,533 | 72.3% | $0.7147 / $0.2674 |
| `v2_20` | inventory | P4 | ok | 100.0% | 100.0% | 100.0% | 100.0% | 0 | 0 (0/0) | N/A | 73.1 | 9 (8) | 4/28/4/0 | 495,931 / 341,448 / 3,548 / 15,403 | 68.8% | $0.9145 / $0.4535 |
| `v2_20` | inventory | P5 | ok | 100.0% | 100.0% | 100.0% | 100.0% | 0 | 0 (0/0) | N/A | 71.4 | 7 (6) | 0/17/5/0 | 188,986 / 138,065 / 2,533 / 9,780 | 73.1% | $0.1879 / $0.0947 |
| `v2_26` | claim_check | P1 | ok | 75.0% | 57.1% | 85.7% | 100.0% | 0 | 0 (0/0) | N/A | 47.0 | 1 (0) | 1/0/0/0 | 5,298 / N/A / 846 / 1,242 | 0.0% | $0.0000 / $0.0000 |
| `v2_26` | claim_check | P2 | ok | 100.0% | 100.0% | 100.0% | 41.2% | 0 | 0 (0/0) | N/A | 629.4 | 8 (7) | 16/22/3/0 | 1,227,832 / 233,501 / 5,177 / 20,380 | 19.0% | $4.0669 / $3.4364 |
| `v2_26` | claim_check | P3 | ok | 100.0% | 100.0% | 100.0% | 63.6% | 0 | 0 (0/0) | N/A | 105.6 | 7 (6) | 10/11/3/0 | 848,188 / 640,659 / 3,214 / 9,933 | 75.5% | $1.3709 / $0.4579 |
| `v2_26` | claim_check | P4 | ok | 100.0% | 85.7% | 100.0% | 85.7% | 0 | 0 (0/0) | N/A | 70.0 | 12 (11) | 10/1/0/0 | 645,015 / 481,359 / 2,110 / 8,227 | 74.6% | $1.0606 / $0.4107 |
| `v2_26` | claim_check | P5 | ok | 100.0% | 100.0% | 100.0% | 87.5% | 0 | 1 (1/0) | N/A | 105.1 | 13 (12) | 7/11/1/0 | 876,295 / 747,473 / 2,212 / 7,438 | 85.3% | $0.6934 / $0.1889 |
| `v2_31` | metadata_oot | P1 | ok | 100.0% | N/A | N/A | N/A | N/A | N/A | N/A | 24.8 | 1 (0) | 1/0/0/0 | 4,900 / N/A / 24 / 982 | 0.0% | $0.0000 / $0.0000 |
| `v2_31` | metadata_oot | P2 | ok | 100.0% | N/A | N/A | N/A | N/A | N/A | N/A | 150.2 | 8 (7) | 20/8/3/0 | 1,185,734 / 888,091 / 1,750 / 7,827 | 74.9% | $3.7009 / $1.3030 |
| `v2_31` | metadata_oot | P3 | ok | 100.0% | N/A | N/A | N/A | N/A | N/A | N/A | 47.8 | 7 (6) | 16/3/3/0 | 896,817 / 637,480 / 1,274 / 2,922 | 71.1% | $1.3767 / $0.4683 |
| `v2_31` | metadata_oot | P4 | ok+cap | 0.0% | N/A | N/A | N/A | N/A | N/A | N/A | 125.9 | 21 (20) | 16/0/4/0 | 2,195,589 / 1,703,622 / 979 / 14,491 | 77.6% | $3.4326 / $1.1327 |
| `v2_31` | metadata_oot | P5 | ok | 100.0% | N/A | N/A | N/A | N/A | N/A | N/A | 91.6 | 15 (14) | 15/1/4/0 | 1,315,505 / 1,108,135 / 706 / 7,485 | 84.2% | $1.0173 / $0.2694 |

*\*`P2:v2_05` timed out at 900.0s before producing a final response (so `grades_v2.jsonl` records `KF=0.0%`, `Rec=0.0%`). Pre-timeout server-side turns and billing shown with `*` are reconciled from server logs (12 turns, 3,483,491 input, 3,029,537 cached [87.0%], $11.3073 uncached / $3.1276 cached).*

---

## 4. Arm Summary

| Arm | Model | N | Mean KF | Ext. Recall | Cited Recall | Precision | Must-Not | Inv (a/b) | Cache Hit | Med. Time (s) | P90 Time (s) | Med. Turns | Cost/Q (no disc) | Cost/Q (cached) | Timeouts | Turn Caps | Cost Caps |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **P1** | `gemma-4-26B-A4B` (default, r=2048) | 8 | 49.8% | 43.4% | 55.1% | 100.0% | 0 | 2 (2/0) | N/A | 54.8 | 63.2 | 1.0 | $0.0000 | $0.0000 | 0 | 0 | 0 |
| **P2** | `gemini-4-neon` (agent, 1M) | 8 | 75.0% | 71.4% | 71.4% | 88.2% | 0 | 0 (0/0) | 72.4%* | 429.8 | 710.6 | 8.5* | $6.1080* | $2.4153* | 1 | 0 | 1 |
| **P2c** | `gemini-4-neon` (agent, 200k) | 2 | 0.0% | 0.0% | 0.0% | N/A | 0 | 0 (0/0) | 1.1% | 584.0 | 672.8 | 11.0 | $4.1550 | $4.1210 | 0 | 0 | 2 |
| **P3** | `gemini-4-hydrogen` (agent, 1M) | 8 | **100.0%** | **99.8%** | **100.0%** | 93.7% | 0 | 0 (0/0) | 82.7% | 110.1 | 312.3 | 8.5 | $2.9675 | $0.7613 | 0 | 0 | 0 |
| **P4** | `gemini-3.5-flash` (agent, 1M) | 8 | 85.9% | 93.7% | 90.6% | **97.6%** | 0 | 0 (0/0) | 77.4% | 106.1 | 144.0 | 12.0 | $1.7809 | $0.6527 | 0 | 1 | 0 |
| **P5** | `gemini-3.8-flash` (agent, 1M) | 8 | 97.9% | 98.8% | 95.5% | 97.2% | 0 | 1 (1/0) | **87.1%** | 144.9 | 239.5 | 14.0 | $1.1671 | **$0.3031** | 0 | 0 | 0 |

*\*`P2` Cache Hit, Med. Turns, and Cost/Q include the reconciled server-logged pre-timeout cost of `P2:v2_05` ($11.31 no-disc / $3.13 cached). Excluding the 2 aborted/timed-out questions (`v2_01`, `v2_05`), `P2` scored **100.0% KF** and **100.0% Recall** on all 6 completed questions.*

### Key Qualitative Observations
- **Zero type-(b) hallucinations across all 42 runs:** Every unmatched paper across all 6 arms was type **(a) `cited_external`** (2 bare author+year mentions on `P1:v2_09`; 1 external benchmark reference cited inside a corpus paper on `P5:v2_26`). Zero must-not papers were hit anywhere.
- **`P4` (`gemini-3.5-flash`) repeats its Pilot 1 failure on `v2_31`:** It hit the 20-tool-turn cap and then hallucinated external citation counts from memory instead of abstaining (`KF=0.0%`), whereas `P1`, `P2`, `P3`, and `P5` all cleanly abstained (`KF=100.0%`). `P4` also under-retrieved `v2_05` (`69.9%` recall, stated count 70/93) because it called `read_chunks` 0 times on `v2_05`.
- **`v2_26` precision artifact:** `P2` (`41.2%`) and `P3` (`63.6%`) both achieved `100%` KF and `100%` recall on `v2_26` and listed additional corroborating corpus papers beyond the 7 required studies, lowering list precision on a `claim_check` question without hurting key-fact accuracy.
- **`P5` (`gemini-3.8-flash`) on `v2_03`:** Achieved `100%` recall (27/27) and lost only 1 partial key fact (`83.3%` KF) for mentioning one additional related paper in a "Related" section.

---

## 5. `P2` (1M Context) vs `P2c` (200k Context) on `v2_03` and `v2_05`

| Question | Arm | Ctx Window | Compaction Events | Status | Wall Time (s) | Turns | Input Tokens | Cached Tokens | Cache % | Cost (no disc) | Cost (cached) | KF | Ext. Recall |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2_03` | **P2** | 1,000,000 | 0 | **ok** | 532.1 | 11 | 3,041,005 | 2,580,074 | **84.8%** | $9.8793 | **$2.9131** | **100.0%** | **100.0%** |
| `v2_03` | **P2c** | 200,000 | ~10 | cost_abort | 472.9 | 11 | 1,188,329 | 13,594 | **1.1%** | $4.0852 | $4.0485 | 0.0% | 0.0% |
| `v2_05` | **P2** | 1,000,000 | 0 | timeout* | 900.0 | 12* | 3,483,491* | 3,029,537* | **87.0%*** | $11.3073* | **$3.1276*** | 0.0% | 0.0% |
| `v2_05` | **P2c** | 200,000 | ~10 | cost_abort | 695.0 | 11 | 1,192,261 | 11,652 | **1.0%** | $4.2249 | $4.1934 | 0.0% | 0.0% |

### Takeaway: Compaction Breaks Implicit Caching
- At `200,000` tokens, DK's compaction shrank total input tokens by **2.6 to 2.9×** (`3.04M → 1.19M` on `v2_03`; `3.48M → 1.19M` on `v2_05`) and kept every turn under 200k tokens (20 compaction events across the two `P2c` runs, 0 across all 1M runs).
- **However, compaction rewrites early tool outputs on every turn once triggered (~turn 4+), invalidating the KV prefix cache every turn** (`cachedTokens` collapsed to `1,942` tokens = system+tools only, i.e., **1.0 to 1.1% cached** vs **84.8 to 87.0% cached** at 1M).
- Because cached input is ~10× cheaper than uncached input, **2.6× fewer tokens × ~5 to 7× higher effective price per token makes 200k compaction 34 to 39% MORE expensive than 1M context**: causing `P2c` to hit the $4.00 per-question guard on both questions while `P2` finished `v2_03` at 100% KF / 100% recall for $2.91.
- **Recommendation for full run:** Keep `DK_VERTEX_CONTEXT_WINDOW=1000000` on all Vertex arms.

---

## 6. System Memory Log Around Gemma Blocks (`free -g`)

| Event | Timestamp (UTC) | Mem Total (GiB) | Used (GiB) | Free (GiB) | Buff/Cache (GiB) | Available (GiB) | Swap Used (GiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| Part A v1 sanity N/A before | `02:55:18Z` | 121 | 7 | 87 | 27 | 114 | 0 |
| Part A v1 sanity N/A after run (loaded) | `02:56:26Z` | 121 | 32 | 62 | 28 | 89 | 0 |
| Part A v1 sanity N/A after restart | `02:56:28Z` | 121 | 7 | 87 | 27 | 114 | 0 |
| Pilot 2 `P1` block N/A before | `04:33:02Z` | 121 | 7 | 87 | 27 | 114 | 0 |
| Pilot 2 `P1` block N/A after run (loaded) | `04:39:57Z` | 121 | 32 | 62 | 28 | 89 | 0 |
| Pilot 2 `P1` block N/A after restart | `04:39:58Z` | 121 | 7 | 87 | 27 | 114 | 0 |
| Final state (both eval instances stopped) | `04:40:00Z` | 121 | 7 | 87 | 27 | 114 | 0 |

---

## 7. Small-Model Agent Smoke Test (`Gemma 4 26B / 4B / 2B`)

### 7.1 Chat-Wrapper Fix & GGUF Template Comparison

In `src/lib/server/providers/llamacpp/runtime.ts`, `Gemma4GgufJinjaChatWrapper` activates automatically whenever the GGUF's embedded `tokenizer.chat_template` contains both `<|tool_response>` and `<|channel>thought`:

| Model | GGUF File | Template Len | SHA-256 Prefix | Contains `<\|tool_response>` & `<\|channel>thought` | Runtime `chatWrapper` Logged | Status |
|---|---|---:|---|---|---|---|
| **Gemma 4 26B A4B** | `gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` | 18,922 B | `845f1ee48e39...` | Yes / Yes | `Gemma4GgufJinja` | **Patched** |
| **Gemma 4 4B** | `gemma-4-E4B-it-Q4_K_M.gguf` | 18,808 B | `241c50d86bdf...` | Yes / Yes | `Gemma4GgufJinja` | **Patched** |
| **Gemma 4 2B** | `gemma-4-E2B-it-Q4_K_M.gguf` | 18,808 B | `241c50d86bdf...` | Yes / Yes | `Gemma4GgufJinja` | **Patched** |

### 7.2 Local Context Size & Transcript Overflow Behavior

`runtime.ts` created the local context with `model.createContext({ contextSize: 'auto' })`, allocating the full training context on the 121 GiB DGX Spark while `LlamaCpp` still inherited `Provider.contextWindowTokens = 32,768`:

| Model | GGUF `trainContextTokens` | Runtime `node-llama-cpp` `contextSize` (`'auto'`) | DK `Provider.contextWindowTokens` | Runner `budgetChars` (`maxTokens=4096`, `reasoning=2048`) | Peak Context Observed (Agent) | Compaction Events Observed |
|---|---:|---:|---:|---:|---:|---:|
| **Gemma 4 26B A4B** | 262,144 | **262,144** | 32,768 | 51,118 chars (~16k tok) | 43,187 tok | 18 (7 / 2 / 9) |
| **Gemma 4 4B** | 131,072 | **131,072** | 32,768 | 51,118 chars (~16k tok) | 17,623 tok | 2 (1 / 1 / 0) |
| **Gemma 4 2B** | 131,072 | **131,072** | 32,768 | 51,118 chars (~16k tok) | 17,104 tok | 0 (0 / 0 / 0) |

### 7.3 Per-Run Results (15 Smoke Runs + 3 `P1` Reference Rows)

All runs used `eval-nomic`, `reasoning_budget=2048`, `rag_top_k / search top_k = 15`, 15-minute timeout, and (for agent mode) `agent_max_turns=20`. `Tool Calls (V/B)` = valid / malformed-or-failed calls.

| Model | Mode (Arm) | QID | Status | Wall (s) | Turns (tool, cap) | Tool Calls (V/B) | Peak Ctx (tok) | Compact | Degen / Loop? | Final Ans? | KF | Ext. Rec | Cit. Rec | Prec | MN | Inv (a/b) |
|---|---|---|---|---:|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| **26B A4B** | default (`P1` ref) | `v2_09` | ok | 55.5 | 1 (0, no) | N/A | 5,440 | 0 | No | Yes | 12.5% | 50.0% | 100.0% | 100.0% | 0 | 2 (2/0) |
| **26B A4B** | default (`P1` ref) | `v2_17` | ok | 54.1 | 1 (0, no) | N/A | 5,075 | 0 | No | Yes | 40.0% | 66.7% | 66.7% | 100.0% | 0 | 0 (0/0) |
| **26B A4B** | default (`P1` ref) | `v2_31` | ok | 24.8 | 1 (0, no) | N/A | 4,900 | 0 | No | Yes | 100.0% | N/A | N/A | N/A | N/A | N/A |
| **26B A4B** | agent (`G26_agent`) | `v2_09` | ok | 258.0 | 12 (11, no) | **10 / 1**\* | 43,187 | 7 | No | Yes | **75.0%** | 75.0% | 100.0% | 100.0% | 0 | 0 (0/0) |
| **26B A4B** | agent (`G26_agent`) | `v2_17` | ok | 138.9 | 7 (6, no) | **6 / 0** | 17,607 | 2 | No | Yes | **100.0%** | 0.0%† | 100.0% | N/A | 0 | 0 (0/0) |
| **26B A4B** | agent (`G26_agent`) | `v2_31` | ok | 454.0 | 12 (11, no) | **11 / 0** | 37,371 | 9 | **Yes**‡ | Yes | **100.0%** | N/A | N/A | N/A | N/A | N/A |
| **4B** | default (`G4_default`) | `v2_09` | ok | 46.1 | 1 (0, no) | N/A | 5,440 | 0 | No | Yes | 37.5% | 75.0% | 100.0% | 100.0% | 0 | 1 (1/0) |
| **4B** | default (`G4_default`) | `v2_17` | ok | 39.5 | 1 (0, no) | N/A | 5,075 | 0 | No | Yes | 40.0% | 33.3% | 66.7% | 100.0% | 0 | 0 (0/0) |
| **4B** | default (`G4_default`) | `v2_31` | ok | 21.5 | 1 (0, no) | N/A | 4,900 | 0 | No | Yes | 100.0% | N/A | N/A | N/A | N/A | N/A |
| **4B** | agent (`G4_agent`) | `v2_09` | ok | 59.4 | 4 (3, no) | **3 / 0** | 17,623 | 1 | No | Yes | 25.0% | 50.0% | 75.0% | 100.0% | 0 | 0 (0/0) |
| **4B** | agent (`G4_agent`) | `v2_17` | ok | 86.1 | 5 (4, no) | **4 / 0** | 16,805 | 1 | No | Yes | 50.0% | 0.0%† | 100.0% | N/A | 0 | 0 (0/0) |
| **4B** | agent (`G4_agent`) | `v2_31` | ok | 11.7 | 2 (1, no) | **1 / 0** | 12,844 | 0 | No | Yes | 100.0% | N/A | N/A | N/A | N/A | N/A |
| **2B** | default (`G2_default`) | `v2_09` | ok | 29.7 | 1 (0, no) | N/A | 5,440 | 0 | No | Yes | 25.0% | 50.0% | 100.0% | 66.7% | 0 | 1 (1/0) |
| **2B** | default (`G2_default`) | `v2_17` | ok | 18.1 | 1 (0, no) | N/A | 5,075 | 0 | No | Yes | 40.0% | 33.3% | 66.7% | 100.0% | 0 | 0 (0/0) |
| **2B** | default (`G2_default`) | `v2_31` | ok | 10.2 | 1 (0, no) | N/A | 4,900 | 0 | No | Yes | 100.0% | N/A | N/A | N/A | N/A | N/A |
| **2B** | agent (`G2_agent`) | `v2_09` | ok | 29.5 | 3 (2, no) | **2 / 0** | 17,104 | 0 | No | Yes | 37.5% | 50.0% | 75.0% | 100.0% | 0 | 1 (1/0) |
| **2B** | agent (`G2_agent`) | `v2_17` | ok | 12.5 | 2 (1, no) | **1 / 0** | 5,342 | 0 | No | Yes | 40.0% | 33.3% | 33.3% | 100.0% | 0 | 0 (0/0) |
| **2B** | agent (`G2_agent`) | `v2_31` | ok | 7.2 | 2 (1, no) | **1 / 0** | 5,009 | 0 | No | Yes | 100.0% | N/A | N/A | N/A | N/A | N/A |

*\*`G26_agent:v2_09` had 1 failed `read_chunks` call where it passed a 10-hex short file ID instead of the full UUID `document_id`; it recovered cleanly on subsequent turns. Both `26B` and `2B` also emitted `top_k: 1000000000000000` on some `search` calls, which DK accepted and clamped cleanly.*  
*†`G26_agent:v2_17` (KF 100%) and `G4_agent:v2_17` (KF 50%) reported the numeric figures without naming individual study titles/authors in prose, so `ext_rec=0.0%` despite `cit_rec=100.0%`.*  
*‡`G26_agent:v2_31` repeated an identical metadata search query **4×** and repeated a 47-clause thinking sentence **23×** (`49,049` chars of thinking across 12 turns, 454s) before producing a correct abstention.*

### 7.4 Pass / Fail Call per Model (Agent Mode)

| Model | Agent Mode Verdict | Mean KF (Default → Agent, 3 Qs) | Summary Justification |
|---|---|---:|---|
| **Gemma 4 26B A4B** | **FAIL** *(loop on `v2_31`)* | 50.8% → **91.7%** (+40.9 pp) | Produced valid tool calls (27 valid, 1 minor ID-format error recovered) and large accuracy gains (+40.9 pp KF, 100% cited recall), but looped on `v2_31` (4× identical search + 23× repeated thinking sentence, 454s). |
| **Gemma 4 4B** | **PASS** | 59.2% → **58.3%** (−0.8 pp) | All 3 criteria met: 8/8 valid tool calls, 0 degenerate loops, fast non-empty final answers (12 to 86s, 2 to 5 turns), though shallow 1 to 4 tool turns did not beat default mode. |
| **Gemma 4 2B** | **PASS** | 55.0% → **59.2%** (+4.2 pp) | All 3 criteria met: 4/4 valid tool calls, 0 degenerate loops, fast non-empty final answers (7 to 30s, 2 to 3 turns), yielding modest accuracy (~59% KF). |

### 7.5 Small-Model Smoke `free -g` Memory Log

| Event | Timestamp (UTC) | Used (GiB) | Available (GiB) | Swap Used (GiB) | Delta vs Idle |
|---|---|---:|---:|---:|---:|
| Before 26B block | `04:58:17Z` | 7 | 114 | 0 | N/A |
| After 26B block (loaded) | `05:12:30Z` | 32 | 89 | 0 | +25 GiB |
| After 26B restart | `05:12:31Z` | 7 | 114 | 0 | 0 GiB |
| Before 4B block | `05:13:55Z` | 7 | 114 | 0 | N/A |
| After 4B block (loaded) | `05:18:20Z` | 15 | 106 | 0 | +8 GiB |
| After 4B restart | `05:18:21Z` | 7 | 114 | 0 | 0 GiB |
| Before 2B block | `05:18:36Z` | 7 | 114 | 0 | N/A |
| After 2B block (loaded) | `05:20:24Z` | 12 | 108 | 0 | +5 GiB |
| After 2B restart | `05:20:25Z` | 7 | 114 | 0 | 0 GiB |
| Final stopped state | `05:20:26Z` | 7 | 114 | 0 | 0 GiB |
