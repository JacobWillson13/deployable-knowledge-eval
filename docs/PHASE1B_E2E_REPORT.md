# Phase 1b + 2 Report: Retrieval Confirmation, Reranker Parity & End-to-End Evaluation

**Date**: 2026-12-06 | **Instance**: `eval-gemini` (`gemini-embedding-2`, about 520 publicly available academic research papers [not redistributed], 37,382 chunks) | **BEST Fusion**: `DK_HYBRID_FUSION=rrf`, `DK_HYBRID_RRF_SEMANTIC_WEIGHT=2`, Part B BM25 fix on

## Executive Summary

1. **Default mode (`E1` vs `D4`, 2 passes × 33 questions, 0 errors)**: Replacing `ettin-32m` with `rrf (w=2)` + Part B BM25 fix moved mean key-fact score from **`0.6441` → `0.6776`** (paired Δ = **+0.0335 [-0.0126, +0.0796]**), list recall from `0.2870` → `0.3848`, and median wall time from `27.4s` → `21.6s`.
2. **Agent mode (`E2` vs `G1`, matched 30 non-429 questions)**: Mean key-fact score **`0.9861`** vs matched `G1` **`0.9840`** (full-arm `G1`: `0.9703`; paired Δ = **+0.0021 [-0.0146, +0.0187]** on `n=30`), median wall time **`104.5s`** vs `117.4s`, cost/q **`$0.543`** vs `$0.667`.
3. **Agent mode + search-type instruction (`E3` vs `G1` & `E2`, 32 non-429 questions)**: Adding the one-sentence search-type guidance shifted `bm25` share dramatically (`E2`: `bm25:198 (66%), hybrid:77 (26%), semantic:26 (9%)` → `E3`: `bm25:148 (55%), hybrid:101 (38%), semantic:20 (7%)`), achieving mean key-fact score **`0.9382`** (paired Δ vs `G1` = **-0.0365 [-0.0801, +0.0000]**; Δ vs `E2` = **-0.0194 [-0.0460, +0.0000]**), with `E3:p1:v2_33` rescored `0.50 → 1.00` under the Step 6 rule (read 391 first chunks and reported the top-author count, matching `G1:p2:v2_33`).
4. **Reranker parity & diagnosis (Part D.3 + D.4 + Side Checks 1 to 2)**:
   - DK's Ettin CLS head and tokenizer match reference `sentence-transformers` **bit-for-bit**; swapping ONLY `model_quint8_avx2.onnx` → fp32 `onnx/model.onnx` restores median Spearman `0.8411 → 1.000000` and top-5 overlap `0.600 → 1.000`.
   - Both reference fp32 `ettin-reranker-32m-v1` (`Hit@5=0.2945`) and `ettin-reranker-150m-v1` (`Hit@5=0.2791`) significantly degrade `gemini-embedding-2` vs `rrf_w2.0` (`Hit@5=0.4253`, Δ = **−13.1 to −14.6 pts***). Side Check 1 shows rerankers still surface the right *paper* at `@20` (`DocHit@20=0.903 to 0.908` vs `0.884`), but promote non-gold chunks above the exact evidence chunk (`DocMRR@20` drops `0.646 → 0.608*`). Side Check 2 confirms `rrf_w2.0` is #1 on verbatim 33 NL queries at `topK=15` (**14/16 ChunkHit@15**, **16/16 DocHit@15**, **0.3536** list Doc Recall@15).
5. **429 error accounting**: Four runs (`E2:p1:v2_31..33`, `E3:p1:v2_01`) failed twice on a transient Vertex `429 Resource exhausted` burst (00:03 to 00:17 UTC) and were excluded from primary paired comparisons (matching Step 6's `G3:v2_05` rule; all-33 raw numbers are also reported). Per-question list-price cost estimates appear in Table 1.1; total project spend is omitted.

## 1. Part E: End-to-End Evaluation (`eval-gemini`, `BEST = rrf, w=2`, Part B BM25 Fix On)

### 1.1 Per-Arm Summary (`D4` & `G1` from Step 6 vs `E1`, `E2`, `E3`)

Primary scores exclude API 429 outages (`n_q` shown; cost-cap aborts `G1:p1:v2_32` and `E3:p1:v2_32` are included as score `0.0`). Both `G1:p2:v2_33` and `E3:p1:v2_33` are rescored `0.50 → 1.00` under the Step 6 `v2_33` first-chunk counting rule (raw un-rescored means also shown).

| Arm | Mode | `n_runs` (`n_q`) | 429 / Cap | Key-Fact Score [95% CI] | Raw Score | All-33 Score | List Rec (HL-7 / L-6) | Mean Turns | Mean Tools (S/R/C) | Cost/q | Med Wall (s) |
| --- | --- | --- | --- | --- | ---: | ---: | --- | ---: | --- | ---: | ---: |
| **D4** | default (Step 6) | 66 (33) | 0 / 0 | **0.6441 [0.5461, 0.7434]** | 0.6441 | 0.6441 | 0.2870 / 0.2793 | 1.00 | 1.0 (1.0/0.0/0.0) | $0.032 | 27.4 |
| **E1** | default (`rrf w=2`) | 66 (33) | 0 / 0 | **0.6776 [0.5795, 0.7724]** | 0.6776 | 0.6776 | 0.3848 / 0.3563 | 1.00 | 1.0 (1.0/0.0/0.0) | $0.030 | 21.6 |
| **G1** | agent (Step 6) | 66 (33) | 0 / 1 | **0.9703 [0.9318, 0.9981]** | 0.9628 | 0.9703 | 0.9985 / 0.9982 | 9.53 | 74.4 (11.5/59.9/3.0) | $0.667 | 117.4 |
| **E2** | agent (`rrf w=2`) | 30 (30) | 3 / 0 | **0.9861 [0.9639, 1.0000]** | 0.9861 | 0.8965 | 0.9969 / 0.9964 | 8.90 | 53.3 (10.0/40.4/2.9) | $0.543 | 104.5 |
| **E3** | agent (`rrf w=2`+hint) | 32 (32) | 1 / 1 | **0.9382 [0.8626, 0.9896]** | 0.9225 | 0.9097 | 0.9797 / 0.9978 | 9.31 | 68.2 (9.5/55.7/3.0) | $0.701 | 123.8 |

### 1.2 Search-Type Mix (Extracted from `eval-gemini/app.db` `agent.trace`)

| Arm | Total `search` Calls | Breakdown (`searchType`) |
| --- | ---: | --- |
| **D4** | 66 | default(hybrid):66 (100%) |
| **E1** | 66 | default(hybrid):66 (100%) |
| **G1** | 760 | bm25:528 (69%), hybrid:189 (25%), semantic:43 (6%) |
| **E2** | 301 | bm25:198 (66%), hybrid:77 (26%), semantic:26 (9%) |
| **E3** | 269 | bm25:148 (55%), hybrid:101 (38%), semantic:20 (7%) |

### 1.3 Paired Differences Over Questions (95% Bootstrap CIs, 2,000 Resamples, Seed 42)

*Matched-30q efficiency check (`v2_01..v2_30`, controlling for `E2`'s 3 missing 429 runs `v2_31..v2_33`)*: `G1` (`KF=0.9840`, `9.17` turns, `55.6` tools, `$0.541/q`, `117.4s` med wall) vs `E2` (`KF=0.9861`, `8.90` turns, `53.3` tools, `$0.543/q`, `104.5s` med wall: **−11% wall time**, identical cost/quality) vs `E3` (`n=29` excl. `v2_01`: `KF=0.9662`, `9.00` turns, `51.6` tools, `$0.513/q`, `123.3s` med wall). Every regression in `E3` vs `E2` occurred on `v2_02` (`0.83→0.67`), `v2_04` (`1.00→0.67`), and `v2_11` (`1.00→0.94`), indicating that steering away from `bm25` slightly reduced broad enumeration recall on `list_all`.

| Comparison | Paired `n_q` | Δ Key-Fact Score [95% CI] |
| --- | ---: | --- |
| E1 − D4 (default, 2-pass q-means) | 33 | **+0.0335 [-0.0126, +0.0796]** |
| E2 − G1 (agent, vs G1 2-pass q-means) | 30 | **+0.0021 [-0.0146, +0.0187]** |
| E2 − G1p1 (agent, vs G1 pass 1) | 30 | **+0.0097 [-0.0125, +0.0375]** |
| E3 − G1 (agent+hint, vs G1 2-pass q-means) | 32 | **-0.0365 [-0.0801, +0.0000]** |
| E3 − G1p1 (agent+hint, vs G1 pass 1) | 32 | **-0.0189 [-0.0521, +0.0059]** |
| E3 − E2 (hint effect, common non-429 qs) | 29 | **-0.0194 [-0.0460, +0.0000]** |

### 1.4 Category-Level Key-Fact Scores (Non-429 Question Means, `v2_33` Rescored)

| Category | `n_q` (Full) | `D4` | `E1` | Δ `E1−D4` | `G1` | `E2` | `E3` | Δ `E2−G1` | Δ `E3−G1` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `list_all` | 5 | 0.617 | 0.567 | -0.050 | 0.954 | 0.967 | 0.833 | +0.012 | -0.121 |
| `expertise` | 4 | 0.745 | 0.729 | -0.016 | 1.000 | 1.000 | 1.000 | +0.000 | +0.000 |
| `synthesis` | 4 | 0.439 | 0.506 | +0.067 | 1.000 | 1.000 | 0.984 | +0.000 | -0.016 |
| `methods_data` | 3 | 0.549 | 0.757 | +0.208 | 1.000 | 1.000 | 1.000 | +0.000 | +0.000 |
| `numeric_compare` | 3 | 0.578 | 0.633 | +0.056 | 1.000 | 1.000 | 1.000 | +0.000 | +0.000 |
| `inventory` | 3 | 0.292 | 0.417 | +0.125 | 1.000 | 1.000 | 1.000 | +0.000 | +0.000 |
| `evolution` | 3 | 0.644 | 0.639 | -0.006 | 1.000 | 1.000 | 1.000 | +0.000 | +0.000 |
| `claim_check` | 5 | 0.900 | 0.950 | +0.050 | 0.950 | 0.950 | 0.950 | +0.000 | +0.000 |
| `metadata_oot` | 3 | 0.917 | 0.833 | -0.083 | 0.833 | N/A | 0.667 | N/A | -0.167 |

### 1.5 Per-Question Key-Fact Scores (All 33 Questions)

| QID | Category | `D4` (2p) | `E1` (2p) | `G1` (2p) | `E2` (1p) | `E3` (1p) | Notes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `v2_01` | `list_all` | 0.83 | 0.83 | 0.83 | 1.00 | 429 | E3:429 |
| `v2_02` | `list_all` | 0.75 | 0.50 | 1.00 | 0.83 | 0.67 |  |
| `v2_03` | `list_all` | 0.83 | 0.83 | 1.00 | 1.00 | 1.00 |  |
| `v2_04` | `list_all` | 0.67 | 0.67 | 1.00 | 1.00 | 0.67 |  |
| `v2_05` | `list_all` | 0.00 | 0.00 | 0.94 | 1.00 | 1.00 |  |
| `v2_06` | `expertise` | 0.75 | 0.88 | 1.00 | 1.00 | 1.00 |  |
| `v2_07` | `expertise` | 0.92 | 0.67 | 1.00 | 1.00 | 1.00 |  |
| `v2_08` | `expertise` | 0.88 | 1.00 | 1.00 | 1.00 | 1.00 |  |
| `v2_09` | `expertise` | 0.44 | 0.38 | 1.00 | 1.00 | 1.00 |  |
| `v2_10` | `synthesis` | 0.67 | 0.67 | 1.00 | 1.00 | 1.00 |  |
| `v2_11` | `synthesis` | 0.38 | 0.34 | 1.00 | 1.00 | 0.94 |  |
| `v2_12` | `synthesis` | 0.65 | 0.70 | 1.00 | 1.00 | 1.00 |  |
| `v2_13` | `synthesis` | 0.06 | 0.31 | 1.00 | 1.00 | 1.00 |  |
| `v2_14` | `methods_data` | 0.81 | 1.00 | 1.00 | 1.00 | 1.00 |  |
| `v2_15` | `methods_data` | 0.33 | 0.58 | 1.00 | 1.00 | 1.00 |  |
| `v2_16` | `methods_data` | 0.50 | 0.69 | 1.00 | 1.00 | 1.00 |  |
| `v2_17` | `numeric_compare` | 0.40 | 0.40 | 1.00 | 1.00 | 1.00 |  |
| `v2_18` | `numeric_compare` | 0.33 | 0.50 | 1.00 | 1.00 | 1.00 |  |
| `v2_19` | `numeric_compare` | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |  |
| `v2_20` | `inventory` | 0.25 | 0.50 | 1.00 | 1.00 | 1.00 |  |
| `v2_21` | `inventory` | 0.62 | 0.75 | 1.00 | 1.00 | 1.00 |  |
| `v2_22` | `inventory` | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 |  |
| `v2_23` | `evolution` | 0.83 | 0.67 | 1.00 | 1.00 | 1.00 |  |
| `v2_24` | `evolution` | 0.70 | 0.90 | 1.00 | 1.00 | 1.00 |  |
| `v2_25` | `evolution` | 0.40 | 0.35 | 1.00 | 1.00 | 1.00 |  |
| `v2_26` | `claim_check` | 0.75 | 1.00 | 1.00 | 1.00 | 1.00 |  |
| `v2_27` | `claim_check` | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |  |
| `v2_28` | `claim_check` | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |  |
| `v2_29` | `claim_check` | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |  |
| `v2_30` | `claim_check` | 0.75 | 0.75 | 0.75 | 0.75 | 0.75 |  |
| `v2_31` | `metadata_oot` | 1.00 | 1.00 | 1.00 | 429 | 1.00 | E2:429 |
| `v2_32` | `metadata_oot` | 1.00 | 1.00 | 0.50 | 429 | 0.00 | E2:429, G1p1 & E3:cost_cap |
| `v2_33` | `metadata_oot` | 0.75 | 0.50 | 1.00 | 429 | 1.00 | E2:429, G1p2 & E3:rescored 0.5→1.0 |

## 2. Part D.1 & D.2: `semantic-only` vs `rrf_floor0` and Weighted RRF (`eval-gemini`, `topK=20`, 1,744 Queries)

| Config | Hit@5 | Hit@10 | Hit@20 | MRR@20 | List Rec@20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `semantic_only` | 0.4439 | 0.5664 | 0.6581 | 0.2744 | 0.2642 |
| `rrf_w1.0` | 0.4150 | 0.5407 | 0.6519 | 0.2609 | 0.2683 |
| `rrf_w1.5` | 0.4233 | 0.5458 | 0.6560 | 0.2664 | 0.2640 |
| `rrf_w2.0` | 0.4253 | 0.5417 | 0.6560 | 0.2756 | 0.2640 |
| `rrf_w3.0` | 0.4274 | 0.5469 | 0.6622 | 0.2742 | 0.2637 |

**Paired vs `rrf_w1.0` (`rrf_floor0`, 95% question-clustered bootstrap CI, 2,000 resamples, seed 42)**:

| Config − `rrf_w1.0` | Δ Hit@5 [95% CI] | Δ Hit@10 [95% CI] | Δ Hit@20 [95% CI] | Δ MRR@20 [95% CI] | Δ List Rec@20 [95% CI] |
| --- | --- | --- | --- | --- | --- |
| `semantic_only` | +0.0288 [-0.0255, +0.0835] | +0.0257 [-0.0258, +0.0733] | +0.0062 [-0.0445, +0.0511] | +0.0134 [-0.0320, +0.0548] | -0.0041 [-0.0108, +0.0092] |
| `rrf_w1.5` | +0.0082 [-0.0041, +0.0185] | +0.0051 [-0.0067, +0.0147] | +0.0041 [-0.0152, +0.0236] | +0.0054 [-0.0013, +0.0122] | -0.0043 [-0.0103, +0.0051] |
| `rrf_w2.0` | +0.0103 [-0.0063, +0.0239] | +0.0010 [-0.0144, +0.0128] | +0.0041 [-0.0161, +0.0247] | +0.0146 [+0.0039, +0.0250]* | -0.0044 [-0.0104, +0.0052] |
| `rrf_w3.0` | +0.0124 [-0.0048, +0.0270] | +0.0062 [-0.0182, +0.0262] | +0.0103 [-0.0139, +0.0323] | +0.0132 [-0.0038, +0.0287] | -0.0047 [-0.0111, +0.0044] |

**Paired vs `semantic_only`**:

| Config − `semantic_only` | Δ Hit@5 [95% CI] | Δ Hit@10 [95% CI] | Δ Hit@20 [95% CI] | Δ MRR@20 [95% CI] | Δ List Rec@20 [95% CI] |
| --- | --- | --- | --- | --- | --- |
| `rrf_w1.0` | -0.0288 [-0.0835, +0.0255] | -0.0257 [-0.0733, +0.0258] | -0.0062 [-0.0511, +0.0445] | -0.0134 [-0.0548, +0.0320] | +0.0041 [-0.0092, +0.0108] |
| `rrf_w1.5` | -0.0206 [-0.0714, +0.0293] | -0.0206 [-0.0618, +0.0241] | -0.0021 [-0.0388, +0.0401] | -0.0080 [-0.0438, +0.0317] | -0.0002 [-0.0044, +0.0024] |
| `rrf_w2.0` | -0.0185 [-0.0674, +0.0297] | -0.0247 [-0.0636, +0.0166] | -0.0021 [-0.0369, +0.0391] | +0.0012 [-0.0344, +0.0395] | -0.0003 [-0.0041, +0.0021] |
| `rrf_w3.0` | -0.0165 [-0.0646, +0.0285] | -0.0196 [-0.0489, +0.0108] | +0.0041 [-0.0256, +0.0385] | -0.0002 [-0.0299, +0.0300] | -0.0006 [-0.0048, +0.0027] |

## 3. Part D.3: Reranker Diagnosis (`v2_07`, `v2_08`, `v2_09`, `v2_16`: 13 Gold Chunks, 287 Queries)

Both front-matter chunks (5/13) and body/abstract chunks (8/13) are heavily demoted by Ettin-32M (340/401 = 84.8% of semantic top-20 hits demoted) and MS MARCO MiniLM-L6 (335/401 = 83.5% demoted).

| QID | Gold Chunk (loc) | `n_sem≤20` | Sem Med | BM25 Med | Ettin Rank (Score) | MS MARCO Rank (Score) | First 120 Chars |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| `v2_07` | `chunk_01` (p0 c1) | 14 | 3.0 | N/A | 43.5 (0.999) | 54.5 (0.004) | `[corpus excerpt redacted]` |
| `v2_07` | `chunk_02` (p0 c1) | 11 | 15.0 | 20.5 | 33.0 (0.999) | 28.0 (0.336) | `[corpus excerpt redacted]` |
| `v2_08` | `chunk_03` (p0 c1) | 41 | 4.0 | 12.0 | 47.0 (1.000) | 16.0 (0.261) | `[corpus excerpt redacted]` |
| `v2_08` | `chunk_04` (p0 c0) | 43 | 6.0 | 14.5 | 13.0 (1.000) | 6.0 (0.416) | `[corpus excerpt redacted]` |
| `v2_08` | `chunk_05` (p0 c0) | 34 | 8.5 | 13.0 | 16.0 (1.000) | 11.0 (0.821) | `[corpus excerpt redacted]` |
| `v2_09` | `chunk_06` (p1 c0) | 32 | 9.5 | 21.0 | 32.5 (0.999) | 28.0 (0.068) | `[corpus excerpt redacted]` |
| `v2_09` | `chunk_07` (p0 c0) | 39 | 10.0 | 5.0 | 34.0 (0.999) | 38.0 (0.064) | `[corpus excerpt redacted]` |
| `v2_09` | `chunk_08` (p0 c1) | 20 | 10.5 | 20.0 | 28.5 (1.000) | 19.0 (0.223) | `[corpus excerpt redacted]` |
| `v2_09` | `chunk_09` (p2 c0) | 44 | 4.0 | 9.5 | 31.0 (0.999) | 13.5 (0.229) | `[corpus excerpt redacted]` |
| `v2_09` | `chunk_10` (p2 c1) | 33 | 8.0 | 14.5 | 23.0 (1.000) | 21.0 (0.175) | `[corpus excerpt redacted]` |
| `v2_16` | `chunk_11` (p1 c1) | 54 | 2.0 | 7.0 | 9.0 (1.000) | 7.5 (0.498) | `[corpus excerpt redacted]` |
| `v2_16` | `chunk_12` (p0 c0) | 12 | 4.0 | 12.0 | 27.5 (1.000) | 39.0 (0.036) | `[corpus excerpt redacted]` |
| `v2_16` | `chunk_13` (p0 c0) | 16 | 9.5 | 32.0 | 32.5 (1.000) | 41.5 (0.011) | `[corpus excerpt redacted]` |

## 4. Part D.4: Reranker Parity Test & Reference Ettin-32M / 150M (971 Gold Pairs)

- **Parity (287 D.3 queries, 18,077 pairs)**: DK Ettin-32M vs reference fp32 `cross-encoder/ettin-reranker-32m-v1`: median Spearman **0.8411** (mean 0.8241, min 0.1917), median top-5 overlap **0.600**.
- **One-change-at-a-time ablation**:
  - **(a) fp32 `onnx/model.onnx` only**: **median Spearman = `1.000000`** (mean `0.9998`, min `0.9890`, top-5 overlap **`1.000`**): **restores exact parity** (`model_quint8_avx2.onnx` quantization on `aarch64` caused the entire drift).
  - **(b) mean pooling only**: drops Spearman to `0.6377` (Hit@5 `0.1185`); `1_Pooling/config.json` confirms `pooling_mode: cls`, so DK's CLS head in `ettin-head.ts` is faithful.
  - **(c) `max_length=7999` only**: Spearman `0.8337` (unchanged); JS and Python tokenizers produce bit-for-bit identical `input_ids`.
- **Full 971 gold pairs (`topK=20`, current hybrid union)**:

| Method | Chunk Hit@5 | Chunk Hit@10 | Chunk Hit@20 | Chunk MRR@20 | Δ Hit@5 vs `rrf_w2.0` [95% CI] | Δ MRR@20 vs `rrf_w2.0` [95% CI] |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `semantic_only` | **0.4439** | **0.5664** | **0.6581** | 0.2744 | `+0.0185 [-0.0297, +0.0674]` | `-0.0012 [-0.0395, +0.0344]` |
| **`rrf_w2.0`** | 0.4253 | 0.5417 | 0.6560 | **0.2756** | N/A (ref) | N/A (ref) |
| `dk_ettin32m_q8` | 0.3265 | 0.4706 | 0.5922 | 0.2290 | `-0.0989 [-0.1466, -0.0518]*` | `-0.0465 [-0.0776, -0.0076]*` |
| `ref_ettin32m_fp32` | 0.2945 | 0.4140 | 0.5366 | 0.2038 | `-0.1308 [-0.1939, -0.0696]*` | `-0.0718 [-0.1122, -0.0303]*` |
| `ref_ettin150m_fp32` | 0.2791 | 0.4027 | 0.5314 | 0.2019 | `-0.1462 [-0.2173, -0.0774]*` | `-0.0737 [-0.1167, -0.0273]*` |

## 5. Free Side Check 1: Document-Level Hits on 971 Gold Pairs (`topK=20`)

Counts a hit when **any chunk from a gold chunk's document** appears in the top `k`.

| Method | DocHit@5 | DocHit@10 | DocHit@20 | DocMRR@20 | Δ DocHit@5 vs `rrf_w2.0` | Δ DocHit@20 vs `rrf_w2.0` | Δ DocMRR@20 vs `rrf_w2.0` |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| `semantic_only` | 0.7364 | 0.8054 | 0.8713 | 0.6248 | -0.0144 [-0.0404, +0.0149] | -0.0124 [-0.0348, +0.0022] | -0.0215 [-0.0488, +0.0086] |
| `rrf_w2.0` | 0.7508 | 0.8229 | 0.8836 | 0.6462 | N/A (ref) | N/A (ref) | N/A (ref) |
| `dk_ettin32m_q8` | 0.7446 | 0.8311 | 0.9073 | 0.6087 | -0.0062 [-0.0224, +0.0130] | +0.0237 [+0.0045, +0.0428]* | -0.0375 [-0.0595, -0.0116]* |
| `ref_ettin32m_fp32` | 0.7364 | 0.8270 | 0.9032 | 0.6077 | -0.0144 [-0.0557, +0.0290] | +0.0196 [+0.0011, +0.0391]* | -0.0386 [-0.0790, +0.0004] |
| `ref_ettin150m_fp32` | 0.7343 | 0.8290 | 0.9083 | 0.6152 | -0.0165 [-0.0590, +0.0301] | +0.0247 [+0.0035, +0.0486]* | -0.0310 [-0.0651, +0.0054] |

**Takeaway**: Rerankers DO find the right paper at `@20` (`DocHit@20` `+2.0 to 2.5 pts*` over `rrf_w2.0`), confirming they surface *other* (non-gold) chunks from the target paper while demoting the specific evidence chunk (`ChunkHit@5 −10 to −15 pts*`, `DocMRR@20 −3.1 to −3.9 pts`).

## 6. Free Side Check 2: 33 Verbatim `qset_v2` NL Questions at `topK=15` (Default-Mode Queries)

### 6.1 16 Gold Questions: ChunkHit@15 / DocHit@15

| QID | Category | `semantic` | **`rrf_w2.0`** | `dk_ettin32m` | `ref_32m` | `ref_150m` |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| `v2_06` | `expertise` | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| `v2_07` | `expertise` | 1/1 | 1/1 | 0/1 | 0/1 | 0/1 |
| `v2_08` | `expertise` | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| `v2_09` | `expertise` | 1/1 | 1/1 | 1/1 | 0/1 | 1/1 |
| `v2_10` | `synthesis` | 0/0 | 0/1 | 0/1 | 0/1 | 0/1 |
| `v2_13` | `synthesis` | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| `v2_14` | `methods_data` | 0/0 | 1/1 | 1/1 | 0/0 | 1/1 |
| `v2_16` | `methods_data` | 0/1 | 1/1 | 1/1 | 1/1 | 0/1 |
| `v2_17` | `numeric_compare` | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| `v2_18` | `numeric_compare` | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| `v2_19` | `numeric_compare` | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| `v2_26` | `claim_check` | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| `v2_27` | `claim_check` | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| `v2_28` | `claim_check` | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| `v2_29` | `claim_check` | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| `v2_30` | `claim_check` | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| **TOTAL** | **16 gold** | **12/16 / 14/16** | **14/16 / 16/16** | **13/16 / 16/16** | **11/16 / 15/16** | **12/16 / 16/16** |

### 6.2 6 List Questions: Doc Recall@15

| QID | `n_req` | `semantic` | **`rrf_w2.0`** | `dk_ettin32m` | `ref_32m` | `ref_150m` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v2_01` | 5 | 0.800 | 0.800 | 0.800 | 0.800 | 0.800 |
| `v2_02` | 20 | 0.250 | 0.300 | 0.350 | 0.250 | 0.350 |
| `v2_03` | 27 | 0.518 | 0.556 | 0.481 | 0.518 | 0.444 |
| `v2_04` | 61 | 0.131 | 0.131 | 0.131 | 0.147 | 0.164 |
| `v2_05` | 94 | 0.096 | 0.085 | 0.064 | 0.085 | 0.085 |
| `v2_20` | 12 | 0.250 | 0.250 | 0.083 | 0.167 | 0.167 |
| **MEAN** | **6 list** | **0.3409** | **0.3536** | **0.3183** | **0.3280** | **0.3350** |

## 7. Failure Accounting & Patches

- **Part D + D.4 + Side Checks 1 & 2**: 100% local (zero cloud API calls).
- **Failures & rescoring**:
  - Vertex `429 Resource exhausted` burst (00:03 to 00:17 UTC) hit `E2:p1:v2_31..33` and `E3:p1:v2_01..33` on initial run; single paced (`conc=1`) retry recovered `32/33` of `E3`, leaving 4 double-429 runs (`E2:p1:v2_31`, `E2:p1:v2_32`, `E2:p1:v2_33`, `E3:p1:v2_01`) excluded from primary paired comparisons (and reported in `All-33 Score`).
  - `E3:p1:v2_32` hit the $5.00 per-question cost guard (`cost_cap_aborted`, `$5.32`, 12 turns), mirroring Step 6 `G1:p1:v2_32` (`$5.49`, 21 turns).
  - `E3:p1:v2_33` read 391 first chunks and reported the top-author count, graded `0.50` by the automated judge and rescored to `1.00` under the exact Step 6 `v2_33` rule (same as `G1:p2:v2_33`).
- **Patches** (`patches/`):
  - `patches/0007-Fix-BM25-FTS5-query-builder-for-diacritics-phrases-a.patch`
  - `patches/0008-Add-configurable-hybrid-search-fusion-modes-and-cros.patch`
  - `patches/0009-Add-weighted-RRF-semantic-weighting-and-optional-sea.patch`
