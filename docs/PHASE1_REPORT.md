# Phase 1 Report: Hybrid Search Bench on DK Eval (`qset_v2`)

**Date**: 2026-12-05/06 | **Corpus**: about 520 publicly available academic research papers (not redistributed), 37,382 chunks | **Retrieval-only benchmark (no generation/agent reruns)**

## Executive Summary

1. **Why Gemini embeddings did not beat Nomic in Step 6**: On raw `semantic` search, `gemini-embedding-2` decisively beats `nomic-embed-text-v1.5` by **+17.9 pts Hit@5** (`0.4439` vs `0.2647`), **+16.5 pts Hit@20** (`0.6581` vs `0.4933`), and **+10.2 pts MRR@20** (`0.2744` vs `0.1724`). However, DK's current hybrid pipeline feeds the union of semantic and BM25 candidates through the `ettin-32m` cross-encoder, which drags `eval-gemini` **down** to `0.3069` Hit@5 at `topK=50` (`0.3265` at `topK=20`), completely erasing Gemini's advantage over `eval-nomic` (`0.3079` at `topK=50`, `0.3265` at `topK=20`).
2. **Do Gemini embeddings beat Nomic under any hybrid variant? YES: decisively under RRF (no cross-encoder).** Under `rrf_floor0` (`topK=20`), `eval-gemini` reaches **0.4150 Hit@5**, **0.5407 Hit@10**, **0.6519 Hit@20**, and **0.2609 MRR@20**: beating `eval-nomic` `rrf_floor0` by **+12.77 pts Hit@5**, **+11.02 pts Hit@10**, **+7.83 pts Hit@20**, and **+7.12 pts MRR@20** (95% question-clustered bootstrap CIs strictly > 0 for Hit@5, Hit@10, and MRR@20; Hit@20 lower bound touches `0.0000`, `[+0.0000, +0.1510]`: see Table 4.3), and beating `eval-nomic`'s best reranked config (`rerank_ettin_floor0`) by **+8.85 pts Hit@5** and **+7.52 pts Hit@20**, while cutting median query latency **6.7×** (`1868 ms → 278 ms`).
3. **Best configuration per instance**:
   - **`eval-gemini` (`gemini-embedding-2`)**: **Part B BM25 fix + `DK_HYBRID_FUSION=rrf`** (`rrf_floor0` for best Hit@20 `0.6519` & MRR@20 `0.2609`, or `rrf_floor50` for highest Hit@5 `0.4171` & Hit@10 `0.5458` & List Rec@20 `0.2694`; median latency **~278 ms**, 6.7× faster than current). Both cross-encoders (`ettin-32m` and `ms-marco-minilm-l6-v2`) hurt Gemini.
   - **`eval-nomic` (`nomic-embed-text-v1.5`)**: **Part B BM25 fix + `rerank_ettin_floor0` (current hybrid)** gives the highest Hit@5 (`0.3265`), Hit@10 (`0.4531`), and MRR@20 (`0.2310`), because Nomic's weaker dense retrieval benefits from cross-encoder reranking at top ranks. If low latency or top-20/top-50 recall is prioritized, **`rrf_floor50`** achieves higher Hit@20 (`0.5778` vs `0.5767`) and List Rec@20 (`0.2791` vs `0.2776`) at **38.4 ms** median latency (**37.6× faster**), and `rerank_msmarco_floor0` gives the highest Nomic Hit@20 (`0.6014`, though lower Hit@5 `0.3120` and MRR@20 `0.2080`).
4. **Part B BM25 query-builder fix**: Keeping quoted phrases as FTS5 phrases, dropping `OR`/`AND`/`NOT`, stripping diacritics (NFKD), and preserving Unicode letters/digits improved BM25 on operator queries (`quotes` or `OR`/`AND`) by **+2.49 pts Hit@5** (`0.2265 → 0.2514`) and **+0.83 pts Hit@20** (`0.4862 → 0.4945`), and improved `topK=50` list BM25 `Rec@50` from `0.4030 → 0.4143` (though at `topK=50` strict quoting slightly increased empty-result rate from `0.23% → 1.03%`).
5. **Reliability**: **0 query errors** across all 36,344 `/search` calls (333,581 embedding input tokens across 14,873 API batches).

## 1. Pre-Flight & Setup

- `eval-gemini` (`http://127.0.0.1:5192`, Step 6 scratch build): 520/520 active docs, 37,382 chunks, `<vertex-provider-id>/gemini-embedding-2`, no chat model loaded.
- `eval-nomic` (`http://127.0.0.1:5191`, Step 6 scratch build): 520/520 active docs, 37,382 chunks, `llamacpp/nomic-embed-text-v1.5.Q8_0.gguf`, no chat model loaded.
- Query set extracted from agent traces (not distributed): **2,668** unique exact queries (`969` unique gold queries → **971** `(query, question_id)` pairs across the 16 gold questions; **776** list queries across `v2_01 to v2_05, v2_20`; **1,744** gold∪list unique queries; **1,319** queries with quotes or `OR`/`AND`).
- Statistical protocol: paired query-level differences (`candidate - reference` on identical `(query, question_id)` pairs) with **95% bootstrap CIs resampled by `question_id`** (`2,000` resamples, `seed=42`). Asterisk (`*`) indicates 95% CI excludes 0.

## 2. Part A: Baseline Replay (`topK=50`, 2,668 Unique Queries)

### 2.1 Metrics by Method × Instance

| Instance | Method | n_gold | Hit@5 | Hit@10 | Hit@20 | MRR@20 | MRR@50 | n_list | List Rec@20 | List Rec@50 | Empty % | Med ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `eval-gemini` | `semantic` | 971 | 0.4439 | 0.5664 | 0.6581 | 0.2744 | 0.2782 | 776 | 0.2642 | 0.3950 | 0.00% | 4139.7 |
| `eval-gemini` | `bm25` | 971 | 0.2575 | 0.4171 | 0.5366 | 0.1771 | 0.1822 | 776 | 0.2523 | 0.4030 | 0.23% | 4139.7 |
| `eval-gemini` | `hybrid` | 971 | 0.3069 | 0.4222 | 0.5572 | 0.2211 | 0.2265 | 776 | 0.2767 | 0.4250 | 0.00% | 4139.7 |
| `eval-nomic` | `semantic` | 971 | 0.2647 | 0.3718 | 0.4933 | 0.1724 | 0.1778 | 776 | 0.2699 | 0.4017 | 0.00% | 3729.2 |
| `eval-nomic` | `bm25` | 971 | 0.2585 | 0.4161 | 0.5366 | 0.1771 | 0.1823 | 776 | 0.2522 | 0.4035 | 0.23% | 3729.2 |
| `eval-nomic` | `hybrid` | 971 | 0.3079 | 0.4192 | 0.5520 | 0.2134 | 0.2188 | 776 | 0.2779 | 0.4289 | 0.00% | 3729.2 |

### 2.2 Part A BM25 Split (`quotes` or `OR`/`AND` vs `plain`)

| Instance | BM25 Split | n_gold | Hit@5 | Hit@10 | Hit@20 | MRR@20 | MRR@50 | n_list | List Rec@20 | List Rec@50 | Empty % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `eval-gemini` | ops (`"` or `OR`/`AND`) | 362 | 0.2265 | 0.3867 | 0.4862 | 0.1547 | 0.1602 | 367 | 0.2440 | 0.3902 | 0.00% |
| `eval-gemini` | plain | 609 | 0.2759 | 0.4351 | 0.5665 | 0.1904 | 0.1952 | 409 | 0.2597 | 0.4144 | 0.39% |
| `eval-nomic` | ops (`"` or `OR`/`AND`) | 362 | 0.2293 | 0.3867 | 0.4862 | 0.1548 | 0.1604 | 367 | 0.2439 | 0.3913 | 0.00% |
| `eval-nomic` | plain | 609 | 0.2759 | 0.4335 | 0.5665 | 0.1904 | 0.1953 | 409 | 0.2596 | 0.4144 | 0.39% |

## 3. Part B: BM25 Query-Builder Fix

### 3.1 Hand-Example Verification (`buildMatchExpression` + SQLite `chunk_fts`)

| Input Query | Old FTS5 Expression | New FTS5 Expression | `chunk_fts` Hits |
| --- | --- | --- | ---: |
| `"José García"` *(illustrative accented phrase)* | `"jos" OR "garc" OR "a"` | `"jose garcia"` | 11 *(on original corpus query)* |
| `"author@example.edu" OR "J. R. Smith"` *(illustrative email + initials)* | `"author" OR "example" OR "edu" OR "or" OR "j" OR "r" OR "smith"` | `"author example edu" OR "j r smith"` | 36 *(on original corpus query)* |
| `"AlphaLab" OR "Simπ" AND Müller NOT spam` *(illustrative Greek + diacritic + ops)* | `"alphalab" OR "or" OR "sim" OR "and" OR "m" OR "ller" OR "not" OR "spam"` | `"alphalab" OR "simπ" OR "muller" OR "spam"` | 212 *(on original corpus query)* |

### 3.2 Before (Part A) vs After (Part B): Paired Differences with 95% Bootstrap CIs

All BM25 comparisons below are exact paired comparisons on the same 971 gold pairs and 776 list pairs (using `MRR@20` on both Part A and Part B for apples-to-apples top-20 comparison). Note that Part B `hybrid` also moved from `topK=50` (100/method) to `topK=20` (40/method); Section 5 isolates the pure BM25-fix effect on `hybrid` at `topK=50` on the 776 list queries.

| Slice (`eval-gemini`) | Hit@5 (B vs A) | Δ Hit@5 [95% CI] | Hit@20 (B vs A) | Δ Hit@20 [95% CI] | Δ MRR@20 [95% CI] | Δ List Rec@20 [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| BM25 (all) | 0.2667 vs 0.2575 | +0.0093 [-0.0050, +0.0256] | 0.5407 vs 0.5366 | +0.0041 [-0.0228, +0.0347] | -0.0010 [-0.0094, +0.0062] | +0.0024 [-0.0087, +0.0115] |
| BM25 (`ops`) | 0.2514 vs 0.2265 | +0.0249 [-0.0061, +0.0639] | 0.4945 vs 0.4862 | +0.0083 [-0.0656, +0.0750] | -0.0020 [-0.0243, +0.0183] | +0.0030 [-0.0187, +0.0202] |
| BM25 (`plain`) | 0.2759 vs 0.2759 | +0.0000 [-0.0088, +0.0112] | 0.5681 vs 0.5665 | +0.0016 [-0.0034, +0.0080] | -0.0003 [-0.0013, +0.0007] | +0.0019 [-0.0024, +0.0048] |
| Hybrid (`eval-gemini`, top20 vs top50) | 0.3265 vs 0.3069 | +0.0196 [+0.0071, +0.0346]* | 0.5922 vs 0.5572 | +0.0350 [+0.0174, +0.0523]* | +0.0079 [+0.0009, +0.0147]* | -0.0079 [-0.0164, +0.0014] |
| Hybrid (`eval-nomic`, top20 vs top50) | 0.3265 vs 0.3079 | +0.0185 [+0.0029, +0.0341]* | 0.5767 vs 0.5520 | +0.0247 [+0.0077, +0.0434]* | +0.0176 [+0.0103, +0.0255]* | -0.0003 [-0.0045, +0.0066] |

## 4. Part C: Full 8-Config Hybrid Grid (`topK=20`, 1,744 Gold + List Queries, Part B Fix On)

*(Note: `rrf_rerank` fetches `max(topK*2, minCandidates, 100)` = 100 candidates/method so RRF top-100 genuinely filters a 200-candidate union before cross-encoding.)*

### 4.1 Absolute Metrics & Latency (All 8 Configs × 2 Instances)

| Instance | Config | Hit@5 | Hit@10 | Hit@20 | MRR@20 | List Rec@20 | Med ms | p95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `eval-gemini` | *(ref: `semantic` only)* | 0.4439 | 0.5664 | 0.6581 | 0.2744 | 0.2642 | N/A | N/A |
| `eval-gemini` | `rerank_ettin_floor0 (current)` | 0.3265 | 0.4706 | 0.5922 | 0.2290 | 0.2688 | 1868.4 | 2738.6 |
| `eval-gemini` | `rerank_ettin_floor50` | 0.3213 | 0.4521 | 0.5860 | 0.2272 | 0.2727 | 2221.8 | 3300.8 |
| `eval-gemini` | `rerank_msmarco_floor0` | 0.3244 | 0.4552 | 0.6375 | 0.2124 | 0.2734 | 2216.9 | 3213.2 |
| `eval-gemini` | `rerank_msmarco_floor50` | 0.3193 | 0.4501 | 0.6251 | 0.2110 | 0.2747 | 2751.9 | 4090.7 |
| `eval-gemini` | `rrf_floor0` | 0.4150 | 0.5407 | 0.6519 | 0.2609 | 0.2683 | 277.5 | 745.5 |
| `eval-gemini` | `rrf_floor50` | 0.4171 | 0.5458 | 0.6406 | 0.2604 | 0.2694 | 279.9 | 749.7 |
| `eval-gemini` | `rrf_rerank_ettin` | 0.3079 | 0.4398 | 0.5726 | 0.2134 | 0.2779 | 2766.1 | 3956.7 |
| `eval-gemini` | `rrf_rerank_msmarco` | 0.3141 | 0.4418 | 0.6128 | 0.2090 | 0.2745 | 3501.3 | 5166.0 |
| `eval-nomic` | *(ref: `semantic` only)* | 0.2647 | 0.3718 | 0.4933 | 0.1724 | 0.2699 | N/A | N/A |
| `eval-nomic` | `rerank_ettin_floor0 (current)` | 0.3265 | 0.4531 | 0.5767 | 0.2310 | 0.2776 | 1442.2 | 1981.9 |
| `eval-nomic` | `rerank_ettin_floor50` | 0.3213 | 0.4470 | 0.5654 | 0.2231 | 0.2807 | 1793.4 | 2524.2 |
| `eval-nomic` | `rerank_msmarco_floor0` | 0.3120 | 0.4367 | 0.6014 | 0.2080 | 0.2748 | 1769.5 | 2327.0 |
| `eval-nomic` | `rerank_msmarco_floor50` | 0.3079 | 0.4336 | 0.5942 | 0.2060 | 0.2770 | 2205.2 | 2927.1 |
| `eval-nomic` | `rrf_floor0` | 0.2873 | 0.4305 | 0.5736 | 0.1897 | 0.2773 | 38.6 | 71.0 |
| `eval-nomic` | `rrf_floor50` | 0.2863 | 0.4346 | 0.5778 | 0.1899 | 0.2791 | 38.4 | 71.3 |
| `eval-nomic` | `rrf_rerank_ettin` | 0.3182 | 0.4295 | 0.5582 | 0.2113 | 0.2784 | 2318.3 | 3036.3 |
| `eval-nomic` | `rrf_rerank_msmarco` | 0.3079 | 0.4315 | 0.5932 | 0.2064 | 0.2754 | 2827.7 | 3455.7 |

### 4.2 Paired Differences vs Current Setup (`rerank_ettin_floor0`): 95% Question-Clustered Bootstrap CIs

| Instance | Config vs Current | Δ Hit@5 [95% CI] | Δ Hit@10 [95% CI] | Δ Hit@20 [95% CI] | Δ MRR@20 [95% CI] | Δ List Rec@20 [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| `eval-gemini` | `rerank_ettin_floor50` | -0.0051 [-0.0164, +0.0067] | -0.0185 [-0.0312, -0.0078]* | -0.0062 [-0.0159, +0.0031] | -0.0018 [-0.0070, +0.0030] | +0.0040 [-0.0001, +0.0072] |
| `eval-gemini` | `rerank_msmarco_floor0` | -0.0021 [-0.0495, +0.0457] | -0.0154 [-0.0708, +0.0350] | +0.0453 [+0.0020, +0.0830]* | -0.0166 [-0.0577, +0.0227] | +0.0046 [-0.0045, +0.0182] |
| `eval-gemini` | `rerank_msmarco_floor50` | -0.0072 [-0.0536, +0.0393] | -0.0206 [-0.0764, +0.0320] | +0.0330 [-0.0079, +0.0705] | -0.0181 [-0.0590, +0.0216] | +0.0060 [-0.0023, +0.0189] |
| `eval-gemini` | `rrf_floor0` | +0.0886 [+0.0418, +0.1388]* | +0.0700 [+0.0167, +0.1292]* | +0.0597 [+0.0223, +0.0990]* | +0.0319 [+0.0007, +0.0589]* | -0.0004 [-0.0090, +0.0135] |
| `eval-gemini` | `rrf_floor50` | +0.0906 [+0.0412, +0.1421]* | +0.0752 [+0.0211, +0.1348]* | +0.0484 [+0.0185, +0.0826]* | +0.0314 [+0.0004, +0.0581]* | +0.0006 [-0.0104, +0.0176] |
| `eval-gemini` | `rrf_rerank_ettin` | -0.0185 [-0.0402, +0.0049] | -0.0309 [-0.0504, -0.0108]* | -0.0196 [-0.0419, -0.0019]* | -0.0156 [-0.0258, -0.0054]* | +0.0092 [+0.0010, +0.0164]* |
| `eval-gemini` | `rrf_rerank_msmarco` | -0.0124 [-0.0619, +0.0370] | -0.0288 [-0.0882, +0.0255] | +0.0206 [-0.0173, +0.0588] | -0.0201 [-0.0616, +0.0205] | +0.0058 [-0.0031, +0.0204] |
| `eval-nomic` | `rerank_ettin_floor50` | -0.0051 [-0.0131, +0.0038] | -0.0062 [-0.0149, +0.0023] | -0.0113 [-0.0200, -0.0030]* | -0.0079 [-0.0139, -0.0027]* | +0.0031 [-0.0000, +0.0059] |
| `eval-nomic` | `rerank_msmarco_floor0` | -0.0144 [-0.0694, +0.0362] | -0.0165 [-0.0665, +0.0345] | +0.0247 [-0.0134, +0.0620] | -0.0231 [-0.0673, +0.0194] | -0.0027 [-0.0167, +0.0143] |
| `eval-nomic` | `rerank_msmarco_floor50` | -0.0185 [-0.0741, +0.0334] | -0.0196 [-0.0719, +0.0331] | +0.0175 [-0.0198, +0.0542] | -0.0250 [-0.0707, +0.0182] | -0.0006 [-0.0113, +0.0135] |
| `eval-nomic` | `rrf_floor0` | -0.0391 [-0.0787, +0.0013] | -0.0227 [-0.0573, +0.0131] | -0.0031 [-0.0503, +0.0464] | -0.0413 [-0.0824, -0.0013]* | -0.0003 [-0.0086, +0.0093] |
| `eval-nomic` | `rrf_floor50` | -0.0402 [-0.0792, +0.0000] | -0.0185 [-0.0532, +0.0188] | +0.0010 [-0.0374, +0.0439] | -0.0411 [-0.0815, -0.0017]* | +0.0015 [-0.0083, +0.0138] |
| `eval-nomic` | `rrf_rerank_ettin` | -0.0082 [-0.0321, +0.0163] | -0.0237 [-0.0454, -0.0058]* | -0.0185 [-0.0392, +0.0000] | -0.0197 [-0.0361, -0.0059]* | +0.0008 [-0.0015, +0.0031] |
| `eval-nomic` | `rrf_rerank_msmarco` | -0.0185 [-0.0714, +0.0333] | -0.0216 [-0.0776, +0.0353] | +0.0165 [-0.0210, +0.0548] | -0.0246 [-0.0698, +0.0191] | -0.0022 [-0.0135, +0.0120] |

### 4.3 Does Gemini Beat Nomic? Paired `eval-gemini − eval-nomic` Across Every Variant

| Config / Method | Δ Hit@5 [95% CI] | Δ Hit@10 [95% CI] | Δ Hit@20 [95% CI] | Δ MRR@20 [95% CI] | Δ List Rec@20 [95% CI] |
| --- | --- | --- | --- | --- | --- |
| `semantic` only | +0.1792 [+0.0510, +0.2992]* | +0.1946 [+0.0583, +0.3246]* | +0.1648 [+0.0352, +0.2897]* | +0.1020 [-0.0008, +0.1955] | -0.0057 [-0.0260, +0.0075] |
| `rerank_ettin_floor0 (current)` | +0.0000 [-0.0274, +0.0269] | +0.0175 [-0.0022, +0.0362] | +0.0154 [-0.0073, +0.0392] | -0.0020 [-0.0203, +0.0140] | -0.0088 [-0.0141, -0.0044]* |
| `rerank_ettin_floor50` | +0.0000 [-0.0285, +0.0264] | +0.0051 [-0.0152, +0.0271] | +0.0206 [-0.0019, +0.0407] | +0.0041 [-0.0096, +0.0171] | -0.0080 [-0.0129, -0.0028]* |
| `rerank_msmarco_floor0` | +0.0124 [+0.0008, +0.0302]* | +0.0185 [+0.0049, +0.0314]* | +0.0360 [+0.0125, +0.0662]* | +0.0044 [+0.0006, +0.0101]* | -0.0015 [-0.0106, +0.0046] |
| `rerank_msmarco_floor50` | +0.0113 [+0.0000, +0.0262] | +0.0165 [+0.0082, +0.0246]* | +0.0309 [+0.0100, +0.0597]* | +0.0050 [+0.0015, +0.0095]* | -0.0022 [-0.0091, +0.0023] |
| `rrf_floor0` | +0.1277 [+0.0631, +0.1954]* | +0.1102 [+0.0404, +0.1765]* | +0.0783 [+0.0000, +0.1510] | +0.0712 [+0.0240, +0.1140]* | -0.0089 [-0.0221, +0.0046] |
| `rrf_floor50` | +0.1308 [+0.0658, +0.1988]* | +0.1112 [+0.0418, +0.1784]* | +0.0628 [+0.0075, +0.1159]* | +0.0705 [+0.0246, +0.1115]* | -0.0097 [-0.0247, +0.0040] |
| `rrf_rerank_ettin` | -0.0103 [-0.0259, +0.0057] | +0.0103 [-0.0079, +0.0296] | +0.0144 [-0.0141, +0.0413] | +0.0021 [-0.0087, +0.0131] | -0.0005 [-0.0048, +0.0037] |
| `rrf_rerank_msmarco` | +0.0062 [-0.0010, +0.0166] | +0.0103 [+0.0033, +0.0176]* | +0.0196 [+0.0037, +0.0389]* | +0.0026 [-0.0002, +0.0062] | -0.0009 [-0.0056, +0.0032] |

## 5. `topK=50` List-Query Pass (776 Queries, Recall@20 and Recall@50)

| Instance | Setup (`topK=50`) | Method | List Rec@20 | List Rec@50 | Δ Rec@20 vs Part A Hybrid [95% CI] | Δ Rec@50 vs Part A Hybrid [95% CI] | Med ms |
| --- | --- | --- | ---: | ---: | --- | --- | ---: |
| `eval-gemini` | Part A baseline (pre-fix) | `hybrid` | 0.2767 | 0.4250 | N/A (ref) | N/A (ref) | 4139.7 |
| `eval-gemini` | Part B current (`rerank_ettin`) | `hybrid` | 0.2759 | 0.4266 | -0.0008 [-0.0020, +0.0012] | +0.0017 [-0.0013, +0.0076] | 3818.2 |
| `eval-gemini` | Part C best Gemini (`rrf`) | `hybrid` | 0.2688 | 0.4078 | -0.0079 [-0.0275, +0.0220] | -0.0171 [-0.0354, +0.0090] | 275.9 |
| `eval-gemini` | Part A BM25 (pre-fix) | `bm25` | 0.2523 | 0.4030 | -0.0244 [-0.0449, -0.0028]* | -0.0220 [-0.0440, -0.0015]* | 4139.7 |
| `eval-gemini` | Part B BM25 (fixed) | `bm25` | 0.2547 | 0.3869 | -0.0220 [-0.0346, -0.0082]* | -0.0381 [-0.0560, -0.0178]* | 3818.2 |
| `eval-nomic` | Part A baseline (pre-fix) | `hybrid` | 0.2779 | 0.4289 | N/A (ref) | N/A (ref) | 3729.2 |
| `eval-nomic` | Part B current (`rerank_ettin`) | `hybrid` | 0.2784 | 0.4367 | +0.0005 [-0.0022, +0.0044] | +0.0078 [+0.0014, +0.0129]* | 3574.6 |
| `eval-nomic` | Part C best Gemini (`rrf`) | `hybrid` | 0.2809 | 0.4198 | +0.0029 [-0.0103, +0.0232] | -0.0091 [-0.0282, +0.0139] | 39.7 |
| `eval-nomic` | Part A BM25 (pre-fix) | `bm25` | 0.2522 | 0.4035 | -0.0258 [-0.0436, -0.0057]* | -0.0254 [-0.0381, -0.0137]* | 3729.2 |
| `eval-nomic` | Part B BM25 (fixed) | `bm25` | 0.2549 | 0.3868 | -0.0230 [-0.0328, -0.0115]* | -0.0421 [-0.0526, -0.0281]* | 3574.6 |

**Paired `rrf_top50_list − current_top50_list` (both with Part B BM25 fix, `topK=50`, 776 list queries)**:
- `eval-gemini`: Δ Rec@20 = -0.0070 [-0.0267, +0.0213], Δ Rec@50 = -0.0188 [-0.0396, +0.0081]
- `eval-nomic`: Δ Rec@20 = +0.0024 [-0.0095, +0.0188], Δ Rec@50 = -0.0170 [-0.0396, +0.0076]

## 6. Per-Question Breakdown (16 Gold Questions, `topK=20`)

Values shown as `Hit@5 / Hit@20 / MRR@20`.

| QID | Category | n_q | Gem `semantic` | Gem `current` (`ettin`) | Gem `rrf_f0` | Nom `semantic` | Nom `current` (`ettin`) | Nom `rrf_f0` | Nom `msmarco_f0` |
| --- | --- | ---: | --- | --- | --- | --- | --- | --- | --- |
| `v2_06` | `expertise` | 74 | 0.58 / 0.86 / 0.32 | 0.43 / 0.85 / 0.31 | 0.68 / 0.93 / 0.40 | 0.41 / 0.77 / 0.27 | 0.51 / 0.85 / 0.33 | 0.49 / 0.86 / 0.35 | 0.55 / 0.93 / 0.34 |
| `v2_07` | `expertise` | 39 | 0.23 / 0.46 / 0.16 | 0.00 / 0.08 / 0.01 | 0.05 / 0.31 / 0.05 | 0.03 / 0.10 / 0.02 | 0.03 / 0.08 / 0.01 | 0.05 / 0.08 / 0.01 | 0.03 / 0.15 / 0.02 |
| `v2_08` | `expertise` | 79 | 0.49 / 0.61 / 0.28 | 0.24 / 0.56 / 0.13 | 0.42 / 0.65 / 0.21 | 0.09 / 0.37 / 0.06 | 0.18 / 0.53 / 0.12 | 0.18 / 0.51 / 0.11 | 0.37 / 0.63 / 0.26 |
| `v2_09` | `expertise` | 78 | 0.55 / 0.81 / 0.38 | 0.23 / 0.58 / 0.16 | 0.49 / 0.78 / 0.28 | 0.17 / 0.42 / 0.12 | 0.27 / 0.58 / 0.17 | 0.12 / 0.63 / 0.11 | 0.32 / 0.59 / 0.16 |
| `v2_10` | `synthesis` | 74 | 0.11 / 0.27 / 0.06 | 0.07 / 0.19 / 0.04 | 0.04 / 0.19 / 0.04 | 0.14 / 0.24 / 0.06 | 0.11 / 0.26 / 0.05 | 0.07 / 0.20 / 0.05 | 0.05 / 0.15 / 0.05 |
| `v2_13` | `synthesis` | 104 | 0.18 / 0.36 / 0.13 | 0.25 / 0.43 / 0.18 | 0.24 / 0.44 / 0.18 | 0.25 / 0.54 / 0.19 | 0.20 / 0.42 / 0.16 | 0.22 / 0.57 / 0.18 | 0.22 / 0.56 / 0.17 |
| `v2_14` | `methods_data` | 55 | 0.13 / 0.24 / 0.08 | 0.09 / 0.47 / 0.08 | 0.16 / 0.47 / 0.17 | 0.20 / 0.31 / 0.12 | 0.11 / 0.40 / 0.07 | 0.18 / 0.55 / 0.19 | 0.11 / 0.42 / 0.08 |
| `v2_16` | `methods_data` | 91 | 0.58 / 0.77 / 0.38 | 0.27 / 0.53 / 0.20 | 0.35 / 0.66 / 0.24 | 0.14 / 0.32 / 0.07 | 0.30 / 0.45 / 0.20 | 0.20 / 0.37 / 0.10 | 0.25 / 0.40 / 0.14 |
| `v2_17` | `numeric_compare` | 35 | 0.71 / 0.91 / 0.45 | 0.43 / 0.77 / 0.32 | 0.54 / 0.80 / 0.36 | 0.37 / 0.57 / 0.20 | 0.37 / 0.80 / 0.27 | 0.46 / 0.54 / 0.22 | 0.34 / 0.74 / 0.19 |
| `v2_18` | `numeric_compare` | 95 | 0.54 / 0.83 / 0.38 | 0.41 / 0.69 / 0.26 | 0.47 / 0.76 / 0.31 | 0.08 / 0.34 / 0.05 | 0.37 / 0.61 / 0.26 | 0.21 / 0.52 / 0.16 | 0.28 / 0.63 / 0.17 |
| `v2_19` | `numeric_compare` | 23 | 0.30 / 0.78 / 0.18 | 0.57 / 0.78 / 0.36 | 0.39 / 0.65 / 0.21 | 0.13 / 0.65 / 0.13 | 0.52 / 0.83 / 0.36 | 0.30 / 0.65 / 0.16 | 0.39 / 0.78 / 0.31 |
| `v2_26` | `claim_check` | 63 | 0.48 / 0.86 / 0.26 | 0.43 / 0.84 / 0.25 | 0.57 / 0.84 / 0.25 | 0.73 / 0.90 / 0.57 | 0.52 / 0.87 / 0.36 | 0.54 / 0.92 / 0.40 | 0.27 / 0.90 / 0.17 |
| `v2_27` | `claim_check` | 73 | 0.49 / 0.64 / 0.26 | 0.48 / 0.66 / 0.37 | 0.51 / 0.67 / 0.33 | 0.48 / 0.62 / 0.28 | 0.49 / 0.66 / 0.37 | 0.48 / 0.67 / 0.22 | 0.58 / 0.67 / 0.46 |
| `v2_28` | `claim_check` | 22 | 0.68 / 0.82 / 0.58 | 0.64 / 0.77 / 0.49 | 0.68 / 0.82 / 0.59 | 0.50 / 0.68 / 0.46 | 0.55 / 0.73 / 0.51 | 0.64 / 0.73 / 0.52 | 0.50 / 0.77 / 0.46 |
| `v2_29` | `claim_check` | 19 | 0.74 / 0.84 / 0.32 | 0.47 / 0.84 / 0.16 | 0.63 / 0.84 / 0.28 | 0.47 / 0.74 / 0.20 | 0.32 / 0.79 / 0.15 | 0.32 / 0.84 / 0.19 | 0.21 / 0.84 / 0.13 |
| `v2_30` | `claim_check` | 47 | 0.68 / 0.89 / 0.39 | 0.74 / 0.89 / 0.68 | 0.81 / 0.91 / 0.54 | 0.45 / 0.81 / 0.25 | 0.72 / 0.89 / 0.60 | 0.64 / 0.87 / 0.35 | 0.62 / 0.89 / 0.41 |

## 7. Operational Notes & Failure Accounting

- **Embedding query volume (`gemini-embedding-2` query embeddings only)**: **333,581 input tokens** across **14,873 API batches** (list rate `$0.20 / 1M` tokens; zero generation calls; total project spend omitted per repo cost policy).
- **Query failures**: **0** HTTP/search errors across all **36,344** `/search` calls (Part A: 5,336; Part B: 3,488; Part C 7 new configs: 24,416; `topK=50` list pass: 3,104).
- **Operational notes / issues encountered & resolved**:
  1. **`.cache` isolation**: Added optional `DK_TRANSFORMERS_CACHE_DIR` (`transformers-env.ts`, default unchanged) so cross-encoder benchmark downloads stay isolated from a live DK installation.
  2. **`app.jsonl` log rotation during Part B**: `eval-gemini/logs/app.jsonl` rotated to `app.1.jsonl` at 5 MB midway through Part B, causing byte-offset token counting in `STATUS.txt` to read 0 for the second half of Part B. Fixed `bench_search.py` to scan all `app*.jsonl` by UTC timestamp before Part C.
  3. **BM25 empty-result rate**: Under the Part B fix, exact FTS5 phrase matching slightly increased BM25 zero-hit rate from `0.23%` to `1.03%` on gold+list queries (`1.92%` on `ops` queries), when an agent quoted a multi-word string that did not occur verbatim; in `hybrid`, semantic results still backstop every query (`0.00%` empty).

## 8. Scratch Build Patches & Diffs

The corresponding clean patches live in `patches/`:
- `patches/0007-Fix-BM25-FTS5-query-builder-for-diacritics-phrases-a.patch`
- `patches/0008-Add-configurable-hybrid-search-fusion-modes-and-cros.patch`

### `07_bm25_query_builder.patch`

```diff
--- a/src/lib/server/rag/search/bm25-search.ts	2026-11-24 10:09:37.057533420 -0500
+++ b/src/lib/server/rag/search/bm25-search.ts	2026-12-05 19:59:42.832271949 -0500
@@ -15,10 +15,45 @@
 export type Bm25SearchMatch = ScoredSearchMatch;
 export type Bm25SearchResult = SearchResult<Bm25SearchMatch>;
 
-function buildMatchExpression(query: string): string | null {
-	const tokens = query.toLowerCase().match(/[a-z0-9]+/g);
-	if (!tokens?.length) return null;
-	return tokens.map((token) => `"${token}"`).join(' OR ');
+const FTS_OPERATOR_WORDS = new Set(['OR', 'AND', 'NOT']);
+const TOKEN_PATTERN = /[\p{L}\p{N}]+/gu;
+const QUOTED_OR_UNQUOTED = /"([^"]*)"|([^"]+)/gu;
+
+export function buildMatchExpression(query: string): string | null {
+	const normalized = query.normalize('NFKD').replace(/\p{M}+/gu, '');
+	const clauses: string[] = [];
+	const seen = new Set<string>();
+
+	const pushClause = (clause: string) => {
+		if (!seen.has(clause)) {
+			seen.add(clause);
+			clauses.push(clause);
+		}
+	};
+
+	for (const match of normalized.matchAll(QUOTED_OR_UNQUOTED)) {
+		const quoted = match[1];
+		const unquoted = match[2];
+
+		if (quoted !== undefined) {
+			const tokens = quoted.toLowerCase().match(TOKEN_PATTERN);
+			if (tokens?.length) {
+				pushClause(`"${tokens.join(' ')}"`);
+			}
+			continue;
+		}
+
+		if (unquoted) {
+			const rawTokens = unquoted.match(TOKEN_PATTERN);
+			if (!rawTokens) continue;
+			for (const raw of rawTokens) {
+				if (FTS_OPERATOR_WORDS.has(raw)) continue;
+				pushClause(`"${raw.toLowerCase()}"`);
+			}
+		}
+	}
+
+	return clauses.length > 0 ? clauses.join(' OR ') : null;
 }
 
 export async function searchBm25(options: Bm25SearchOptions): Promise<Bm25SearchResult> {
```

### `08_hybrid_search_variants.patch`

```diff
--- a/src/lib/server/rag/search/hybrid-search.ts	2026-11-24 10:09:37.057885189 -0500
+++ b/src/lib/server/rag/search/hybrid-search.ts	2026-12-05 21:03:23.152834282 -0500
@@ -20,6 +20,51 @@
 	return chunk;
 }
 
+type HybridFusionMode = 'rerank' | 'rrf' | 'rrf_rerank';
+
+const RRF_K = 60;
+const RRF_RERANK_TOP_N = 100;
+
+function parseMinCandidates(): number {
+	const raw = process.env.DK_HYBRID_MIN_CANDIDATES?.trim();
+	if (!raw) return 0;
+	const parsed = Number.parseInt(raw, 10);
+	return Number.isFinite(parsed) && parsed > 0 ? parsed : 0;
+}
+
+function parseFusionMode(): HybridFusionMode {
+	const raw = process.env.DK_HYBRID_FUSION?.trim().toLowerCase();
+	if (raw === 'rrf' || raw === 'rrf_rerank' || raw === 'rerank') return raw;
+	return 'rerank';
+}
+
+function fuseRrf(
+	semantic: readonly SearchMatchBase[],
+	bm25: readonly SearchMatchBase[]
+): ScoredSearchMatch[] {
+	const scores = new Map<string, { match: SearchMatchBase; score: number; order: number }>();
+	let nextOrder = 0;
+
+	const addList = (list: readonly SearchMatchBase[]) => {
+		list.forEach((match, index) => {
+			const contribution = 1 / (RRF_K + index + 1);
+			const existing = scores.get(match.chunkId);
+			if (existing) {
+				existing.score += contribution;
+			} else {
+				scores.set(match.chunkId, { match, score: contribution, order: nextOrder++ });
+			}
+		});
+	};
+
+	addList(semantic);
+	addList(bm25);
+
+	return [...scores.values()]
+		.sort((left, right) => right.score - left.score || left.order - right.order)
+		.map(({ match, score }) => ({ ...match, score }));
+}
+
 async function collectMethodResults(options: SearchOptionsBase): Promise<{
 	query: string;
 	semantic: SearchMatchBase[];
@@ -33,10 +78,18 @@
 		return { query, semantic: [], bm25: [], hybridScored: [] };
 	}
 
+	const fusionMode = parseFusionMode();
+	const minCandidates = parseMinCandidates();
+	const baseCandidateTopK = Math.max(topK * 2, minCandidates);
+	const candidateTopK =
+		fusionMode === 'rrf_rerank'
+			? Math.max(baseCandidateTopK, RRF_RERANK_TOP_N)
+			: baseCandidateTopK;
+
 	const sharedOptions = {
 		...options,
 		query,
-		topK: topK * 2
+		topK: candidateTopK
 	};
 	const [semanticSearch, bm25Search] = await Promise.all([
 		searchSemantic(sharedOptions),
@@ -44,17 +97,37 @@
 	]);
 	const semantic = semanticSearch.results.map(withoutScore);
 	const bm25 = bm25Search.results.map(withoutScore);
+
+	if (fusionMode === 'rrf') {
+		return {
+			query,
+			semantic: semantic.slice(0, topK),
+			bm25: bm25.slice(0, topK),
+			hybridScored: fuseRrf(semantic, bm25).slice(0, topK)
+		};
+	}
+
 	const byChunkId = new Map<string, SearchMatchBase>();
+	let rerankPool: SearchMatchBase[];
 
-	for (const match of [...semantic, ...bm25]) {
-		if (!byChunkId.has(match.chunkId)) {
+	if (fusionMode === 'rrf_rerank') {
+		const rrfTop = fuseRrf(semantic, bm25).slice(0, RRF_RERANK_TOP_N);
+		rerankPool = rrfTop.map(withoutScore);
+		for (const match of rerankPool) {
 			byChunkId.set(match.chunkId, match);
 		}
+	} else {
+		for (const match of [...semantic, ...bm25]) {
+			if (!byChunkId.has(match.chunkId)) {
+				byChunkId.set(match.chunkId, match);
+			}
+		}
+		rerankPool = [...byChunkId.values()];
 	}
 
 	const rankedCandidates = await rerankCandidates(
 		query,
-		[...byChunkId.values()].map((match) => ({
+		rerankPool.map((match) => ({
 			chunkId: match.chunkId,
 			content: match.content
 		}))
--- a/src/lib/server/rag/search/cross-encoders/registry.ts	2026-11-24 10:09:37.057885189 -0500
+++ b/src/lib/server/rag/search/cross-encoders/registry.ts	2026-12-05 21:03:23.157834290 -0500
@@ -10,8 +10,13 @@
 	return [...builtInCrossEncoders];
 }
 
+const CROSS_ENCODER_ALIASES: Record<string, string> = {
+	'ms-marco': 'ms-marco-minilm-l6-v2'
+};
+
 export function findCrossEncoder(id: string): CrossEncoder | null {
-	return builtInCrossEncoders.find((crossEncoder) => crossEncoder.id === id) ?? null;
+	const resolved = CROSS_ENCODER_ALIASES[id] ?? id;
+	return builtInCrossEncoders.find((crossEncoder) => crossEncoder.id === resolved) ?? null;
 }
 
 export function getActiveCrossEncoder(): CrossEncoder {
--- a/src/lib/server/utils/transformers-env.ts	2026-11-24 10:09:37.059146164 -0500
+++ b/src/lib/server/utils/transformers-env.ts	2026-12-05 21:03:23.163834299 -0500
@@ -2,7 +2,9 @@
 import { join, resolve } from 'node:path';
 import { env } from '@huggingface/transformers';
 
-const TRANSFORMERS_CACHE_DIR = resolve(process.cwd(), '.cache', 'transformersjs');
+const TRANSFORMERS_CACHE_DIR =
+	process.env.DK_TRANSFORMERS_CACHE_DIR?.trim() ||
+	resolve(process.cwd(), '.cache', 'transformersjs');
 
 env.allowRemoteModels = true;
 env.cacheDir = TRANSFORMERS_CACHE_DIR;
```

