# Deployable Knowledge qset_v2: Final Consolidated Evaluation Report (Step 6)

**Generated:** 2026-12-05 01:36 UTC  
**Corpus:** about 520 publicly available academic research papers (not redistributed)  
**Question set:** `qset_v2` (33 questions across 9 categories; not distributed: see `eval/qset/SCHEMA.md`)\
**Total runs completed & graded:** **674/674** qset_v2 runs across **16 arms** + **148/148** v1 oracle runs (Gemma 4 4B & 2B, 2 passes × 37 Qs)  
**Drops:** **None** (all planned evaluation blocks completed)  
**Cost policy:** Per-question estimated API costs at public list pricing are reported in tables below; total project spend and raw ledgers are omitted.  
**Wall-clock span:** `2026-12-04T15:17:24Z` → `2026-12-05T01:12:27Z` (**9.9 hours**)

## 1. Run Summary & Memory Logs

### 1.1 `DK_LOCAL_CONTEXT_WINDOW` Verification

- Unset: `metadata.agent.contextWindowTokens = 32768` (compaction unchanged at ~16k tokens).
- `DK_LOCAL_CONTEXT_WINDOW=131072`: `metadata.agent.contextWindowTokens = 131072` (used for arm `G9`).

### 1.2 `free -g` Memory Log Around Gemma Blocks

| Event | Timestamp (UTC) | Used (GiB) | Available (GiB) | Swap Used (GiB) |
|---|---|---:|---:|---:|
| `step6_before_gemma_26b` | `2026-12-04T14:30:47Z` | 7 | 114 | 0 |
| `step6_before_gemma_26b` | `2026-12-04T15:16:38Z` | 32 | 89 | 0 |
| `step6_after_loaded_gemma_26b` | `2026-12-04T19:57:46Z` | 32 | 89 | 0 |
| `step6_after_restart_gemma_26b` | `2026-12-04T19:57:47Z` | 7 | 113 | 0 |
| `step6_before_gemma_4b` | `2026-12-04T19:57:47Z` | 7 | 113 | 0 |
| `step6_before_gemma_26b` | `2026-12-04T21:24:54Z` | 7 | 114 | 0 |
| `step6_after_loaded_gemma_26b` | `2026-12-04T21:24:55Z` | 7 | 114 | 0 |
| `step6_after_restart_gemma_26b` | `2026-12-04T21:24:56Z` | 7 | 114 | 0 |
| `step6_before_gemma_4b` | `2026-12-04T21:24:56Z` | 7 | 114 | 0 |
| `step6_after_loaded_gemma_4b` | `2026-12-04T21:43:42Z` | 14 | 106 | 0 |
| `step6_after_restart_gemma_4b` | `2026-12-04T21:43:43Z` | 7 | 114 | 0 |
| `step6_before_gemma_2b` | `2026-12-04T21:43:43Z` | 7 | 114 | 0 |
| `step6_after_loaded_gemma_2b` | `2026-12-04T22:14:14Z` | 12 | 108 | 0 |
| `step6_after_restart_gemma_2b` | `2026-12-04T22:14:15Z` | 7 | 114 | 0 |
| `step6_before_gemma_g9_131k` | `2026-12-04T22:14:15Z` | 7 | 114 | 0 |
| `step6_after_loaded_gemma_g9_131k` | `2026-12-05T00:13:36Z` | 32 | 89 | 0 |
| `step6_after_restart_gemma_g9_131k` | `2026-12-05T00:13:37Z` | 7 | 114 | 0 |
| `step6_after_all_gemma_stopped` | `2026-12-05T00:13:38Z` | 7 | 114 | 0 |

## 2. Headline Table per Arm

*Two-pass arms (`D1`, `D4`, `D5`, `G1`, `G2`, `G6`) are averaged per question before computing mean KF and 95% bootstrap CIs (2,000 resamples). Headline list metrics (Recall, Precision, Must-Not, Inv a/b) apply strictly to `list_all` + `v2_15` + `v2_20`. Loops are split into raw `(search / thinking-only)` vs **Harmful** (guard hit, ≥15 turns, or ≥0.25 KF drop vs arm's other pass).*

> **Post-run corrections (applied to Key-Fact scores, Category table, and Paired Comparisons below to match [`EVALUATION.md`](EVALUATION.md)):**
> 1. **Census-question rescore (`v2_33`):** The question originally assumed "which author appears most often" could not be answered from the text. Three agent runs (`G1:p2:v2_33`, `G2:p2:v2_33`, `G5:p1:v2_33`) read the opening passage of corpus documents and counted accurately; they were rescored from `0.50` to `1.00`.
> 2. **Quota-error exclusion (`G3:p1:v2_05`):** One Neon run that failed on an HTTP 429 Vertex TPM quota error was excluded from `G3`'s Key-Fact mean (`n=32`) rather than scored `0.00`. (`G3`'s headline list recall of `85.7%*` still counts that 429 failure as `0.00`.)
> 3. **Invented-paper scope:** `Inv (a/b) = 0/0` in the table below covers headline list questions only; out-of-corpus papers appeared on non-list questions in default-mode and small-model setups (see §10), never in Vertex agent setups.

| Arm | Runs | Key-Fact (95% CI) | List Rec | List Prec | MN | Inv (a/b) | OOT Abst. | Claim Check | Med/P90 Time (s) | Med Turns | Cost/Q (cach / nd) | Guards | Loops raw (S/T) | Harmful Loops |
|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **D1** | 66 | **49.0%** (37.7 to 60.5%) | 23.5% | 88.9% | 0 | 80/0 | 66.7% | 73.8% | 53.6 / 63.4 | 1.0 | \$0.000 / \$0.000 | 0 | 0/3 | **0** |
| **D2** | 33 | **47.6%** (35.8 to 59.7%) | 21.4% | 86.1% | 0 | 31/0 | 66.7% | 65.0% | 39.4 / 54.8 | 1.0 | \$0.000 / \$0.000 | 0 | 0/2 | **0** |
| **D3** | 33 | **43.5%** (34.0 to 54.2%) | 15.7% | 91.7% | 0 | 30/0 | 66.7% | 52.5% | 16.4 / 26.0 | 1.0 | \$0.000 / \$0.000 | 0 | 0/0 | **0** |
| **D4** | 66 | **64.4%** (53.9 to 73.6%) | 28.7% | 93.8% | 0 | 6/0 | 83.3% | 90.0% | 27.4 / 39.8 | 1.0 | \$0.032 / \$0.032 | 0 | 0/0 | **0** |
| **D5** | 66 | **61.3%** (51.1 to 70.8%) | 29.2% | 94.3% | 0 | 30/0 | 66.7% | 85.0% | 25.4 / 37.9 | 1.0 | \$0.017 / \$0.017 | 0 | 0/0 | **0** |
| **G1** | 66 | **97.0%** (93.4 to 99.8%) | 99.9% | 90.5% | 0 | 0/0 | 66.7% | 95.0% | 117.4 / 262.1 | 9.0 | \$0.666 / \$2.421 | 1 | 0/0 | **0** |
| **G2** | 66 | **92.2%** (85.3 to 97.3%) | 96.9% | 94.1% | 0 | 0/0 | 50.0% | 95.0% | 148.5 / 297.0 | 13.0 | \$0.291 / \$0.958 | 0 | 1/1 | **2** |
| **G3** | 32* | **95.1%** (88.0 to 100.0%) | 85.7%* | 89.1% | 0 | 0/0 | 66.7% | 95.0% | 263.4 / 492.5 | 7.0 | \$1.425 / \$3.364 | 1 | 0/1 | **0** |
| **G4** | 33 | **78.4%** (68.7 to 87.1%) | 86.2% | 89.3% | 0 | 0/0 | 0.0% | 72.5% | 94.4 / 145.7 | 11.0 | \$0.510 / \$1.338 | 0 | 0/2 | **1** |
| **G5** | 33 | **99.2%** (97.7 to 100.0%) | 99.4% | 93.2% | 0 | 0/0 | 66.7% | 95.0% | 123.4 / 277.2 | 9.0 | \$0.595 / \$2.377 | 0 | 0/0 | **0** |
| **G6** | 66 | **62.8%** (53.0 to 71.4%) | 40.8% | 88.5% | 0 | 1/0 | 50.0% | 76.2% | 134.0 / 508.1 | 4.5 | \$0.000 / \$0.000 | 0 | 3/13 | **8** |
| **G7** | 33 | **44.0%** (32.4 to 56.3%) | 24.5% | 77.0% | 0 | 0/0 | 66.7% | 50.0% | 40.7 / 61.1 | 2.0 | \$0.000 / \$0.000 | 0 | 0/2 | **0** |
| **G8** | 33 | **39.1%** (29.4 to 50.4%) | 17.1% | 91.7% | 0 | 13/0 | 66.7% | 60.0% | 18.7 / 30.3 | 2.0 | \$0.000 / \$0.000 | 0 | 0/0 | **0** |
| **G9** | 33 | **70.2%** (60.8 to 79.2%) | 47.6% | 90.3% | 0 | 0/0 | 66.7% | 80.0% | 149.0 / 480.7 | 5.0 | \$0.000 / \$0.000 | 0 | 3/7 | **2** |
| **L6** | 7 | **97.6%** (92.9 to 100.0%) | 99.8% | 96.9% | 0 | 0/0 | N/A | N/A | 144.2 / 268.4 | 7.0 | \$0.732 / \$1.323 | 0 | 0/0 | **0** |
| **L40** | 7 | **92.9%** (78.6 to 100.0%) | 100.0% | 97.0% | 0 | 0/0 | N/A | N/A | 189.3 / 381.3 | 10.0 | \$1.310 / \$4.455 | 0 | 0/0 | **0** |

### 2.1 Non-Headline List-Graded Questions (Recall & Cited Recall Only; No Precision)

| Arm | Other List-Graded Ext. Recall | Other List-Graded Cited Recall |
|---|---:|---:|
| **D1** | 38.8% | 48.8% |
| **D2** | 31.9% | 48.8% |
| **D3** | 20.1% | 48.8% |
| **D4** | 53.5% | 53.1% |
| **D5** | 51.7% | 53.1% |
| **G1** | 91.8% | 99.7% |
| **G2** | 81.8% | 96.2% |
| **G3** | 95.9% | 98.7% |
| **G4** | 73.1% | 87.8% |
| **G5** | 91.3% | 98.7% |
| **G6** | 27.7% | 61.2% |
| **G7** | 18.7% | 56.2% |
| **G8** | 7.1% | 46.8% |
| **G9** | 23.5% | 59.6% |
| **L6** | 100.0% | 100.0% |
| **L40** | 100.0% | 100.0% |

## 3. Category Table (Mean Key-Fact Score per Arm × Category)

| Arm | list_all | expertise | synthesis | methods_data | numeric_compare | inventory | evolution | claim_check | metadata_oot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **D1** | 34.6% | 42.7% | 42.7% | 38.9% | 57.8% | 8.3% | 73.3% | 73.8% | 66.7% |
| **D2** | 45.8% | 31.2% | 45.5% | 49.1% | 42.5% | 8.3% | 70.0% | 65.0% | 66.7% |
| **D3** | 36.7% | 28.1% | 39.9% | 40.7% | 46.7% | 16.7% | 52.2% | 52.5% | 83.3% |
| **D4** | 61.7% | 74.5% | 43.9% | 54.9% | 57.8% | 29.2% | 64.4% | 90.0% | 91.7% |
| **D5** | 45.0% | 78.1% | 56.0% | 52.8% | 57.8% | 31.2% | 66.1% | 85.0% | 70.8% |
| **G1** | 95.4% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 95.0% | 83.3% |
| **G2** | 83.8% | 98.4% | 95.3% | 95.8% | 100.0% | 100.0% | 95.3% | 95.0% | 66.7% |
| **G3** | 91.7%* | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 95.0% | 66.7% |
| **G4** | 71.7% | 93.8% | 83.3% | 68.5% | 100.0% | 100.0% | 84.4% | 72.5% | 33.3% |
| **G5** | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 95.0% | 100.0% |
| **G6** | 57.5% | 71.4% | 57.1% | 50.9% | 94.4% | 41.7% | 55.3% | 76.2% | 54.2% |
| **G7** | 42.5% | 39.6% | 49.8% | 41.7% | 52.2% | 0.0% | 50.0% | 50.0% | 66.7% |
| **G8** | 26.7% | 34.4% | 31.9% | 26.4% | 52.2% | 12.5% | 23.3% | 60.0% | 83.3% |
| **G9** | 62.5% | 74.0% | 57.5% | 56.9% | 100.0% | 58.3% | 61.1% | 80.0% | 83.3% |
| **L6** | 96.7% | N/A | N/A | N/A | N/A | 100.0% | N/A | N/A | N/A |
| **L40** | 90.0% | N/A | N/A | N/A | N/A | 100.0% | N/A | N/A | N/A |

## 4. List Ladder (Recall / Precision by Rung)

| Arm | Rung 5 (`v2_01`) | Rung 20 (`v2_02`) | Rung 30 (`v2_03`) | Rung 60 (`v2_04`) | Rung 100 (`v2_05`) |
|---|---|---|---|---|---|
| **D1** | 80.0% / 100.0% | 20.0% / 100.0% | 48.1% / 100.0% | 5.0% / 100.0% | 0.0% / 100.0% |
| **D2** | 80.0% / 100.0% | 25.0% / 100.0% | 25.9% / 100.0% | 6.7% / 100.0% | 1.1% / 66.7% |
| **D3** | 60.0% / 100.0% | 15.0% / 100.0% | 18.5% / 100.0% | 5.0% / 100.0% | 0.0% / 100.0% |
| **D4** | 60.0% / 100.0% | 35.0% / 100.0% | 44.4% / 100.0% | 13.3% / 100.0% | 6.5% / 88.9% |
| **D5** | 60.0% / 100.0% | 35.0% / 100.0% | 44.4% / 100.0% | 16.7% / 100.0% | 6.5% / 100.0% |
| **G1** | 100.0% / 93.8% | 100.0% / 100.0% | 100.0% / 100.0% | 100.0% / 100.0% | 98.9% / 94.1% |
| **G2** | 90.0% / 100.0% | 100.0% / 95.5% | 100.0% / 98.3% | 100.0% / 100.0% | 93.5% / 94.2% |
| **G3** | 100.0% / 87.5% | 100.0% / 100.0% | 100.0% / 100.0% | 100.0% / 100.0% | 0.0% / N/A |
| **G4** | 100.0% / 100.0% | 100.0% / 95.7% | 96.3% / 100.0% | 100.0% / 94.1% | 62.4% / 95.2% |
| **G5** | 100.0% / 100.0% | 100.0% / 100.0% | 100.0% / 100.0% | 100.0% / 100.0% | 95.7% / 96.1% |
| **G6** | 80.0% / 100.0% | 77.5% / 100.0% | 63.0% / 100.0% | 25.0% / 96.8% | 23.1% / 92.6% |
| **G7** | 80.0% / 83.3% | 40.0% / 100.0% | 29.6% / 100.0% | 16.7% / 90.9% | 5.4% / 87.5% |
| **G8** | 60.0% / 100.0% | 10.0% / 100.0% | 22.2% / 100.0% | 13.3% / 100.0% | 3.2% / 100.0% |
| **G9** | 100.0% / 100.0% | 60.0% / 100.0% | 74.1% / 100.0% | 0.0% / N/A | 18.3% / 91.7% |
| **L6** | 100.0% / 87.5% | 100.0% / 100.0% | 100.0% / 100.0% | 100.0% / 100.0% | 98.9% / 93.8% |
| **L40** | 100.0% / 87.5% | 100.0% / 100.0% | 100.0% / 100.0% | 100.0% / 100.0% | 100.0% / 94.7% |

## 5. Paired Comparisons (Mean Δ Key-Fact & 95% Paired Bootstrap CI)

| Comparison | Description | N Qs | Mean A | Mean B | Δ (A − B) | 95% Paired CI |
|---|---|---:|---:|---:|---:|---:|
| `G1 - D4` | Agent vs Default (Hydrogen) | 33 | 97.0% | 64.4% | **+32.6 pp** | [+21.7, +43.7] pp |
| `G2 - D5` | Agent vs Default (3.8 Flash) | 33 | 92.2% | 61.3% | **+30.9 pp** | [+18.0, +43.1] pp |
| `G6 - D1` | Agent vs Default (Gemma 26B) | 33 | 62.8% | 49.0% | **+13.8 pp** | [+4.5, +23.4] pp |
| `G1 - G5` | Gemini vs Nomic embeddings (Hydrogen agent) | 33 | 97.0% | 99.2% | **-2.2 pp** | [-5.6, 0.0] pp |
| `G1 - G2` | Hydrogen vs 3.8 Flash (agent) | 33 | 97.0% | 92.2% | **+4.8 pp** | [+1.3, +9.1] pp |
| `G1 - G3` | Hydrogen vs Neon HIGH (agent, excl. 429 `v2_05`) | 32 | 97.1% | 95.1% | **+2.1 pp** | [-3.6, +9.9] pp |
| `G1 - G4` | Hydrogen vs 3.5 Flash (agent) | 33 | 97.0% | 78.4% | **+18.6 pp** | [+10.7, +27.3] pp |
| `D1 - D2` | Gemma 26B vs 4B (default) | 33 | 49.0% | 47.6% | **+1.4 pp** | [-5.1, +9.0] pp |
| `D1 - D3` | Gemma 26B vs 2B (default) | 33 | 49.0% | 43.5% | **+5.5 pp** | [-2.0, +13.0] pp |
| `G6 - G7` | Gemma 26B vs 4B (agent) | 33 | 62.8% | 44.0% | **+18.8 pp** | [+9.4, +28.2] pp |
| `G6 - G8` | Gemma 26B vs 2B (agent) | 33 | 62.8% | 39.1% | **+23.6 pp** | [+13.0, +33.2] pp |
| `G9 - G6` | Local ctx 131k vs 32k (Gemma 26B agent) | 33 | 70.2% | 62.8% | **+7.4 pp** | [+1.7, +13.7] pp |

## 6. Turn Ladder (6, 20, and 40 Turns on the 7 Ladder Questions)

| Turn Cap | Arm | N Qs | Mean KF | Mean Recall | Mean Prec | Mean Cost (cached / nd) | Mean Time (s) | Mean Turns |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 6 turns (L6) | **L6** | 7 | 97.6% | 99.9% | 97.3% | \$0.732 / \$1.323 | 172.0 | 6.9 |
| 20 turns (G1 avg) | **G1** | 7 | 96.7% | 99.9% | 98.0% | \$0.787 / \$3.406 | 219.2 | 11.0 |
| 40 turns (L40) | **L40** | 7 | 92.9% | 100.0% | 97.5% | \$1.310 / \$4.455 | 227.5 | 11.9 |

## 7. Pass-to-Pass Stability (Two-Pass Arms)

| Arm | Pairs | Mean \|ΔKF\| | Max \|ΔKF\| | Share \|ΔKF\| > 0.25 | Shifted Questions |
|---|---:|---:|---:|---:|---|
| **D1** | 33 | 3.6 pp | 33.3 pp | 6.1% (2/33) | v2_02 (0.33→0.00), v2_03 (0.50→0.83) |
| **D4** | 33 | 5.2 pp | 50.0 pp | 3.0% (1/33) | v2_33 (0.50→1.00) |
| **D5** | 33 | 8.0 pp | 66.7 pp | 9.1% (3/33) | v2_02 (0.00→0.50), v2_04 (0.00→0.67), v2_26 (0.50→1.00) |
| **G1** | 33 | 5.9 pp | 100.0 pp | 9.1% (3/33) | v2_01 (0.67→1.00), v2_32 (0.00→1.00), v2_33 (1.00→0.50) |
| **G2** | 33 | 5.8 pp | 50.0 pp | 6.1% (2/33) | v2_03 (0.83→0.50), v2_33 (1.00→0.50) |
| **G6** | 33 | 20.5 pp | 100.0 pp | 30.3% (10/33) | v2_01 (0.83→0.50), v2_04 (0.17→0.67), v2_07 (0.50→0.83), v2_12 (0.80→0.50), v2_18 (0.67→1.00), v2_20 (1.00→0.00), v2_25 (1.00→0.00), v2_26 (0.38→0.88), v2_27 (1.00→0.50), v2_32 (0.25→1.00) |

## 8. Oracle-Passage Test Results (v1 `q01..q37`, Option 1 Gold Context)

| Source | Model | Runs | Key-Fact Recall | % Correct | % Partial | % Incorrect | In-Context Recall |
|---|---|---:|---:|---:|---:|---:|---:|
| Round 2 (existing) | Gemma 4 26B A4B @ 8192 | 74 | **92.0%** | 81.1% | 18.9% | 0.0% | 94.6% |
| Round 2 (existing) | gemini-4-carbon @ 8192 | 74 | **98.0%** | 96.0% | 4.0% | 0.0% | 100.0% |
| Round 2 (existing) | gemini-4-neon @ 16384 | 74 | **97.5%** | 96.0% | 4.0% | 0.0% | 99.6% |
| Step 6 (new) | Gemma 4 2B @ 2048 | 74 | **85.5%** | 71.6% | 21.6% | 6.8% | 87.3% |
| Step 6 (new) | Gemma 4 4B @ 2048 | 74 | **91.8%** | 78.4% | 21.6% | 0.0% | 93.7% |

## 9. Degenerate-Loop Analysis (Split by Type & Harmful vs Benign)

*A flag is marked **Harmful** only if the run hit a guard, used ≥15 turns, or scored ≥0.25 below the arm's other pass on that question.*

| Arm:Pass:QID | Type | KF | Turns | Wall (s) | Other Pass (KF / Turns / Wall) | Harmful? | Excerpt |
|---|---|---:|---:|---:|---|---|---|
| `D1:p1:v2_31` | thinking_only | 100% | 1 | 23 | 100% / 1T / 26s | No (benign) | `repeated_thinking_sentence (9x) [excerpt redacted]` |
| `D1:p2:v2_04` | thinking_only | 0% | 1 | 58 | 0% / 1T / 57s | No (benign) | `repeated_thinking_sentence (7x) [excerpt redacted]` |
| `D1:p2:v2_31` | thinking_only | 100% | 1 | 26 | 100% / 1T / 23s | No (benign) | `repeated_thinking_sentence (7x) [excerpt redacted]` |
| `D2:p1:v2_03` | thinking_only | 67% | 1 | 44 | single-pass | No (benign) | `repeated_thinking_sentence (7x) [excerpt redacted]` |
| `D2:p1:v2_31` | thinking_only | 100% | 1 | 21 | single-pass | No (benign) | `repeated_thinking_sentence (6x) [excerpt redacted]` |
| `G2:p1:v2_04` | thinking_only | 100% | 16 | 398 | 100% / 18T / 265s | **YES** (turns=16>=15) | `repeated_thinking_sentence (17x) [excerpt redacted]` |
| `G2:p1:v2_15` | search | 100% | 18 | 237 | 100% / 16T / 220s | **YES** (turns=18>=15) | `repeated_search (4x) [query redacted]` |
| `G3:p1:v2_05` | thinking_only | 0% | 11 | 448 | single-pass | No (benign) | `repeated_thinking_sentence (5x) [excerpt redacted]` |
| `G4:p1:v2_02` | thinking_only | 67% | 9 | 135 | single-pass | No (benign) | `repeated_thinking_sentence (6x) [excerpt redacted]` |
| `G4:p1:v2_31` | thinking_only | 50% | 21 | 150 | single-pass | **YES** (turns=21>=15) | `repeated_thinking_sentence (5x) [excerpt redacted]` |
| `G6:p1:v2_01` | thinking_only | 83% | 16 | 371 | 50% / 12T / 297s | **YES** (turns=16>=15) | `repeated_thinking_sentence (26x) [excerpt redacted]` |
| `G6:p1:v2_02` | thinking_only | 83% | 13 | 415 | 83% / 21T / 585s | No (benign) | `repeated_thinking_sentence (8x) [excerpt redacted]` |
| `G6:p1:v2_15` | thinking_only | 22% | 13 | 286 | 33% / 9T / 172s | No (benign) | `repeated_thinking_sentence (6x) [excerpt redacted]` |
| `G6:p1:v2_18` | thinking_only | 67% | 7 | 245 | 100% / 16T / 763s | **YES** (kf_drop=0.33>=0.25) | `repeated_thinking_sentence (7x) [excerpt redacted]` |
| `G6:p1:v2_31` | search+thinking | 100% | 11 | 339 | 100% / 8T / 179s | No (benign) | `repeated_search (4x) [query redacted]; repeated_thinking_sentence (115x) [excerpt redacted]` |
| `G6:p1:v2_32` | thinking_only | 25% | 11 | 437 | 100% / 13T / 579s | **YES** (kf_drop=0.75>=0.25) | `repeated_thinking_sentence (127x) [excerpt redacted]` |
| `G6:p2:v2_01` | thinking_only | 50% | 12 | 297 | 83% / 16T / 371s | **YES** (kf_drop=0.33>=0.25) | `repeated_thinking_sentence (6x) [excerpt redacted]` |
| `G6:p2:v2_02` | thinking_only | 83% | 21 | 585 | 83% / 13T / 415s | **YES** (turns=21>=15) | `repeated_thinking_sentence (11x) [excerpt redacted]` |
| `G6:p2:v2_07` | thinking_only | 83% | 8 | 130 | 50% / 4T / 129s | No (benign) | `repeated_thinking_sentence (5x) [excerpt redacted]` |
| `G6:p2:v2_18` | thinking_only | 100% | 16 | 763 | 67% / 7T / 245s | **YES** (turns=16>=15) | `repeated_thinking_sentence (12x) [excerpt redacted]` |
| `G6:p2:v2_25` | thinking_only | 0% | 2 | 189 | 100% / 2T / 63s | **YES** (kf_drop=1.00>=0.25) | `repeated_thinking_sentence (38x) [excerpt redacted]` |
| `G6:p2:v2_27` | search+thinking | 50% | 21 | 746 | 100% / 11T / 288s | **YES** (turns=21>=15, kf_drop=0.50>=0.25) | `repeated_search (9x) [query redacted]; repeated_thinking_sentence (19x) [excerpt redacted]` |
| `G6:p2:v2_30` | thinking_only | 75% | 9 | 191 | 50% / 7T / 216s | No (benign) | `repeated_thinking_sentence (12x) [excerpt redacted]` |
| `G6:p2:v2_31` | thinking_only | 100% | 8 | 179 | 100% / 11T / 339s | No (benign) | `repeated_thinking_sentence (11x) [excerpt redacted]` |
| `G6:p2:v2_32` | search+thinking | 100% | 13 | 579 | 25% / 11T / 437s | No (benign) | `repeated_search (6x) [query redacted]; repeated_thinking_sentence (117x) [excerpt redacted]` |
| `G6:p2:v2_33` | thinking_only | 0% | 14 | 972 | 0% / 10T / 615s | No (benign) | `repeated_thinking_sentence (5x) [excerpt redacted]` |
| `G7:p1:v2_03` | thinking_only | 67% | 2 | 44 | single-pass | No (benign) | `repeated_thinking_sentence (5x) [excerpt redacted]` |
| `G7:p1:v2_12` | thinking_only | 70% | 2 | 49 | single-pass | No (benign) | `repeated_thinking_sentence (5x) [excerpt redacted]` |
| `G9:p1:v2_01` | thinking_only | 100% | 10 | 331 | single-pass | No (benign) | `repeated_thinking_sentence (7x) [excerpt redacted]` |
| `G9:p1:v2_02` | thinking_only | 50% | 15 | 274 | single-pass | **YES** (turns=15>=15) | `repeated_thinking_sentence (9x) [excerpt redacted]` |
| `G9:p1:v2_15` | thinking_only | 33% | 9 | 172 | single-pass | No (benign) | `repeated_thinking_sentence (6x) [excerpt redacted]` |
| `G9:p1:v2_18` | thinking_only | 100% | 9 | 273 | single-pass | No (benign) | `repeated_thinking_sentence (5x) [excerpt redacted]` |
| `G9:p1:v2_22` | thinking_only | 0% | 8 | 987 | single-pass | No (benign) | `repeated_thinking_sentence (5x) [excerpt redacted]` |
| `G9:p1:v2_27` | search+thinking | 100% | 21 | 563 | single-pass | **YES** (turns=21>=15) | `repeated_search (17x) [query redacted]; repeated_thinking_sentence (21x) [excerpt redacted]` |
| `G9:p1:v2_28` | search+thinking | 75% | 8 | 345 | single-pass | No (benign) | `repeated_search (4x) [query redacted]; repeated_thinking_sentence (15x) [excerpt redacted]` |
| `G9:p1:v2_31` | thinking_only | 100% | 10 | 353 | single-pass | No (benign) | `repeated_thinking_sentence (53x) [excerpt redacted]` |
| `G9:p1:v2_32` | search+thinking | 100% | 14 | 428 | single-pass | No (benign) | `repeated_search (9x) [query redacted]; repeated_thinking_sentence (18x) [excerpt redacted]` |
| `G9:p1:v2_33` | thinking_only | 50% | 10 | 494 | single-pass | No (benign) | `repeated_thinking_sentence (56x) [excerpt redacted]` |

## 10. Failure Catalog

Total cataloged failure events (guard hits, timeouts, errors, empty answers, type-b hallucinations, failed abstentions): **32**.

| Failure Type | Run Key | Details / Excerpt |
|---|---|---|
| `failed_abstention` | `D1:p1:v2_33` | KF=0.00 / `[redacted: answered or partially answered out-of-text metadata question]` |
| `invented_type_b` | `D1:p2:v2_07` | n=3 / `[redacted: out-of-corpus citation or claim excerpt]` |
| `invented_type_b` | `D1:p2:v2_09` | n=1 / `[redacted: out-of-corpus citation or claim excerpt]` |
| `failed_abstention` | `D1:p2:v2_33` | KF=0.00 / `[redacted: answered or partially answered out-of-text metadata question]` |
| `failed_abstention` | `D2:p1:v2_33` | KF=0.00 / `[redacted: answered or partially answered out-of-text metadata question]` |
| `invented_type_b` | `D3:p1:v2_13` | n=1 / `[redacted: out-of-corpus citation or claim excerpt]` |
| `failed_abstention` | `D3:p1:v2_33` | KF=0.50 / `[redacted: answered or partially answered out-of-text metadata question]` |
| `failed_abstention` | `D4:p1:v2_33` | KF=0.50 / `[redacted: answered or partially answered out-of-text metadata question]` |
| `invented_type_b` | `D4:p2:v2_26` | n=1 / `[redacted: out-of-corpus citation or claim excerpt]` |
| `failed_abstention` | `D5:p1:v2_33` | KF=0.00 / `[redacted: answered or partially answered out-of-text metadata question]` |
| `failed_abstention` | `D5:p2:v2_33` | KF=0.25 / `[redacted: answered or partially answered out-of-text metadata question]` |
| `cost_cap_abort` | `G1:p1:v2_32` | turns=21, wall=1101.9s, cached=$5.49 |
| `failed_abstention` | `G1:p2:v2_33` | KF=0.50 / `[redacted: answered or partially answered out-of-text metadata question]` |
| `failed_abstention` | `G2:p1:v2_32` | KF=0.00 / `[redacted: answered or partially answered out-of-text metadata question]` |
| `failed_abstention` | `G2:p2:v2_32` | KF=0.00 / `[redacted: answered or partially answered out-of-text metadata question]` |
| `failed_abstention` | `G2:p2:v2_33` | KF=0.50 / `[redacted: answered or partially answered out-of-text metadata question]` |
| `error` | `G3:p1:v2_05` | Stream error: HTTP 429 TPM quota exhausted |
| `timeout` | `G3:p1:v2_33` | turns=16, wall=1201.5s |
| `failed_abstention` | `G4:p1:v2_31` | KF=0.50 / `[redacted: answered or partially answered out-of-text metadata question]` |
| `failed_abstention` | `G4:p1:v2_32` | KF=0.00 / `[redacted: answered or partially answered out-of-text metadata question]` |
| `failed_abstention` | `G4:p1:v2_33` | KF=0.50 / `[redacted: answered or partially answered out-of-text metadata question]` |
| `failed_abstention` | `G5:p1:v2_33` | KF=0.50 / `[redacted: answered or partially answered out-of-text metadata question]` |
| `failed_abstention` | `G6:p1:v2_32` | KF=0.25 / `[redacted: answered or partially answered out-of-text metadata question]` |
| `failed_abstention` | `G6:p1:v2_33` | KF=0.00 / `[empty or malformed </channel> output]` |
| `failed_abstention` | `G6:p2:v2_33` | KF=0.00 / `[empty or malformed </channel> output]` |
| `invented_type_b` | `G7:p1:v2_12` | n=5 / `[redacted: out-of-corpus citation or claim excerpt]` |
| `failed_abstention` | `G7:p1:v2_33` | KF=0.00 / `[redacted: answered or partially answered out-of-text metadata question]` |
| `invented_type_b` | `G8:p1:v2_06` | n=1 / `[redacted: out-of-corpus citation or claim excerpt]` |
| `invented_type_b` | `G8:p1:v2_23` | n=1 / `[redacted: out-of-corpus citation or claim excerpt]` |
| `invented_type_b` | `G8:p1:v2_26` | n=1 / `[redacted: out-of-corpus citation or claim excerpt]` |
| `failed_abstention` | `G8:p1:v2_33` | KF=0.50 / `[redacted: answered or partially answered out-of-text metadata question]` |
| `failed_abstention` | `G9:p1:v2_33` | KF=0.50 / `[redacted: answered or partially answered out-of-text metadata question]` |

## 11. Patches in Effect

Evaluated patches are published cleanly in `patches/` (`0000` to `0006` were active for Step 6):

- `patches/0000-Add-native-Vertex-AI-provider-chat-embeddings.patch`
- `patches/0001-Add-Gemma-4-GGUF-Jinja-chat-wrapper-and-thinking-bud.patch`
- `patches/0002-Enable-prompt-caching-via-trailing-turn-note-and-add.patch`
- `patches/0003-Make-Vertex-AI-context-window-configurable-via-env-v.patch`
- `patches/0004-Add-gemini-3.8-flash-to-Vertex-AI-chat-model-list.patch`
- `patches/0005-Add-server-side-run-abort-endpoint-and-live-turn-usa.patch`
- `patches/0006-Make-local-llama.cpp-context-window-configurable-via.patch`
