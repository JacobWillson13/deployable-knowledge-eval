# Round 1 Evaluation Report (Baseline v1 Suite)

**Date:** 2026-12-02  
**Corpus:** about 520 publicly available academic research papers (not redistributed), evaluated across three nested library sizes (`core10`, `t100`, `full`)  
**Scope:** `729` runs (`728` graded items; `252` retrieval records) across five arms (`A1` to `A5`) on the 45-question v1 set (`tools_off`, `rag_top_k=5`) plus 18 hard questions in agent mode (`tools_on`, `full` tier). Costs are per-answer list-price estimates in USD.

## 1. Overall Answer Quality (`mode × tier × arm`)

| Mode | Tier | Arm | N (Std) | Key-Fact Recall | % Correct | % Partial | % Incorrect | False-Premise Corr. | Unanswerable Abst. | Unsupported Claims/Ans | Citation Acc. |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tools_off` | `core10` | `A1` | 39 | 79.3% | 59.0% | 35.9% | 5.1% | 100.0% | 100.0% | 0.00 | 91.7% |
| `tools_off` | `core10` | `A2` | 39 | 80.1% | 61.5% | 30.8% | 7.7% | 100.0% | 100.0% | 0.00 | 97.2% |
| `tools_off` | `core10` | `A3` | 39 | 85.5% | 76.9% | 17.9% | 5.1% | 100.0% | 100.0% | 0.00 | 100.0% |
| `tools_off` | `core10` | `A4` | 39 | 83.8% | 66.7% | 30.8% | 2.6% | 100.0% | 100.0% | 0.00 | 100.0% |
| `tools_off` | `core10` | `A5` | 39 | 83.8% | 66.7% | 30.8% | 2.6% | 100.0% | 100.0% | 0.00 | 100.0% |
| `tools_off` | `full` | `A1` | 39 | 71.0% | 48.7% | 43.6% | 7.7% | 100.0% | 100.0% | 0.00 | 91.7% |
| `tools_off` | `full` | `A2` | 39 | 78.1% | 56.4% | 41.0% | 2.6% | 100.0% | 100.0% | 0.00 | 83.3% |
| `tools_off` | `full` | `A3` | 39 | 78.1% | 61.5% | 33.3% | 5.1% | 100.0% | 100.0% | 0.00 | 94.4% |
| `tools_off` | `full` | `A4` | 39 | 82.0% | 66.7% | 30.8% | 2.6% | 100.0% | 100.0% | 0.00 | 94.4% |
| `tools_off` | `full` | `A5` | 39 | 81.1% | 66.7% | 30.8% | 2.6% | 100.0% | 100.0% | 0.00 | 94.4% |
| `tools_off` | `t100` | `A1` | 39 | 75.9% | 53.8% | 43.6% | 2.6% | 100.0% | 100.0% | 0.00 | 94.4% |
| `tools_off` | `t100` | `A2` | 39 | 82.0% | 61.5% | 35.9% | 2.6% | 100.0% | 100.0% | 0.00 | 86.1% |
| `tools_off` | `t100` | `A3` | 39 | 79.6% | 64.1% | 33.3% | 2.6% | 100.0% | 100.0% | 0.00 | 100.0% |
| `tools_off` | `t100` | `A4` | 39 | 84.5% | 66.7% | 33.3% | 0.0% | 100.0% | 100.0% | 0.00 | 100.0% |
| `tools_off` | `t100` | `A5` | 39 | 85.0% | 69.2% | 30.8% | 0.0% | 100.0% | 100.0% | 0.00 | 100.0% |
| `tools_on` | `full` | `A1` | 11 | 30.3% | 18.2% | 18.2% | 63.6% | 50.0% | 0.0% | 0.09 | 33.3% |
| `tools_on` | `full` | `A4` | 12 | 100.0% | 100.0% | 0.0% | 0.0% | 100.0% | 100.0% | 0.00 | 100.0% |
| `tools_on` | `full` | `A5` | 12 | 97.2% | 91.7% | 8.3% | 0.0% | 100.0% | 100.0% | 0.17 | 100.0% |

## 2. Enumeration, Count & Global Summary (`q40 to q45`)

| Mode | Tier | Arm | N (Enum) | Enum Precision | Enum Recall | `must_not` Hits | N (Count) | Count Exact | Count Abs Error | `q45` Theme Cov. |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tools_off` | `core10` | `A1` | 3 | 35.9% | 66.7% | 0 | 2 | 0.0% | 10.50 | 22.2% |
| `tools_off` | `core10` | `A2` | 3 | 11.1% | 33.3% | 0 | 2 | 0.0% | 5.00 | 44.4% |
| `tools_off` | `core10` | `A3` | 3 | 100.0% | 100.0% | 0 | 2 | 100.0% | 0.00 | 22.2% |
| `tools_off` | `core10` | `A4` | 3 | 100.0% | 100.0% | 0 | 2 | 100.0% | 0.00 | 44.4% |
| `tools_off` | `core10` | `A5` | 3 | 100.0% | 100.0% | 0 | 2 | 100.0% | 0.00 | 44.4% |
| `tools_off` | `full` | `A1` | 3 | 60.7% | 41.7% | 0 | 2 | 0.0% | 5.50 | 23.1% |
| `tools_off` | `full` | `A2` | 3 | 50.0% | 33.3% | 0 | 2 | 0.0% | 9.00 | 30.8% |
| `tools_off` | `full` | `A3` | 3 | 91.7% | 44.4% | 0 | 2 | 0.0% | 8.50 | 23.1% |
| `tools_off` | `full` | `A4` | 3 | 100.0% | 43.5% | 0 | 2 | 0.0% | 9.00 | 23.1% |
| `tools_off` | `full` | `A5` | 3 | 100.0% | 54.6% | 0 | 2 | 0.0% | 9.00 | 15.4% |
| `tools_off` | `t100` | `A1` | 3 | 37.0% | 53.3% | 0 | 2 | 0.0% | 8.00 | 15.4% |
| `tools_off` | `t100` | `A2` | 3 | 3.0% | 33.3% | 0 | 2 | 0.0% | 8.50 | 30.8% |
| `tools_off` | `t100` | `A3` | 3 | 100.0% | 86.7% | 0 | 2 | 50.0% | 2.50 | 23.1% |
| `tools_off` | `t100` | `A4` | 3 | 100.0% | 80.0% | 0 | 2 | 50.0% | 2.00 | 30.8% |
| `tools_off` | `t100` | `A5` | 3 | 100.0% | 80.0% | 0 | 2 | 50.0% | 2.00 | 30.8% |
| `tools_on` | `full` | `A1` | 3 | 58.3% | 39.8% | 0 | 2 | 50.0% | 4.50 | 0.0% |
| `tools_on` | `full` | `A4` | 3 | 87.3% | 100.0% | 0 | 2 | 100.0% | 0.00 | 100.0% |
| `tools_on` | `full` | `A5` | 3 | 89.7% | 100.0% | 0 | 2 | 100.0% | 0.00 | 100.0% |

## 3. Speed, Token Usage & Estimated Per-Answer Cost

| Mode | Tier | Arm | N | TTFT Med / p90 (s) | Total Med / p90 (s) | Mean In / Out / Think Tokens | Cost / Ans (USD) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `tools_off` | `core10` | `A1` | 45 | 16.77 / 62.97 | 21.51 / 69.26 | 1,806 / 225 / 1,239 | $0.0000 |
| `tools_off` | `core10` | `A2` | 45 | 13.80 / 44.29 | 19.49 / 49.89 | 1,811 / 236 / 1,220 | $0.0000 |
| `tools_off` | `core10` | `A3` | 45 | 26.55 / 42.84 | 30.61 / 51.58 | 1,817 / 344 / 1,958 | $0.0533 |
| `tools_off` | `core10` | `A4` | 45 | 19.52 / 39.57 | 23.03 / 45.46 | 1,822 / 354 / 1,825 | $0.0509 |
| `tools_off` | `core10` | `A5` | 45 | 17.04 / 32.76 | 19.56 / 36.44 | 1,825 / 335 / 1,984 | $0.0403 |
| `tools_off` | `full` | `A1` | 45 | 17.52 / 54.79 | 22.72 / 62.65 | 1,784 / 245 / 1,376 | $0.0000 |
| `tools_off` | `full` | `A2` | 45 | 15.87 / 59.40 | 20.93 / 65.56 | 1,796 / 244 / 1,085 | $0.0000 |
| `tools_off` | `full` | `A3` | 45 | 23.55 / 41.77 | 25.88 / 50.78 | 1,795 / 379 / 2,203 | $0.0588 |
| `tools_off` | `full` | `A4` | 45 | 20.48 / 42.51 | 23.66 / 49.64 | 1,808 / 386 / 2,023 | $0.0554 |
| `tools_off` | `full` | `A5` | 45 | 19.23 / 37.71 | 21.49 / 45.73 | 1,811 / 382 / 2,223 | $0.0445 |
| `tools_off` | `t100` | `A1` | 45 | 16.10 / 79.51 | 22.10 / 86.18 | 1,807 / 266 / 1,331 | $0.0000 |
| `tools_off` | `t100` | `A2` | 45 | 16.16 / 63.02 | 20.35 / 83.29 | 1,834 / 266 / 1,234 | $0.0000 |
| `tools_off` | `t100` | `A3` | 45 | 24.76 / 58.83 | 27.96 / 68.66 | 1,818 / 391 / 2,163 | $0.0584 |
| `tools_off` | `t100` | `A4` | 45 | 22.28 / 40.67 | 25.33 / 47.05 | 1,845 / 371 / 2,012 | $0.0551 |
| `tools_off` | `t100` | `A5` | 45 | 21.73 / 37.48 | 24.55 / 41.38 | 1,848 / 362 / 2,208 | $0.0441 |
| `tools_on` | `full` | `A1` | 18 | 16.11 / 70.42 | 74.49 / 303.97 | 29,723 / 5,635 / 620 | $0.0000 |
| `tools_on` | `full` | `A4` | 18 | 113.09 / 303.67 | 118.90 / 327.34 | 393,514 / 2,367 / 9,497 | $1.8113 |
| `tools_on` | `full` | `A5` | 18 | 98.31 / 347.03 | 106.87 / 373.99 | 524,409 / 2,776 / 14,584 | $1.8336 |

## 4. Paired Contrasts (Bootstrap 95% CI, `2,000` resamples, `seed=42`)

| Mode | Tier | Contrast (`B - A`) | Paired N | Δ Key-Fact Recall `[95% CI]` | Δ % Correct `[95% CI]` |
| --- | --- | --- | ---: | ---: | ---: |
| `tools_off` | `core10` | embedder_gemma (A2 - A1) | 39 | 0.9% [-6.8%, 7.3%] | 2.6% [-7.7%, 12.8%] |
| `tools_off` | `core10` | embedder_carbon (A4 - A3) | 39 | -1.7% [-7.7%, 4.3%] | -10.3% [-25.6%, 2.6%] |
| `tools_off` | `core10` | generator_nomic (A3 - A1) | 39 | 6.2% [2.4%, 10.7%] | 17.9% [7.7%, 30.8%] |
| `tools_off` | `core10` | generator_gemini_emb (A4 - A2) | 39 | 3.6% [0.6%, 7.3%] | 5.1% [0.0%, 12.8%] |
| `tools_off` | `core10` | all_local_vs_all_vertex (A4 - A1) | 39 | 4.5% [-1.7%, 10.7%] | 7.7% [-5.1%, 20.5%] |
| `tools_off` | `core10` | carbon_vs_neon (A5 - A4) | 39 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |
| `tools_off` | `full` | embedder_gemma (A2 - A1) | 39 | 7.1% [-1.3%, 16.8%] | 7.7% [-5.1%, 23.1%] |
| `tools_off` | `full` | embedder_carbon (A4 - A3) | 39 | 3.9% [-4.1%, 12.4%] | 5.1% [-10.3%, 17.9%] |
| `tools_off` | `full` | generator_nomic (A3 - A1) | 39 | 7.0% [1.3%, 14.1%] | 12.8% [0.0%, 25.6%] |
| `tools_off` | `full` | generator_gemini_emb (A4 - A2) | 39 | 3.9% [0.9%, 8.1%] | 10.3% [2.6%, 20.5%] |
| `tools_off` | `full` | all_local_vs_all_vertex (A4 - A1) | 39 | 10.9% [1.7%, 21.0%] | 17.9% [2.6%, 33.3%] |
| `tools_off` | `full` | carbon_vs_neon (A5 - A4) | 39 | -0.9% [-2.6%, 0.0%] | 0.0% [0.0%, 0.0%] |
| `tools_off` | `t100` | embedder_gemma (A2 - A1) | 39 | 6.0% [-1.3%, 14.0%] | 7.7% [-5.1%, 20.5%] |
| `tools_off` | `t100` | embedder_carbon (A4 - A3) | 39 | 5.0% [-2.1%, 12.7%] | 2.6% [-10.3%, 15.4%] |
| `tools_off` | `t100` | generator_nomic (A3 - A1) | 39 | 3.6% [-0.0%, 7.7%] | 10.3% [2.6%, 20.5%] |
| `tools_off` | `t100` | generator_gemini_emb (A4 - A2) | 39 | 2.6% [-0.9%, 6.0%] | 5.1% [-5.1%, 15.4%] |
| `tools_off` | `t100` | all_local_vs_all_vertex (A4 - A1) | 39 | 8.6% [1.3%, 16.5%] | 12.8% [-2.6%, 28.2%] |
| `tools_off` | `t100` | carbon_vs_neon (A5 - A4) | 39 | 0.4% [-2.6%, 3.9%] | 2.6% [0.0%, 7.7%] |
| `tools_on` | `full` | all_local_vs_all_vertex (A4 - A1) | 11 | 69.7% [45.5%, 90.9%] | 81.8% [54.5%, 100.0%] |
| `tools_on` | `full` | carbon_vs_neon (A5 - A4) | 12 | -2.8% [-8.3%, 0.0%] | -8.3% [-25.0%, 0.0%] |

## 5. Retrieval Metrics Across Tiers (`core10 → t100 → full`)

| Instance | Method | Tier | N (Chunk) | Chunk Hit@1 | Chunk Hit@5 | Chunk Hit@10 | MRR | Doc Hit@5 | Distractor Intrusion | Enum Recall@20 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemini` | `bm25` | `core10` | 37 | 27.0% | 67.6% | 83.8% | 0.448 | 100.0% | 0.0% | 100.0% |
| `gemini` | `bm25` | `t100` | 37 | 21.6% | 64.9% | 70.3% | 0.384 | 97.3% | 29.7% | 97.5% |
| `gemini` | `bm25` | `full` | 37 | 18.9% | 62.2% | 64.9% | 0.349 | 94.6% | 27.0% | 66.6% |
| `gemini` | `hybrid` | `core10` | 37 | 37.8% | 73.0% | 91.9% | 0.551 | 100.0% | 0.0% | 100.0% |
| `gemini` | `hybrid` | `t100` | 37 | 32.4% | 73.0% | 83.8% | 0.519 | 97.3% | 18.9% | 97.5% |
| `gemini` | `hybrid` | `full` | 37 | 27.0% | 67.6% | 75.7% | 0.459 | 94.6% | 27.0% | 75.4% |
| `gemini` | `semantic` | `core10` | 37 | 24.3% | 83.8% | 94.6% | 0.479 | 100.0% | 0.0% | 100.0% |
| `gemini` | `semantic` | `t100` | 37 | 24.3% | 78.4% | 94.6% | 0.455 | 97.3% | 10.8% | 97.5% |
| `gemini` | `semantic` | `full` | 37 | 24.3% | 78.4% | 86.5% | 0.446 | 94.6% | 10.8% | 69.8% |
| `nomic` | `bm25` | `core10` | 37 | 27.0% | 67.6% | 83.8% | 0.448 | 100.0% | 0.0% | 100.0% |
| `nomic` | `bm25` | `t100` | 37 | 21.6% | 64.9% | 70.3% | 0.384 | 97.3% | 29.7% | 97.5% |
| `nomic` | `bm25` | `full` | 37 | 18.9% | 62.2% | 64.9% | 0.348 | 94.6% | 27.0% | 61.6% |
| `nomic` | `hybrid` | `core10` | 37 | 32.4% | 75.7% | 83.8% | 0.503 | 100.0% | 0.0% | 100.0% |
| `nomic` | `hybrid` | `t100` | 37 | 32.4% | 78.4% | 83.8% | 0.507 | 100.0% | 21.6% | 96.0% |
| `nomic` | `hybrid` | `full` | 37 | 35.1% | 67.6% | 78.4% | 0.490 | 94.6% | 21.6% | 75.5% |
| `nomic` | `semantic` | `core10` | 37 | 21.6% | 59.5% | 83.8% | 0.413 | 100.0% | 0.0% | 100.0% |
| `nomic` | `semantic` | `t100` | 37 | 18.9% | 56.8% | 70.3% | 0.359 | 94.6% | 37.8% | 100.0% |
| `nomic` | `semantic` | `full` | 37 | 18.9% | 51.3% | 70.3% | 0.348 | 89.2% | 32.4% | 72.2% |

## 6. Breakdown by Question Group (`full` Tier Summary)

| Mode | Tier | Arm | Group | N | Key-Fact Recall | % Correct | Enum Recall | Total Med (s) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `tools_off` | `full` | `A1` | `multi_doc` | 5 | 23.3% | 0.0% | N/A | 29.95 |
| `tools_off` | `full` | `A1` | `rag_hostile` | 6 | N/A | N/A | 41.7% | 56.23 |
| `tools_off` | `full` | `A1` | `rag_native` | 27 | 73.6% | 48.1% | N/A | 20.54 |
| `tools_off` | `full` | `A1` | `robustness` | 7 | 95.2% | 85.7% | N/A | 20.83 |
| `tools_off` | `full` | `A2` | `multi_doc` | 5 | 23.3% | 0.0% | N/A | 33.38 |
| `tools_off` | `full` | `A2` | `rag_hostile` | 6 | N/A | N/A | 33.3% | 85.80 |
| `tools_off` | `full` | `A2` | `rag_native` | 27 | 83.8% | 59.3% | N/A | 17.18 |
| `tools_off` | `full` | `A2` | `robustness` | 7 | 95.2% | 85.7% | N/A | 19.47 |
| `tools_off` | `full` | `A3` | `multi_doc` | 5 | 28.3% | 0.0% | N/A | 31.43 |
| `tools_off` | `full` | `A3` | `rag_hostile` | 6 | N/A | N/A | 44.4% | 44.66 |
| `tools_off` | `full` | `A3` | `rag_native` | 27 | 82.8% | 66.7% | N/A | 19.64 |
| `tools_off` | `full` | `A3` | `robustness` | 7 | 95.2% | 85.7% | N/A | 25.88 |
| `tools_off` | `full` | `A4` | `multi_doc` | 5 | 23.3% | 0.0% | N/A | 34.23 |
| `tools_off` | `full` | `A4` | `rag_hostile` | 6 | N/A | N/A | 43.5% | 49.33 |
| `tools_off` | `full` | `A4` | `rag_native` | 27 | 89.4% | 74.1% | N/A | 20.49 |
| `tools_off` | `full` | `A4` | `robustness` | 7 | 95.2% | 85.7% | N/A | 25.38 |
| `tools_off` | `full` | `A5` | `multi_doc` | 5 | 16.7% | 0.0% | N/A | 29.10 |
| `tools_off` | `full` | `A5` | `rag_hostile` | 6 | N/A | N/A | 54.6% | 36.17 |
| `tools_off` | `full` | `A5` | `rag_native` | 27 | 89.4% | 74.1% | N/A | 17.93 |
| `tools_off` | `full` | `A5` | `robustness` | 7 | 95.2% | 85.7% | N/A | 21.49 |
| `tools_on` | `full` | `A1` | `multi_doc` | 5 | 26.7% | 0.0% | N/A | 56.03 |
| `tools_on` | `full` | `A1` | `rag_hostile` | 6 | N/A | N/A | 39.8% | 140.66 |
| `tools_on` | `full` | `A1` | `robustness` | 7 | 33.3% | 33.3% | N/A | 276.02 |
| `tools_on` | `full` | `A4` | `multi_doc` | 5 | 100.0% | 100.0% | N/A | 113.28 |
| `tools_on` | `full` | `A4` | `rag_hostile` | 6 | N/A | N/A | 100.0% | 289.29 |
| `tools_on` | `full` | `A4` | `robustness` | 7 | 100.0% | 100.0% | N/A | 79.93 |
| `tools_on` | `full` | `A5` | `multi_doc` | 5 | 100.0% | 100.0% | N/A | 105.39 |
| `tools_on` | `full` | `A5` | `rag_hostile` | 6 | N/A | N/A | 100.0% | 330.89 |
| `tools_on` | `full` | `A5` | `robustness` | 7 | 95.2% | 85.7% | N/A | 83.02 |

## 7. System Memory Log (`free -g` around Gemma Blocks)

| Timestamp (UTC) | Event | Instance | Used GiB | Free GiB | Buff/Cache GiB | Available GiB |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `2026-12-02T14:08:38Z` | `before_gemma_block` | `nomic` | 10 | 77 | 35 | 111 |
| `2026-12-02T16:16:54Z` | `after_gemma_block_before_restart` | `nomic` | 33 | 50 | 38 | 87 |
| `2026-12-02T16:16:56Z` | `after_gemma_block_restarted` | `nomic` | 9 | 75 | 38 | 112 |
| `2026-12-02T16:16:56Z` | `before_gemma_block` | `gemini` | 9 | 75 | 38 | 112 |
| `2026-12-02T17:31:31Z` | `after_gemma_block_before_restart` | `gemini` | 33 | 51 | 38 | 88 |
| `2026-12-02T17:31:33Z` | `after_gemma_block_restarted` | `gemini` | 8 | 76 | 38 | 113 |
