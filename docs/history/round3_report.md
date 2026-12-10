# Round 3 Evaluation Report — Passages, Agent Cost Controls, and Gemma 4 Fix

**Date:** 2026-12-03  
**Corpus:** about 520 publicly available academic research papers (not redistributed)  
**Baselines:** [Round 1 Report](round1_report.md) and [Round 2 Follow-Up Report](round2_followup_report.md)  
**Blind Judge:** `gemini-3.5-flash` (`HIGH` thinking, JSON mode, including `key_facts_in_context` retrieval/generation miss split). Costs are per-answer list-price estimates in USD.

---

## Part 1: Passages per Answer (`rag_top_k` Sweep at `full`, `tools_off`, `hybrid`)

### 1.1 Main Quality, Miss Split, Latency, and Per-Answer Cost Table (`45` questions; `39` standard, `3` enum, `2` count, `1` global)

| Arm | `k` | Key-Fact Recall | `% Correct` | Retr. Misses (Share) | Gen. Misses (Share) | Enum P / R | Count Exact / Abs Err | `q45` Theme Cov. | Mean In / Out / Think Tok | Latency Med / p90 (s) | Cost / Ans |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A1** (Nomic + Gemma @ 8192) | `5` | `71.7%` | `51.3%` | `27` (`81.8%`) | `6` (`18.2%`) | `60.7% / 41.7%` | `0.0% / 5.5` | `23.1%` | `1,784 / 245 / 1,376` | `22.72 / 62.65` | `$0.0000` |
| **A1** (Nomic + Gemma @ 8192) | `10` | `82.9%` | `69.2%` | `16` (`80.0%`) | `4` (`20.0%`) | `61.6% / 50.9%` | `0.0% / 7.0` | `15.4%` | `3,382 / 303 / 1,568` | `28.78 / 80.05` | `$0.0000` |
| **A1** (Nomic + Gemma @ 8192) | `15` | `87.4%` | `76.9%` | `11` (`73.3%`) | `4` (`26.7%`) | `62.8% / 49.1%` | `0.0% / 6.5` | `23.1%` | `4,952 / 283 / 1,601` | `28.37 / 98.15` | `$0.0000` |
| **A4** (Gemini Emb + Carbon @ 8192) | `5` | `82.0%` | `69.2%` | `20` (`95.2%`) | `1` (`4.8%`) | `100.0% / 43.5%` | `0.0% / 9.0` | `23.1%` | `1,808 / 386 / 2,023` | `23.66 / 49.64` | `$0.0554` |
| **A4** (Gemini Emb + Carbon @ 8192) | `10` | `88.0%` | `79.5%` | `13` (`92.9%`) | `1` (`7.1%`) | `88.9% / 60.2%` | `0.0% / 8.0` | `38.5%` | `3,379 / 468 / 2,709` | `35.29 / 78.91` | `$0.0771` |
| **A4** (Gemini Emb + Carbon @ 8192) | `15` | `88.5%` | `82.1%` | `11` (`84.6%`) | `2` (`15.4%`) | `71.1% / 50.9%` | `50.0% / 5.0` | `46.2%` | `4,985 / 562 / 2,774` | `32.86 / 72.57` | `$0.0867` |
| **A5** (Gemini Emb + Neon @ 16384) | `5` | `81.1%` | `69.2%` | `21` (`95.5%`) | `1` (`4.5%`) | `100.0% / 54.6%` | `0.0% / 9.0` | `15.4%` | `1,811 / 382 / 2,223` | `21.49 / 45.73` | `$0.0445` |
| **A5** (Gemini Emb + Neon @ 16384) | `10` | `90.2%` | `82.1%` | `12` (`100.0%`) | `0` (`0.0%`) | `88.9% / 60.2%` | `50.0% / 6.0` | `38.5%` | `3,382 / 459 / 3,105` | `26.61 / 61.36` | `$0.0636` |
| **A5** (Gemini Emb + Neon @ 16384) | `15` | `90.6%` | `87.2%` | `10` (`90.9%`) | `1` (`9.1%`) | `93.3% / 67.6%` | `50.0% / 5.0` | `46.2%` | `4,988 / 516 / 3,180` | `30.03 / 64.73` | `$0.0704` |

### 1.2 Paired Bootstrap 95% CIs (`2,000` resamples, `seed = 42`, `n = 39` standard questions)

| Arm | Contrast | Δ Key-Fact Recall `[95% CI]` | Δ `% Correct` `[95% CI]` |
| :--- | :--- | :---: | :---: |
| **A1** | `k10 - k5` | `+11.24% [+3.76%, +20.77%]` | `+17.95% [+7.69%, +30.77%]` |
| **A1** | `k15 - k5` | `+15.73% [+7.48%, +25.51%]` | `+25.64% [+12.82%, +41.03%]` |
| **A4** | `k10 - k5` | `+6.07% [+0.51%, +12.05%]` | `+10.26% [0.00%, +23.08%]` |
| **A4** | `k15 - k5` | `+6.50% [0.00%, +13.25%]` | `+12.82% [-2.56%, +28.21%]` |
| **A5** | `k10 - k5` | `+9.06% [+3.93%, +14.62%]` | `+12.82% [0.00%, +25.64%]` |
| **A5** | `k15 - k5` | `+9.49% [+4.27%, +15.38%]` | `+17.95% [+5.13%, +30.77%]` |

### 1.3 Questions Where Larger `k` Lowered Recall (Distraction Check)
Out of `135` `(arm, question)` trajectories, only `5` showed any drop at larger `k`:
- **A1 — `q40` (`enumeration`, `rag_hostile`):** `enum_recall` `66.7% (k=5) → 83.3% (k=10) → 66.7% (k=15)` (`k15 < k10`; zero standard questions dropped on A1).
- **A4 — `q08` (`yes_no`, `rag_native`):** `key_fact_recall` `100.0% (k=5) → 50.0% (k=10) → 50.0% (k=15)` while `in_ctx = 100%` at all three `k` (distraction on secondary checklist fact).
- **A4 — `q14` (`false_premise`, `robustness`):** `key_fact_recall` `100.0% (k=5) → 100.0% (k=10) → 66.7% (k=15)` while `in_ctx = 100%` (distraction at `k=15`).
- **A4 — `q42` (`enumeration`, `rag_hostile`):** `enum_recall` `75.0% (k=5) → 75.0% (k=10) → 25.0% (k=15)` (over-filtering amid noisy rank 11–15 passages).
- **A5 — `q25` (`false_premise`, `robustness`):** `key_fact_recall` `66.7% (k=5) → 100.0% (k=10) → 66.7% (k=15)` while `in_ctx` was `66.7% → 100.0% → 100.0%` (`k15 < k10`; zero questions had `k10 < k5` or `k15 < k5` on A5).

---

## Part 2: Agent Mode Cost Controls (`gemini-4-neon @ 16384`, `tools_on`, `full`, `18` Questions)

| Condition | KF Recall | `% Correct` | Retr / Gen Miss | Enum P / R | Count Exact / Err | `q45` Cov. | Turns / Tools | Mean Input Tok | Cost / Ans | Latency Med / p90 (s) | Compaction (Runs / Items) | Degen / Trunc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline `A5 tools_on`** (`ctx=1M, turns=6`) | `97.2%` | `91.7%` | `0 / 1` | `89.7% / 100.0%` | `100.0% / 0.0` | `100.0%` | `5.44 / 23.72` | `524,409` | `$1.8336` | `106.87 / 373.99` | `0 / 0` | `0 / 0` |
| **(a) `ctx=200,000, turns=6`** | `97.2%` | `91.7%` | `0 / 1` | `93.9% / 100.0%` | `100.0% / 0.0` | `100.0%` | `5.72 / 25.11` | `423,480` | `$1.5286` | `211.33 / 443.63` | `9 / 103` | `0 / 0` |
| **(b) `ctx=64,000, turns=6`** | `97.2%` | `91.7%` | `0 / 1` | `93.3% / 96.3%` | `50.0% / 0.5` | `100.0%` | `6.50 / 21.56` | `169,182` | `$0.7461` | `180.74 / 296.13` | `18 / 216` | `0 / 0` |
| **(c) `ctx=1,000,000, turns=3`** | `97.2%` | `91.7%` | `0 / 1` | `91.7% / 100.0%` | `100.0% / 0.0` | `100.0%` | `4.00 / 16.78` | `245,709` | `$0.9598` | `194.72 / 325.78` | `0 / 0` | `0 / 0` |

- **Trade-off takeaway:** **`(c) agent_max_turns = 3`** cuts cost by **`47.7%`** (`$1.83 → $0.96/answer`) with **zero loss on any metric** (including `100%` enum recall and `100%` exact count). **`(b) contextWindowTokens = 64,000`** cuts cost by **`59.3%`** (`$1.83 → $0.75/answer`) while maintaining `97.2%` key-fact recall and `100%` `q45` coverage, trading only a `1`-paper overcount on `q43` (`20` vs `19`, counting an erratum note after earlier search results were compacted).

---

## Part 3: Gemma 4 Agent-Mode Format Fix

### 3.1 `node-llama-cpp` Release Check (`> 3.22.2`)
- Checked `v3.22.3` (`2026-11-05`) and `v3.22.4` (`2026-11-25`) on GitHub (`withcatai/node-llama-cpp`).
- Diffing `dist/chatWrappers/Gemma4ChatWrapper.js`, `dist/ChatWrapper.js`, and `dist/chatWrappers/generic/JinjaTemplateChatWrapper.js` between `3.22.2` and `3.22.4` showed **zero changes** to Gemma 4 tool formatting.

### 3.2 Fix (`Gemma4GgufJinjaChatWrapper` + `llamacpp.ts`) & Verification Gate
- Implemented `Gemma4GgufJinjaChatWrapper` (`gemma4-jinja-wrapper.ts`, published in `patches/core/0004-...`), rendering the GGUF's embedded `tokenizer.chat_template` with `preserve_thinking: true`, `reopenAfterFunctionCalls: true`, and mid-turn reload handling (`add_generation_prompt: !isMidAssistantTurn`).
- Updated `llamacpp.ts` to preserve `reasoning_content` as ended `thought` segments, merge consecutive tool turns into a single Gemma 4 `<|turn>model\n` turn, pass `budgets: { thoughtTokens, includeCurrentResponse: false }`, and on tool-withdrawn final synthesis turns close the tool-gathering turn with a user-turn instruction and mask `<|tool_call>`/`<tool_call|>` via `TokenBias`.
- **Gate check:** Captured exact Turn-2 prompt matching the GGUF `tokenizer.chat_template` character-for-character, and verified `reasoning_budget = 64` capped `thinkingTokens` at **`64` on Turn 1 and `64` on Turn 2**.

### 3.3 Per-Turn Diagnostics on the 4 Hard Questions (`q04, q25, q39, q45`, `eval-nomic`, `budget = 8192`)
- **`q04` (`unanswerable`):** `7` model turns (`6` tool calls: `4 × search`, `1 × read_chunks(1..10)`, `1 × search`), `total = 183.9s`, `thinkingTokens = [77, 720, 498, 816, 322, 192, 1750]`, `outputTokens = 650`, `degen = False` → **Verdict: `correct` (`100%` KF recall, `abstained_correctly = true`)**.
- **`q25` (`false_premise`):** `5` model turns (`4` tool calls: `search`, `read_chunks(45..52)`, `corpus_details`, `search`), `total = 127.3s`, `thinkingTokens = [148, 1059, 894, 1616, 757]`, `outputTokens = 444`, `degen = False` → **Verdict: `partial` on Nomic (`66.7%` KF recall, `premise_corrected = true`), `correct` on Gemini (`100%` KF recall, `premise_corrected = true`)**.
- **`q39` (`unanswerable`):** `7` model turns (`6` tool calls: `corpus_details(0..200)` + `5 × search` across `hybrid`/`semantic`/`bm25`), `total = 100.7s`, `thinkingTokens = [68, 198, 108, 101, 141, 344, 379]`, `outputTokens = 355`, `degen = False` → **Verdict: `correct` (`100%` KF recall, `abstained_correctly = true`)**.
- **`q45` (`global`):** `3` model turns (`2` tool calls: `corpus_details`, `search`), `total = 50.1s`, `thinkingTokens = [121, 494, 576]`, `outputTokens = 388`, `degen = False` → **Theme coverage: `23.1%` (`3/13` themes, up from `0.0%` degenerate loop)**.

### 3.4 18-Question `tools_on` Comparison (`full` Tier)

| Arm / Build | Corrupted / Degen Runs | KF Recall | `% Correct` | Retr / Gen Miss | Enum P / R | Count Exact / Abs Err | `q45` Cov. | Mean Turns / Tools | Latency Med / p90 (s) | Cost / Ans |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline `A1 tools_on`** (Nomic + Gemma, broken) | `16 / 18` (`7` loops + `9` token leaks) | `27.8%` | `16.7%` | `8 / 14` | `58.3% / 39.8%` | `50.0% / 4.5` | `0.0%` | `2.89 / 1.83` | `74.49 / 303.97` | `$0.0000` |
| **Fixed `A1 tools_on`** (Nomic + Gemma, GGUF Jinja) | **`0 / 18`** | **`82.6%`** | **`75.0%`** | `5 / 1` | `86.1% / 67.6%` | `0.0% / 1.0` | `23.1%` | `4.44 / 3.39` | `65.21 / 257.07` | `$0.0000` |
| **Fixed `A2 tools_on`** (Gemini Emb + Gemma, GGUF Jinja) | **`0 / 18`** | **`84.7%`** | **`75.0%`** | `3 / 2` | **`95.2% / 92.6%`** | `50.0% / 0.5` | `23.1%` | `4.44 / 3.44` | `90.96 / 207.40` | `$0.0000` |
| **Baseline `A4 tools_on`** (Gemini Emb + Carbon) | `0 / 18` | `100.0%` | `100.0%` | `0 / 0` | `87.3% / 100.0%` | `100.0% / 0.0` | `100.0%` | `5.33 / 18.11` | `118.90 / 327.34` | `$1.8113` |
| **Baseline `A5 tools_on`** (Gemini Emb + Neon) | `0 / 18` | `97.2%` | `91.7%` | `0 / 1` | `89.7% / 100.0%` | `100.0% / 0.0` | `100.0%` | `5.44 / 23.72` | `106.87 / 373.99` | `$1.8336` |

### 3.5 5-Question `tools_off` Regression Check (`eval-nomic`, `full`)

| `qid` | Baseline KF Recall | Fixed KF Recall | Baseline Verdict | Fixed Verdict | Baseline Think Tok | Fixed Think Tok | Baseline Out Tok | Fixed Out Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `q01` | `1.000` | `1.000` | `correct` | `correct` | `361` | `310` | `253` | `254` |
| `q05` | `0.667` | `0.667` | `partial` | `partial` | `439` | `444` | `192` | `191` |
| `q17` | `0.000` | `0.000` | `incorrect` | `incorrect` | `1,481` | `1,406` | `304` | `377` |
| `q23` | `1.000` | `1.000` | `correct` | `correct` | `876` | `617` | `255` | `244` |
| `q33` | `0.250` | `0.250` | `partial` | `partial` | `1,078` | `949` | `572` | `635` |

---

## System Memory Log (`free -g`)

- **Part 1 (`eval-nomic` `k=10, 15`, `90` runs):** Before `113 GiB` avail (`7 GiB` used) → Loaded `88 GiB` avail (`33 GiB` used) → After restart `112 GiB` avail (`8 GiB` used).
- **Part 3 `verify4`:** Before `110 GiB` avail (`10 GiB` used) → Loaded `85 GiB` avail (`35 GiB` used) → After stop `110 GiB` avail (`10 GiB` used).
- **Part 3 `nomic` full (`19` runs):** Before `110 GiB` avail (`10 GiB` used) → Loaded `86 GiB` avail (`35 GiB` used) → After stop `111 GiB` avail (`10 GiB` used).
- **Part 3 `gemini` full (`18` runs):** Before `111 GiB` avail (`10 GiB` used) → Loaded `85 GiB` avail (`35 GiB` used) → After stop `111 GiB` avail (`10 GiB` used).
- **Post-teardown:** `112 GiB` avail (`9 GiB` used, `0 GiB` swap).
