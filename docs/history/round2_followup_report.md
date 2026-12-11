# Round 2 Follow-Up Evaluation Report

**Date:** 2026-12-02  
**Corpus:** about 520 publicly available academic research papers (not redistributed)  
**Baseline:** [Round 1 Report](round1_report.md)  
**Execution order:** **A → D → E → B → C**

## Part A: Same-Context Check (`tools_off`)

- `eval-nomic` (`A1` vs `A3`): **135 / 135** `(tier, question)` pairs received **100% identical chunk sets and rank order** (`5` chunks each; `0` differences).
- `eval-gemini` (`A2`, `A4`, `A5`): **135 / 135** `(tier, question)` triples (**405 / 405** pairwise comparisons) received **100% identical chunk sets and rank order** (`5` chunks each; `0` differences).

## Part D: Oracle Evidence Test (`q01 to q37`, 2 Passes × 3 Models on `eval-nomic`)

### D.1 Mechanism & Option 1 Gate
- DK's notebook path (`conversational: true`) replaces the RAG grounding prompt with `CONVERSATIONAL_SYSTEM_PROMPT` + `REFERENCE_MATERIAL_INSTRUCTION` (*"adding explanation, detail, and reasoning that go beyond what the material literally says"*), strips `(source: <title>)` labels, and omits `ORDER BY` on `notebook_sources`.
- **Option 1 Gate:** Rebuilding `q01` and `q33` (`full` tier) via `POST /prompt-templates` (`DEFAULT_PROMPT_TEMPLATE + "\n\n" + DOCUMENT_CONTEXT_SYSTEM_PROMPT`) + `conversational: false, tools_enabled: false, search_enabled: false` + `PATCH /sessions/{id}` produced **byte-for-byte identical** `messages` arrays (`7,319` B on `q01`, `7,443` B on `q33`; `0` diff lines) to `tools_off`. Temporary prompt templates were deleted afterward.

### D.5 Oracle Results (`74` runs/model = `37` questions × `2` passes)

| Model | Key-Fact Recall (Pass 1 / Pass 2) | % Correct | % Partial | % Incorrect | In-Context Fact Recall (Micro / Macro) | Pass-to-Pass Key-Fact Agreement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma 4 26B A4B @ 8192 | **92.0%** (91.4% / 92.6%) | 81.1% | 18.9% | 0.0% | 94.3% / 94.6% | 91.9% (34/37) |
| `gemini-4-carbon` @ 8192 | **98.0%** (98.0% / 98.0%) | 95.9% | 4.1% | 0.0% | **100.0% / 100.0%** | **100.0% (37/37)** |
| `gemini-4-neon` @ 16384 | **97.5%** (98.0% / 97.1%) | 95.9% | 4.1% | 0.0% | 99.5% / 99.5% | 97.3% (36/37) |

- **Paired Bootstrap 95% CIs (`2,000` resamples, `seed=42`, `N=37` questions)**:
  - `Carbon minus Gemma`: Key-Fact Recall **`+6.0% [+2.4%, +9.8%]`**, `% Correct` **`+14.9% [+4.1%, +27.0%]`**, In-Context Recall **`+5.4% [+1.8%, +9.5%]`**.
  - `Neon minus Carbon`: Key-Fact Recall **`-0.5% [-1.4%, 0.0%]`**, `% Correct` **`0.0% [-4.1%, +4.1%]`**, In-Context Recall **`-0.5% [-1.4%, 0.0%]`**.
- **Questions with Incomplete Gold Context:**
  - **`q33`** (`multi_doc / comparison`, `0/6` votes on Fact 2): `source_chunk_ids` omitted one paper's abstract chunk containing that fact.
  - **`q36`** (`multi_doc / temporal`, `0/6` votes on Facts 2 & 4): `source_chunk_ids` omitted chunks from one of the required timeline studies.
  - *(Borderline single-vote disagreement: `q35` had `5/6` judge votes marking one fact in context and `1/6` marking false.)*

## Part E: Error Attribution on Baseline `tools_off` (`39` Standard Questions, `111` Key Facts)

| Tier | Arm | Model | Retrieval Misses | Generation Misses | Total Misses | Retrieval Share | Generation Share | Baseline Recall (`q01 to q37` / All 39) | Oracle Recall (`q01 to q37`) | Oracle − Baseline (`q01 to q37`) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `core10` | `A1` | Gemma | 20 | 6 | 26 | 76.9% | 23.1% | 78.8% / 79.9% | 92.0% | +13.2% |
| `core10` | `A2` | Gemma | 18 | 6 | 24 | 75.0% | 25.0% | 79.7% / 80.8% | 92.0% | +12.3% |
| `core10` | `A3` | Carbon | 20 | 1 | 21 | 95.2% | 4.8% | 82.9% / 83.8% | 98.0% | +15.1% |
| `core10` | `A4` | Carbon | 20 | 1 | 21 | 95.2% | 4.8% | 83.8% / 84.6% | 98.0% | +14.2% |
| `core10` | `A5` | Neon | 19 | 2 | 21 | 90.5% | 9.5% | 83.8% / 84.6% | 97.5% | +13.7% |
| `t100` | `A1` | Gemma | 24 | 5 | 29 | 82.8% | 17.2% | 74.9% / 76.2% | 92.0% | +17.1% |
| `t100` | `A2` | Gemma | 17 | 3 | 20 | 85.0% | 15.0% | 81.9% / 82.8% | 92.0% | +10.1% |
| `t100` | `A3` | Carbon | 24 | 1 | 25 | 96.0% | 4.0% | 78.5% / 79.6% | 98.0% | +19.5% |
| `t100` | `A4` | Carbon | 16 | 2 | 18 | 88.9% | 11.1% | 83.7% / 84.5% | 98.0% | +14.3% |
| `t100` | `A5` | Neon | 18 | 1 | 19 | 94.7% | 5.3% | 82.8% / 83.7% | 97.5% | +14.7% |
| `full` | `A1` | Gemma | 27 | 6 | 33 | 81.8% | 18.2% | 70.1% / 71.7% | 92.0% | +21.9% |
| `full` | `A2` | Gemma | 20 | 5 | 25 | 80.0% | 20.0% | 76.9% / 78.1% | 92.0% | +15.1% |
| `full` | `A3` | Carbon | 25 | 3 | 28 | 89.3% | 10.7% | 76.2% / 77.4% | 98.0% | +21.8% |
| `full` | `A4` | Carbon | 20 | 1 | 21 | 95.2% | 4.8% | 81.0% / 82.0% | 98.0% | +17.0% |
| `full` | `A5` | Neon | 21 | 1 | 22 | 95.5% | 4.5% | 80.1% / 81.1% | 97.5% | +17.4% |

## Part B: Semantic-Only vs. Hybrid Retrieval (`eval-gemini`, `A2, A4, A5` × `t100, full`)

`eval-gemini` active profile `retrievalMode` was switched from `"hybrid"` to `"semantic"` for the 270 runs, then restored to `"hybrid"`.

| Tier | Arm | Hybrid KF Recall | Semantic KF Recall | Sem − Hyb Δ KF `[95% CI]` | Hybrid % Corr | Semantic % Corr | Sem − Hyb Δ % Corr `[95% CI]` | Enum Prec (Hyb / Sem) | Enum Rec (Hyb / Sem) | Count Abs Err (Hyb / Sem) | `q45` Cov (Hyb / Sem) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `t100` | `A2` | 82.8% | 75.0% | -7.8% [-17.3%, +1.2%] | 64.1% | 53.8% | -10.3% [-28.2%, +7.7%] | 3.0% / 14.1% | 33.3% / 80.0% | 8.50 / 5.00 | 30.8% / 7.7% |
| `t100` | `A4` | 84.5% | 81.6% | -2.9% [-12.2%, +6.1%] | 69.2% | 66.7% | -2.6% [-20.5%, +15.4%] | 100.0% / 88.9% | 80.0% / 80.0% | 2.00 / 2.50 | 30.8% / 15.4% |
| `t100` | `A5` | 83.7% | 81.6% | -2.1% [-11.5%, +7.9%] | 74.4% | 69.2% | -5.1% [-23.1%, +12.8%] | 100.0% / 88.9% | 80.0% / 80.0% | 2.00 / 3.50 | 30.8% / 15.4% |
| `full` | `A2` | 78.1% | 73.9% | -4.2% [-14.5%, +5.1%] | 59.0% | 51.3% | -7.7% [-25.6%, +10.3%] | 50.0% / 0.0% | 33.3% / 0.0% | 9.00 / 5.50 | 30.8% / 7.7% |
| `full` | `A4` | 82.0% | 79.1% | -2.9% [-11.9%, +5.6%] | 69.2% | 64.1% | -5.1% [-20.5%, +10.3%] | 100.0% / 100.0% | 43.5% / 45.4% | 9.00 / 9.00 | 23.1% / 7.7% |
| `full` | `A5` | 81.1% | 79.1% | -2.1% [-10.9%, +7.1%] | 69.2% | 64.1% | -5.1% [-17.9%, +7.7%] | 100.0% / 100.0% | 54.6% / 45.4% | 9.00 / 9.00 | 15.4% / 7.7% |

## Part C: Gemma `tools_on` Failure Diagnosis (`q04, q25, q39, q45`)

- **Context shifting:** `0` occurrences across all turns and conditions (`LlamaContext` allocates `contextSize = 262,144`; `cleanHistoryLen == contextWindowLen` on every turn).
- **Compaction:** `KEEP_RECENT_TOOL_RESULTS = 2` prevents compaction on Turns 1 to 3; all four baseline failures began on **Turn 2** (`inputTokens = 7,087 to 23,683`) with `0` compacted messages.
- **Root cause:** `node-llama-cpp`'s `Gemma4ChatWrapper` formats tool responses with `<tool_response>...</tool_response><turn|>\n<|turn>model\n` and double-braced `call:name{{"k":"v"}}<tool_call|>` instead of Gemma 4's GGUF Jinja format (`<|tool_response>response:name{...}<tool_response|><|channel>thought\n` inside the same `<|turn>model` turn with `<|"|>` string delimiters). Once Turn 2 starts off-distribution without `<|channel>thought\n`, `llamacpp.ts` (`maxTokens = 4096 + 8192 = 12,288`, `temperature = 0.2, topK = 8`, no `topP`) locks Gemma into a `12,288`-token repetition loop whenever it misses `<|tool_call>call:`.
- **Intervention results:** Neither `(1)` raising budget to `131,072` (`2/4` runaway loops: `q25`, `q39`; leaked `<tool_call|>` on `q04`, `q45`) nor `(2)` Gemma sampling `temp=1.0, top_k=64, top_p=0.95` (`1/4` runaway loop on `q39`, empty `<tool_call|>` stop on `q04`, leaked `<channel|>`/`<tool_call|>` prefix on `q25`/`q45`) eliminates degenerate output without fixing `Gemma4ChatWrapper`.
