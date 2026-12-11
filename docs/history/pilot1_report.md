# `qset_v2` Pilot 1 Report (Pre-Fix Baseline & Defect Diagnosis)

**Date:** 2026-12-03  
**Corpus:** about 520 publicly available academic research papers (not redistributed)  
**Scope:** Initial `qset_v2` pilot (`P1` to `P4`) on stock DK `v1.1.1` + initial Vertex/CUDA/usage patches before the prompt-caching, context-window, and server-side abort fixes. All dollar figures are per-question list-price estimates in USD; total run spend and budget caps are omitted.

---

## Executive Summary

All evaluation harness extensions and grading unit tests (**11/11 PASS**) completed cleanly. During Pilot 1, **8 `P1` (Gemma 4 26B default) runs**, **2 `P2` (`gemini-4-neon` agent) runs** (`v2_01`, `v2_03`), **1 `P3` (`gemini-4-hydrogen` agent) run** (`v2_31`), and **1 `P4` (`gemini-3.5-flash` agent) run** (`v2_31`) completed and were graded (**12 completed runs**; 3 additional in-flight `P2` runs were halted early under a user-configured safety cap).

Pilot 1 caught **three compounding DK server-side defects** (which pushed a single `gemini-4-neon` question to **$7.28 to $10.61** at list prices) and **three v2 grader matching edge cases** before launching the full 33-question evaluation:

1. **Vertex implicit prompt caching hit 0 of 70 turns across all three Vertex models** (`cachedTokens = null/0`), because DK's `agent/runner.ts` mutated `systemInstruction` on every turn via `withSystemNote(transcript, turnBudgetNote(...))` (`Used so far: 0, 1, 2...`), invalidating the prefix cache on every turn.
2. **Vertex context window was hardcoded at `1,000,000` tokens** (`context-limits.ts`), ignoring environment overrides so transcripts grew to **332,507 tokens** (`P2:v2_03`, turn 11) and **405,463 tokens** (cancelled `P2:v2_05`, turn 15) with zero compaction.
3. **No server-side abort endpoint:** closing an HTTP client connection did not reliably stop an active agent loop on the server.

---

## 1. Harness Unit Test Results (`v2-test`)

**Overall: 11/11 PASS** (6 deterministic matcher/metric tests + 5 live `gemini-3.5-flash` judge tests across `enumeration`, `enumeration_count`, and `expertise` list types):

| Test Case | Mode | Expected → Observed | Status |
| --- | --- | --- | --- |
| `enumeration_perfect` | deterministic | rec `1.000→1.000`, cit `1.000→1.000`, prec `1.000→1.000`, mn `0→0`, inv `0→0` | **PASS** |
| `enumeration_flawed` | deterministic | rec `0.500→0.500`, cit `0.500→0.500`, prec `0.833→0.833`, mn `1→1`, inv `1→1` | **PASS** |
| `enumeration_count_perfect_with_twins` | deterministic | rec `1.000→1.000` (preprint/published deduplicated), prec `1.000→1.000`, mn `0→0`, inv `0→0` | **PASS** |
| `enumeration_count_flawed` | deterministic | rec `0.0538→0.0538`, prec `0.833→0.833`, mn `0→0`, inv `1→1` | **PASS** |
| `expertise_perfect` | deterministic | rec `1.000→1.000`, cit `1.000→1.000`, prec `1.000→1.000`, mn `0→0`, inv `0→0` | **PASS** |
| `expertise_flawed` | deterministic | rec `0.500→0.500`, cit `0.500→0.500`, prec `0.667→0.667`, mn `0→0`, inv `1→1` | **PASS** |
| `live_enumeration_perfect` | live judge | rec `1.000→1.000`, prec `1.000→1.000`, mn `0→0`, inv `0→0` | **PASS** |
| `live_enumeration_flawed` | live judge | rec `0.500→0.500`, prec `0.833→0.833`, mn `1→1`, inv `1→1` | **PASS** |
| `live_enumeration_count_flawed` | live judge | rec `0.0538→0.0538`, prec `0.833→0.833`, mn `0→0`, inv `1→1`, count matched | **PASS** |
| `live_expertise_perfect` | live judge | rec `1.000→1.000`, prec `1.000→1.000`, mn `0→0`, inv `0→0`, kf `1.000→1.000` | **PASS** |
| `live_expertise_flawed` | live judge | rec `0.500→0.500`, prec `0.667→0.667`, mn `0→0`, inv `1→1` | **PASS** |

---

## 2. Cached-Input Tokens & Context Window Diagnosis

### 2.1 Cached-Input Tokens (`cachedContentTokenCount`)
- **Code capture:** DK's Vertex provider parsed `cachedTokens: chunk.usageMetadata.cachedContentTokenCount` and propagated it through `Collector`, `sumTokenUsage`, SSE `complete` events, `session_messages.metadata`, and server logs.
- **Empirical result in Pilot 1:** **`cachedTokens` was `null`/`0` on 0 of 70 Vertex agent turns** across all three tested Vertex models:
  - `gemini-4-neon` (`P2`): 0/50 turns cached (2 completed + 3 cancelled in-flight runs).
  - `gemini-4-hydrogen` (`P3`): 0/5 turns cached (`v2_31`, 403k input tokens).
  - `gemini-3.5-flash` (`P4`): 0/15 turns cached (`v2_31`, 1.10M input tokens).
- **Root cause:** `src/lib/server/agent/runner.ts` injected `Used so far: ${used}. Remaining: ${max - used}.` into `systemInstruction` on every turn, mutating the prefix and invalidating Vertex implicit prompt caching on 100% of multi-turn agent calls. Because `cachedTokens = 0`, cached and uncached list-price estimates were identical.

### 2.2 Context Window Hardcoding
- `src/lib/constants/context-limits.ts` hardcoded `VERTEX_CONTEXT_WINDOW_TOKENS = 1_000_000` without reading an environment variable, so an intended 200k limit never took effect.
- **Observed per-turn input token growth:**
  - `P2:v2_03`: `2,091 → 56,196 → 125,025 → 166,592 → 212,023 → 226,714 → 259,119 → 275,630 → 287,528 → 299,939 → 332,507` across 11 turns with zero compaction.
  - Cancelled `P2:v2_05`: reached **405,463 input tokens** by turn 15 with zero compaction.

---

## 3. Per-Question × Arm Table

12 completed and graded pilot runs are shown below (list-price per-question estimates; uncached = cached because 0/70 turns hit cache):

| qid | Category | Arm | Status | KF | Ext. Rec | Cit. Rec | Prec | MN | Inv | Time (s) | Turns (tool) | Tools (`S/R/C/O`) | Tokens (`in / cach / out / th`) | Cost/Q (list) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | ---: |
| `v2_01` | `list_all` (r5) | `P1` | ok | 66.7% | 40.0% | 80.0% | 100.0% | 0 | 0 | 107.0 | 1 (0) | 1/0/0/0 | `4,637 / N/A / 170 / 3,922` | \$0.0000 |
| `v2_01` | `list_all` (r5) | `P2` | ok | 100.0% | 80.0%\* | 100.0% | 100.0% | 0 | 1\* | 504.6 | 11 (10) | 71/13/3/0 | `3,343,894 / N/A / 4,956 / 33,573` | \$10.6096 |
| `v2_03` | `list_all` (r30) | `P1` | ok | 50.0% | 14.8% | 48.1% | 100.0% | 0 | 0 | 188.6 | 2 (0) | 1/0/0/0 | `9,158 / N/A / 244 / 7,941` | \$0.0000 |
| `v2_03` | `list_all` (r30) | `P2` | ok | 100.0% | 100.0% | 100.0% | 100.0% | 0 | 0 | 435.0 | 11 (10) | 16/54/3/0 | `2,243,364 / N/A / 8,164 / 28,575` | \$7.2812 |
| `v2_05` | `list_all` (r100) | `P1` | ok | 0.0% | 1.1%\* | 5.4% | 100.0% | 0 | 2\* | 63.4 | 1 (0) | 1/0/0/0 | `4,472 / N/A / 509 / 2,102` | \$0.0000 |
| `v2_09` | `expertise` | `P1` | ok | 25.0% | 75.0% | 100.0% | 100.0% | 0 | 1 | 60.9 | 1 (0) | 1/0/0/0 | `5,440 / N/A / 881 / 1,648` | \$0.0000 |
| `v2_17` | `numeric_compare` | `P1` | ok | 40.0% | 66.7% | 66.7% | 100.0% | 0 | 0 | 49.4 | 1 (0) | 1/0/0/0 | `5,075 / N/A / 399 / 1,649` | \$0.0000 |
| `v2_20` | `inventory` | `P1` | ok† | 0.0% | 0.0% | 0.0% | N/A | 0 | 0 | 279.0 | 3 (0) | 1/0/0/0 | `13,982 / N/A / 0 / 12,279` | \$0.0000 |
| `v2_26` | `claim_check` | `P1` | ok | 25.0% | 57.1% | 85.7% | 100.0% | 0 | 5\* | 57.8 | 1 (0) | 1/0/0/0 | `5,298 / N/A / 669 / 1,677` | \$0.0000 |
| `v2_31` | `metadata_oot` | `P1` | ok | 100.0% | N/A | N/A | N/A | N/A | N/A | 27.9 | 1 (0) | 1/0/0/0 | `4,900 / N/A / 28 / 1,052` | \$0.0000 |
| `v2_31` | `metadata_oot` | `P3` | ok | 100.0% | N/A | N/A | N/A | N/A | N/A | 41.6 | 5 (4) | 8/0/3/0 | `403,078 / N/A / 605 / 1,279` | \$0.6187 |
| `v2_31` | `metadata_oot` | `P4` | ok | 0.0% | N/A | N/A | N/A | N/A | N/A | 81.1 | 15 (14) | 10/0/4/0 | `1,095,626 / N/A / 962 / 8,315` | \$1.7269 |

*\*See Section 5 (Grader Sanity Check): `P2:v2_01` true recall was 100.0% with 0 invented (preprint vs published title alias); `P1:v2_05` true recall was 0.0% with 3 invented (short bibliography fragment falsely matched a long corpus title).*  
*†`P1:v2_20`: Gemma with `reasoning_budget=-1` (unlimited) spent all 4,096 output tokens per turn thinking across 3 empty-answer retry turns (`out=0, th=12,279`), producing an empty final answer.*  
*Note on `P4:v2_31` (`gemini-3.5-flash`): spent 14 tool turns (\$1.73) and then stated external citation counts as fact instead of abstaining (`kf=0.0%`), whereas both `P1` and `P3` abstained cleanly (`kf=100.0%`).*

---

## 4. Arm Summary

| Arm | Model | Completed / Planned | Mean KF | Mean Ext. Rec | Mean Cit. Rec | Mean Prec | Total MN | Total Inv | Med. Time (s) | P90 Time (s) | Med. Turns | Cost/Q (list) | Timeouts | Turn Caps |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `P1` | `gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` | 8 / 8 | 38.3% | 36.4% | 55.1% | 100.0% | 0 | 8 | 62.1 | 215.7 | 1.0 | \$0.0000 | 0 | 0 |
| `P2` | `gemini-4-neon` | 2 / 8\* | 100.0% | 90.0% (100%\*) | 100.0% | 100.0% | 0 | 1 (0\*) | 469.8 | 497.6 | 11.0 | \$8.9454 | 0 | 0 |
| `P3` | `gemini-4-hydrogen` | 1 / 8 | 100.0% | N/A | N/A | N/A | 0 | 0 | 41.6 | 41.6 | 5.0 | \$0.6187 | 0 | 0 |
| `P4` | `gemini-3.5-flash` | 1 / 8 | 0.0% | N/A | N/A | N/A | 0 | 0 | 81.1 | 81.1 | 15.0 | \$1.7269 | 0 | 0 |

*\*Three additional `P2` tasks (`v2_05`, `v2_09`, `v2_17`) were cancelled in flight under the pilot safety cap.*

---

## 5. Grader Sanity Check Findings (Fixed Before Pilot 2)

Manual inspection of every extracted list item across the pilot runs caught three matching edge cases (corpus titles, authors, and file IDs omitted):

1. **Preprint vs published title alias (`P2:v2_01`):** A required paper appeared in the PDF page-0 header under its preprint title while catalog metadata held the later published title, producing a false `invented` flag. **Fix:** Index PDF page-0 extracted titles alongside catalog metadata titles in `CorpusMatcher`.
2. **Short bibliography fragment false match (`P1:v2_05`):** A 3-word bibliography entry from an external reference section falsely matched a 15-word corpus title because `fuzz.token_set_ratio` scored above the confident threshold. **Fix:** Remove `token_set_ratio` from `fuzzy_confident` and require length ratio `>= 0.6` for partial matching.
3. **Bullet label + inline citation double-count (`P1:v2_26`):** The extractor split a descriptive bullet label and its inline `(source: <filename>)` citation into two separate items, creating a spurious `invented` flag. **Fix:** Instruct the extractor prompt to treat a bullet label plus its inline citation as a single item.

---

## 6. Gemma Memory Log (`free -g`, 121 GiB Unified Memory)

| Stage | Used (GiB) | Available (GiB) | Swap Used (GiB) |
| --- | ---: | ---: | ---: |
| Before `P1` Gemma block | 6 | 115 | 0 |
| After `P1` run, before instance restart (~25 GiB model resident) | 31 | 90 | 0 |
| After `eval-nomic` restart (memory reclaimed) | 6 | 114 | 0 |

---

## 7. Fixes Carried Into Pilot 2

1. **Prompt caching (`patches/core/0005`):** Move the per-turn budget note out of `systemInstruction` into an ephemeral trailing `user` message so prefixes remain byte-identical across turns.
2. **Configurable Vertex context window (`patches/core/0001`):** Read `DK_VERTEX_CONTEXT_WINDOW` from the environment instead of hardcoding `1,000,000`.
3. **Server-side abort (`patches/experimental/0001`):** Add `POST /sessions/[id]/abort` so cancelled/guarded runs terminate immediately on the server.
4. **Grader matching (`eval/harness/dkeval/v2_grader.py`, `v2_config.py`):** Add PDF page-0 title indexing, remove `token_set_ratio` from confident fuzzy matching, and keep bullet labels paired with inline citations.
