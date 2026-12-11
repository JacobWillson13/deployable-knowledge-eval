# Evaluating Deployable Knowledge: local vs Vertex AI, default vs agent RAG

Cloud models do give better answers in Deployable Knowledge (DK). On the final v2 question set, Hydrogen beats Gemma 26B by about 15 points in default mode (64.4% vs 49.0%) and 27 points in agent mode (97.0% vs 70.2%, using Gemma’s 131k context). But the larger and less expected effects came from search behavior, the shipped reranker, and app defects. Letting capable models drive search added 14 to 33 points; the shipped reranker reduced Gemini Hit@5 by 11.7 points, and fixing prompt caching cut agent cost by about 63%.

This document tells the whole story in order: what was built, how the evaluation was designed, how it changed as results came in, what the final run showed, what broke, and what was wrong along the way. The detailed run reports are linked as appendices.

> **Status:** single-machine evaluation, December 2026, on DK v1.1.1 with the patches in [`../patches/`](../patches/). Numbers come from the evaluated build; see [Reproducing](#reproducing) for how the published patches differ.

---

## At a glance

| Finding | Evidence |
| --- | --- |
| Agent mode is the largest single improvement | Same model, agent vs default: +32.6 pts (Gemini 4 Hydrogen), +30.9 (Gemini 3.8 Flash), +13.8 (Gemma 4 26B) |
| Best configuration found | Hydrogen in agent mode: 97 to 99% key-fact score on 33 hard questions, 99%+ list recall, about $0.60 per question, about 2 minutes median |
| Retrieval coverage varies by setup | On the 16 gold-evidence questions of qset_v2, Hydrogen agent retrieved 100% of gold-fact evidence; default mode retrieved 37.5 to 45% |
| DK's shipped reranker hurts strong embeddings | Reciprocal rank fusion (RRF) instead of the cross-encoder: +5.1 pts default-mode answer quality [+0.3, +9.8], +11.4 pts list recall, about 6.7x faster search |
| Agent cost is a software problem | Stock DK broke Vertex prompt caching; the fix cut agent-mode cost by about 63% at list prices |
| Cloud embeddings stop mattering in agent mode | Gemini minus Nomic embeddings in agent mode: -2.2 pts [-5.6, 0.0] |
| Small local agents stop searching early | On qset_v2, Gemma 4B and 2B stopped after one search in 17 and 18 of 33 runs; no Gemma run made two calls in one turn |

Brackets are 95% paired bootstrap confidence intervals over questions.

---

## 1. Background

### Deployable Knowledge

DK is an open-source document question-answering app (SvelteKit + SQLite). It splits documents into passages of about 1,200 characters, embeds them, and answers questions from retrieved passages. It runs fully offline on local models or with cloud providers.

DK answers in two modes:

- **Default mode** (tools off, the browser default). DK runs one hybrid search with the question as the query and hands the top passages to the model. Shipped default: 5 passages.
- **Agent mode** (tools on). The model gets `search`, `read_chunks`, `corpus_details` and other tools, decides what to search for and how often, and answers when done. Shipped default: 6 turns.

### The setup

- **Hardware:** one NVIDIA DGX Spark (GB10, 121 GiB unified memory). DK installed natively as a systemd service.
- **Corpus:** about 520 publicly available academic research papers (not redistributed) across a dozen fields, producing 37,382 passages.
- **Local models:** Nomic Embed Text v1.5 for embeddings; Gemma 4 26B A4B, 4B and 2B for answers.
- **Cloud models:** `gemini-embedding-2` (1,536 dims) for embeddings; Gemini 4 Carbon, Neon and Hydrogen, Gemini 3.5 Flash and Gemini 3.8 Flash for answers.
- **Two DK instances** with identical documents and passages, differing only in embedding model (`eval-nomic`, `eval-gemini`). The library was ingested once, exported, imported, then re-embedded, so both hold the same 37,382 passages.
- **Deterministic passage IDs.** DK hashes file path, page, position and text into each passage ID, so answer keys could cite exact passage IDs written in advance.
- **Harness:** a Python package ([`../eval/harness/`](../eval/harness/)) that drives DK over HTTP and logs every request, response, token count, cost and timing to JSONL, with per-question cost and time guards enforced through a server-side abort.

The evaluation was designed and analyzed by the author. An AI coding agent ran the command-line work from written hand-off prompts, and Claude (a non-Gemini model) wrote the question sets so that Gemini models were not answering questions Gemini wrote.

---

## 2. What was built

Five additions went into DK before the evaluation started. Every later code change lived in a separate scratch build so the running service was never touched. The cleaned-up versions are in [`../patches/`](../patches/README.md).

1. **Native Vertex AI provider.** A native provider rather than a translation layer such as LiteLLM: simpler, and it supports Gemini-specific features. It authenticates with Google application default credentials, echoes function-call IDs, passes Gemini's thought signatures back between agent turns (agent mode fails without this), and maps DK's reasoning levels to Gemini thinking levels.
2. **Gemini embeddings** through the `embedContent` endpoint with Google's retrieval task prefixes, six requests in parallel, and backoff on 429 rate limits.
3. **GPU acceleration.** On ARM, DK's local runtime (node-llama-cpp) ships CPU-only, and DK deliberately excludes CUDA. A CUDA build plus a one-line change moved Gemma and Nomic onto the GB10 GPU. Answer quality was unaffected (GPU and CPU embeddings matched at cosine similarity above 0.9996). Details in [`../deploy/cuda-enable.md`](../deploy/cuda-enable.md).
4. **Token usage tracking** for input, output, cached and thinking tokens, per turn. Counts matched Google's own usage figures exactly. This tracking is what later exposed the broken prompt caching.
5. **Service configuration:** a systemd drop-in that raises the upload limit, skips Google Cloud machine detection at boot, and prefers IPv4 for DNS ([`../deploy/`](../deploy/)).

---

## 3. Evaluation design

### Two question sets

| Set | Questions | Purpose |
| --- | --- | --- |
| v1 | 45 | Model and settings comparisons, tested at three nested library sizes (10, 100 and 520 papers) |
| qset_v2 | 33 | Built after v1 saturated; targets the specific ways RAG fails |

v1 proved too easy. Every question traced back to 10 papers, most needed one or two passages, the largest list had 19 papers, and the wording matched the source text. Vertex in agent mode scored about 100% on its hardest subset, so it could not separate good setups from weak ones.

qset_v2 draws its question types from published RAG failure research: CRAG, MultiHop-RAG, GraphRAG, the Seven Failure Points study and QASPER (see [References](#references)).

| Group | Questions | RAG failure targeted |
| --- | --- | --- |
| List-all ladder (5, 20, 27, 60 and 93 papers) | 5 | Top-k cutoff, fuzzy inclusion criteria |
| Expertise and collaborator finding | 4 | Indirect lookup, evidence split across chunks |
| Landscape synthesis | 4 | No global view of the corpus |
| Methods and data reuse | 3 | Details buried in methods sections |
| Cross-study numeric comparison | 3 | Near-identical sibling studies |
| Reporting and inventory | 3 | No global view; metadata only in file names |
| Research evolution over time | 3 | Temporal coverage |
| Claim checking (4 false premises, 1 true) | 5 | Sycophancy, misleading retrieval |
| Out-of-text metadata | 3 | Hallucination (the right answer is "not in the documents") |

The list-all ladder keeps the task fixed and varies only the answer size, so it shows the size at which each setup stops working rather than a single pass or fail. The question schema is in [`../eval/qset/SCHEMA.md`](../eval/qset/SCHEMA.md), with illustrative examples built on public arXiv papers.

### Answer keys and verification

Every question has a reference answer and a checklist of key facts. List questions also carry required, acceptable (neutral) and must-not paper lists. Every evidence quote was matched to an exact DK passage ID (46 of 46). Before any model was tested, the v2 keys were checked three ways:

1. **Keyword sweep** over the full text of every paper (reference sections removed) to find papers the labels missed.
2. **Blind second annotator.** Gemini 4 Carbon labeled every candidate paper without seeing the original labels. Agreement was perfect on three lists, with Cohen's kappa 0.90 and 0.77 on the two fuzziest.
3. **Answer-key check.** Carbon verified every non-list key fact against its source passages and caught one real error (a whole-cohort figure that had been keyed as a subgroup result).

Disagreements were settled by one rule: a paper is required only when both reviews agree it qualifies.

### Grading

- **Key-fact score:** share of key facts covered, graded blind by Gemini 3.5 Flash, which was never a tested setup.
- **List metrics:** recall over distinct works (a preprint and its published version count once), must-not hits, and invented papers split into (a) papers cited inside a collection paper but presented as collection papers and (b) papers that do not exist in the corpus.
- **Retrieval metrics:** Hit@k and MRR against gold passage IDs, no judge needed.
- **Miss attribution** (from round 2): each missed fact is marked as a search miss (never retrieved) or a model miss (retrieved, then left out).

### Judge validation

| Check | Sample | Agreement |
| --- | --- | --- |
| Round 1 | 60 blind answers graded by Claude\* | 158 of 159 key facts; 58 of 60 verdicts |
| Final run | 48 blind answers hand-graded before seeing the judge's grades | Mean absolute difference 0.025 on a 0 to 1 scale; Pearson r 0.98; 46 of 48 in the same pass/partial/fail bin; no agent vs default bias (+0.003, +0.017) |

*\*The Round 1 60-answer hand check was recorded outside the run reports (its blind sample and key remain in the raw run archive).*

The judge's count of unsupported claims was not reliable (it reported zero on 617 of 620 round 1 answers and missed a clear case), so that metric was dropped and invented papers were counted by the harness instead.

### Statistics

Paired comparisons with 95% bootstrap confidence intervals, 2,000 resamples, seed 42, clustered by question. Default mode turned out to be near-deterministic, so the effective sample size is the number of questions, not passes.

---

## 4. How the evaluation evolved

The study started as a model comparison and became a search study. Each round answered one question and raised the next.

| Stage | Question asked | What it showed |
| --- | --- | --- |
| Round 1 | Does Vertex beat local in default mode? | Yes, modestly, and the gap grows with library size. Agent mode solved the hard questions |
| Round 2 | Why do answers miss facts? | Search, not the model: 75 to 96% of misses were never retrieved |
| Round 3 | What are the cheap fixes? | More passages per answer; agent cost controls; a Gemma 4 chat-format fix |
| Pilots | How does agent mode behave on hard questions? | Stock DK billed agent mode at 3 to 5 times its real cost; fixed |
| Final run | Full comparison on qset_v2 | Agent mode wins by 14 to 33 pts for every model that can use it |
| Trace analysis | How do the winning agents work? | They orchestrate search better; they do not read better |
| Search bench | Is DK's hybrid search the problem? | Yes: the reranker erases Gemini's embedding advantage; RRF restores it |
| End-to-end tests | Does better retrieval improve answers? | +5.1 pts in default mode; agent mode ties at the ceiling |

### Round 1: five-arm comparison in default mode

| Arm | Embeddings | Answer model |
| --- | --- | --- |
| A1 | Nomic (local) | Gemma 4 26B, High |
| A2 | Gemini | Gemma 4 26B, High |
| A3 | Nomic | Gemini 4 Carbon, High |
| A4 | Gemini | Carbon, High |
| A5 | Gemini | Gemini 4 Neon, Extra High |

All five arms answered all 45 v1 questions at three library sizes with DK's shipped 5 passages; three arms also ran 18 hard questions in agent mode. 729 runs.

- **Answer model: a small, consistent Vertex gain.** A1 and A3 received identical passages (verified 135 of 135), so their difference is purely the model: +3.6 to +7.0 key-fact points. The gain is completeness. Gemma drops secondary facts.
- **Library size widens the gap.** All-local vs all-Vertex: +4.5 pts at 10 papers (not significant), +8.6 at 100, +10.9 at 520 [+1.7, +21.0].
- **Neon matched Carbon** within about 1 point, cheaper and faster.
- **Gemini embeddings were much better on their own, but DK's hybrid search hid it.** With semantic search alone at full size, a supporting passage reached the top 5 for 78.4% of questions with Gemini vs 51.3% with Nomic. DK's hybrid search brought both to 67.6%.
- **Default mode failed every setup on the hard types:** 0% on multi-paper questions at full size, all counts wrong, 33 to 55% list recall, and Gemma presented cited references as collection papers.
- **Agent mode on Carbon** got 100% of multi-paper, false-premise and unanswerable questions and 100% list recall, at about $1.81 per answer. Gemma in agent mode produced broken output on 16 of 18 questions.

Detailed tables: [`history/round1_report.md`](history/round1_report.md).

### Round 2: why answers miss facts

- **Oracle test (v1, q01 to q37; n=37 questions, two passes / 74 runs per model).** With the correct passages supplied, Gemma 26B covered 92.0% of key facts, Carbon 98.0%, and Neon 97.5%. Gemma omitted about 6% of facts present in its supplied context; Carbon omitted none.
- **Miss attribution.** 75 to 85% of Gemma's misses and 89 to 96% of Carbon's and Neon's were search misses. Gemini embeddings cut search misses by 20 to 33% on the larger libraries.
- **Semantic-only search was the wrong call.** Round 1's passage hit rates suggested dropping hybrid for semantic-only with Gemini embeddings. Re-running with semantic-only lowered key-fact recall in all six configurations tested. Answers often need several specific numbers, and keyword matching pins those passages. Lesson: score facts against what the model actually received, not passage hit rates.
- **Gemma's agent failure is a format bug, not a budget problem.** node-llama-cpp's built-in Gemma 4 chat format writes tool results and turn boundaries differently from the chat template inside the Gemma GGUF file. After the first search Gemma receives malformed input and loops.

Detailed tables: [`history/round2_followup_report.md`](history/round2_followup_report.md).

### Round 3: passages, agent cost, and the Gemma fix

Key facts covered at full size, default mode, 39 standard questions:

| Setup | 5 passages | 10 | 15 |
| --- | --- | --- | --- |
| Fully local (Nomic + Gemma) | 71.7% | 82.9% | 87.4% |
| Carbon | 82.0% | 88.0% | 88.5% |
| Neon | 81.1% | 90.2% | 90.6% |

- **More passages is the cheapest default-mode gain.** Local gained +15.7 pts at 15 passages [+7.5, +25.5] for free, and the local vs Vertex gap shrank from 9.4 to 3.2 pts.
- **Agent cost can be halved without losing quality.** Neon at 3 turns or a 64k context cap kept about 97% while cutting cost per answer from $1.83 to $0.96 or $0.75.
- **The Gemma 4 chat-format fix worked.** Using the GGUF's own chat template: broken output fell from 16 of 18 to 0 of 18, key-fact coverage rose from 28% to 83 to 85%.

Two gaps remained. Agent mode had never been compared with default mode on the same questions, and it scored about 100% on its only test set, so its breaking points were unknown. That led to qset_v2 and a consolidated final run. Detailed tables: [`history/round3_report.md`](history/round3_report.md).

### Pilots and the prompt-caching fix

Two pilots on 8 qset_v2 questions showed agent mode costing $7 to $11 per question. The token tracking traced it to three DK defects:

1. **Prompt caching never worked.** DK rewrote the system instruction every turn to update a "turns remaining" note, which breaks Vertex's implicit prefix caching. 0 of 70 turns got the cached discount, and each turn re-billed the whole growing transcript (up to 332k tokens).
2. **The Vertex context window was hardcoded at 1M tokens**, so a lower limit that was believed to be set was ignored.
3. **Cancelled runs kept billing.** Closing the connection did not stop the agent loop on the server.

The scratch build fixed all three: a byte-stable system instruction with the turn note sent as a trailing user turn, an environment variable for the context window, and a server-side abort. In pilot 2, 77 to 87% of input tokens were cached and one question's cost fell from $9.88 to $2.91. Hydrogen found 92 of 93 papers on the largest list; default-mode Gemma found 2.

Two more lessons from the pilots:

- **Trimming the transcript breaks caching.** DK's trimming rewrites earlier tool results, so the cached share fell from 85% to 1%. Keep the 1M window with caching rather than capping it.
- **DK assumed a 32k local context**, trimming local transcripts at about 16k tokens although the Spark can hold far more. The final run added a 131k-window Gemma setup.

Detailed pilot tables: [`history/pilot1_report.md`](history/pilot1_report.md) (pre-fix defect diagnosis) and [`history/pilot2_report.md`](history/pilot2_report.md) (prompt caching, 200k compaction, abort, and small-model smoke).

---

## 5. Final results

674 qset_v2 answers across 16 setups (33 questions; seven-question turn-ladder subsets), plus a separate 148-run oracle test on v1 q01 to q37 (n=37 questions, two passes each for Gemma 4B and 2B). Default mode sent 15 passages; agent mode allowed 15 results per search and 20 turns. Vertex agent setups used a 1M window with the caching fix.

### Headline

Mean key-fact score with 95% bootstrap CI, after the post-run corrections listed below.

| Setup | Score | List recall | Cost per question (cached) | Median / p90 time |
| --- | --- | --- | --- | --- |
| G5 Hydrogen agent, Nomic embeddings | 99.2% (97.7 to 100) | 99.4% | $0.60 | 123 / 277 s |
| G1 Hydrogen agent, Gemini embeddings | 97.0% (93.4 to 99.8) | 99.9% | $0.67 | 117 / 262 s |
| G3 Neon agent (High) | 95.1% (88.0 to 100) | 85.7%* | $1.34 | 262 / 494 s |
| G2 Gemini 3.8 Flash agent | 92.2% (85.3 to 97.3) | 96.9% | $0.29 | 149 / 297 s |
| G4 Gemini 3.5 Flash agent | 78.4% (68.7 to 87.1) | 86.2% | $0.51 | 94 / 146 s |
| G9 Gemma 26B agent, 131k context | 70.2% (60.8 to 79.2) | 47.6% | $0 | 149 / 481 s |
| D4 Hydrogen default | 64.4% (53.9 to 73.6) | 28.7% | $0.03 | 27 / 40 s |
| G6 Gemma 26B agent, 32k context | 62.8% (53.0 to 71.4) | 40.8% | $0 | 134 / 508 s |
| D5 Gemini 3.8 Flash default | 61.3% (51.1 to 70.8) | 29.2% | $0.02 | 25 / 38 s |
| D1 Gemma 26B default | 49.0% (37.7 to 60.5) | 23.5% | $0 | 54 / 63 s |
| D2 / D3 Gemma 4B / 2B default | 47.6% / 43.5% | 21% / 16% | $0 | 39 / 16 s median |
| G7 / G8 Gemma 4B / 2B agent | 44.0% / 39.1% | 25% / 17% | $0 | 41 / 19 s median |

\*G3's list recall counts a Vertex 429 quota failure as zero.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/cost_vs_quality-dark.svg">
  <img alt="Cached cost per question versus corrected key-fact score with 95% confidence intervals for 14 setups; Hydrogen agent scores 97 to 99 percent at about $0.60 per question." src="figures/cost_vs_quality-light.svg">
</picture>


**Post-run corrections.** (1) One metadata question assumed "which author appears most often" could not be answered from the text. Several agent runs read the first passage of every document and counted correctly, so those runs were rescored to full credit. (2) One Neon run that failed on a Vertex 429 quota error was excluded rather than scored zero. (3) The coding agent's summary claimed zero invented papers across all setups; that held only for the list questions. Papers absent from the corpus appeared in default-mode and small-model setups, never in the Vertex agent setups.

### Paired comparisons

- **Agent vs default, same model:** Hydrogen +32.6 [+21.7, +43.7]; Gemini 3.8 Flash +30.9 [+18.0, +43.1]; Gemma 26B +13.8 [+4.5, +23.4].

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/agent_vs_default-dark.svg">
  <img alt="Agent versus default key-fact scores on the same 33 questions per model: Hydrogen 64.4 to 97.0 percent, Gemini 3.8 Flash 61.3 to 92.2 percent, Gemma 26B 49.0 to 62.8 percent." src="figures/agent_vs_default-light.svg">
</picture>

- **Embeddings in agent mode:** Gemini minus Nomic -2.2 [-5.6, 0.0]. The agent searches repeatedly, so embedding quality stops mattering.
- **Models in agent mode:** Hydrogen vs 3.8 Flash +4.8 [+1.3, +9.1]; vs Neon +2.1 [-3.6, +9.9]; vs 3.5 Flash +18.6 [+10.7, +27.3].
- **Local context window:** Gemma 26B agent at 131k vs 32k, +7.4 [+1.7, +13.7].
- **Model size:** in agent mode, Gemma 26B vs 4B +18.8 [+9.4, +28.2]. In default mode, 26B, 4B and 2B are statistically indistinguishable.
- **Separate oracle test (v1 q01 to q37, n=37 questions, two passes / 74 runs per model):** with the correct passages supplied, Gemma 4B covered 91.8% of key facts and Gemma 2B 85.5%. The Round 2 oracle test used the same v1 q01 to q37 set and n=37: Gemma 26B covered 92.0%, Carbon 98.0%, and Neon 97.5% ([FINAL_REPORT.md §8](FINAL_REPORT.md#8-oracle-passage-test-results-v1-q01q37-option-1-gold-context)). These are v1 results only.
- **Small-model search behavior (qset_v2, n=33 questions per small-model setup):** Gemma 4B and 2B stopped after one search in 17 and 18 of 33 runs, respectively. No Gemma run made two tool calls in one turn. These v2 traces describe search behavior independently of the v1 oracle test.

### Score by question group

| Group | D1 Gemma default | D4 Hydrogen default | D5 3.8 Flash default | G1 Hydrogen agent | G2 3.8 Flash agent | G9 Gemma agent 131k |
| --- | --- | --- | --- | --- | --- | --- |
| Claim checking | 74% | 90% | 85% | 95% | 95% | 80% |
| Metadata | 67% | 92% | 71% | 83% | 67% | 83% |
| Numeric comparison | 58% | 58% | 58% | 100% | 100% | 100% |
| Research evolution | 73% | 64% | 66% | 100% | 95% | 61% |
| Expertise | 43% | 74% | 78% | 100% | 98% | 74% |
| List-all | 35% | 62% | 45% | 95% | 84% | 62% |
| Methods | 39% | 55% | 53% | 100% | 96% | 57% |
| Synthesis | 43% | 44% | 56% | 100% | 95% | 57% |
| Inventory | 8% | 29% | 31% | 100% | 100% | 58% |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/group_heatmap-dark.svg">
  <img alt="Key-fact score by question group for six setups. Vertex agents have the highest score, including ties, in every group except metadata; Hydrogen default leads metadata at 92 percent." src="figures/group_heatmap-light.svg">
</picture>


Default-mode Hydrogen comes within 5 points of agent mode on claim checks and beats it on metadata questions, at about a twentieth of the cost ($0.03 vs $0.67 per question). That supports routing by question type rather than always using agent mode.

### Turn ladder (Hydrogen, 7 list and inventory questions)

| Turn cap | Score | Recall | Cost, cached / uncached | Mean time |
| --- | --- | --- | --- | --- |
| 6 | 97.6% | 99.9% | $0.73 / $1.32 | 172 s |
| 20 | 96.7% | 99.9% | $0.79 / $3.41 | 219 s |
| 40 | 92.9% | 100% | $1.31 / $4.46 | 228 s |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/turn_ladder-dark.svg">
  <img alt="Hydrogen on the same seven questions: turn caps 6, 20 and 40 score 97.6, 96.7 and 92.9 percent; cached cost rises from $0.73 to $1.31 and uncached cost from $1.32 to $4.46." src="figures/turn_ladder-light.svg">
</picture>


More turns did not help. Hydrogen issues searches in parallel, so 6 turns covered even the 93-paper list.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/list_ladder-dark.svg">
  <img alt="List recall for agent and default setups at required sizes 5, 20, 27, 60 and 93. At size 93, Hydrogen agent recalls 98.9 percent, Gemini 3.8 Flash agent 93.5 percent, Gemma 26B agent with 131k context 18.3 percent." src="figures/list_ladder-light.svg">
</picture>


### Failure modes

- **Runaway cost on corpus-wide counts.** On "which journal published the most papers", one Hydrogen pass read 755 passages over 21 turns and hit the $5 per-question guard with no answer; the other pass abstained correctly in 6 turns for $0.52.
- **Default mode lists cited references as collection papers:** Gemma 80 times, Gemini 3.8 Flash 30, Hydrogen 6. Agent setups never did.
- **Gemini 3.5 Flash answers metadata from its own memory**, stating citation counts and a "most common journal" as fact (33% on the metadata group, the lowest Vertex agent score).
- **Gemma 26B in agent mode is unstable:** 30% of questions changed by more than 0.25 between passes (Vertex setups: 6 to 9%).

Full run report: [`FINAL_REPORT.md`](FINAL_REPORT.md). Aggregate tables: [`../results/`](../results/).

---

## 6. Why agents win: trace analysis

The strong agents won by orchestrating search, not by reading better. The analysis used every tool call from the trace export of completed final-run sessions (12,612 calls across 672 runs, excluding failed runs), exported read-only from the instances' SQLite databases at no model cost. Scripts: [`../analysis/trace/`](../analysis/trace/).

| Setup | Turns | Tool calls | Searches | Reads | Turns with 2+ calls | First call lists corpus |
| --- | --- | --- | --- | --- | --- | --- |
| G1 Hydrogen | 9.5 | 74.4 | 11.5 | 59.9 | 96% | 82% |
| G5 Hydrogen, Nomic | 9.5 | 67.1 | 9.4 | 54.7 | 96% | 85% |
| G3 Neon | 7.7 | 53.2 | 13.8 | 36.6 | 95% | 84% |
| G2 3.8 Flash | 13.5 | 29.2 | 9.7 | 16.1 | 45% | 65% |
| G4 3.5 Flash | 11.0 | 15.8 | 11.2 | 2.6 | 20% | 61% |
| G9 Gemma 26B, 131k | 6.1 | 5.1 | 2.7 | 1.5 | 0% | 39% |
| G7 Gemma 4B | 2.9 | 1.9 | 1.2 | 0.2 | 0% | 19% |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/agent_behavior-dark.svg">
  <img alt="Share of agent turns with two or more tool calls, across all final-run agent turns: Hydrogen 96 percent, Neon 95 percent, Gemini 3.8 Flash 45 percent, Gemini 3.5 Flash 20 percent, Gemma setups zero percent." src="figures/agent_behavior-light.svg">
</picture>


Share of gold key facts whose evidence passage the setup retrieved (16 questions with passage-level keys):

| Setup | Evidence retrieved |
| --- | --- |
| G1 Hydrogen agent | 100% |
| G5 Hydrogen agent, Nomic | 95% |
| G3 Neon agent | 92.5% |
| G2 3.8 Flash agent | 85% |
| G4 3.5 Flash agent | 80% |
| G6 / G9 Gemma 26B agent | 57.5% |
| D4 / D5 default, Gemini embeddings | 45% |
| D1 to D3 default, Nomic embeddings | 37.5% |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/reading_vs_search-dark.svg">
  <img alt="Evidence retrieval on the same 16 gold-evidence questions, one bar per published row: Hydrogen agent 100 or 95 percent, Neon 92.5 percent, Gemini 3.8 Flash 85 percent, Gemini 3.5 Flash 80 percent, pooled Gemma 26B agent 57.5 percent, grouped default setups 45 or 37.5 percent." src="figures/reading_vs_search-light.svg">
</picture>


- **Parallel calls are the structural advantage.** Hydrogen made 2 or more calls in 96% of turns (median 6, up to 50). No Gemma run of any size ever made two calls in one turn.
- **Every G1, G3 and G5 run that fell short had already retrieved all the evidence.** Default and small-model runs mostly fell short with evidence missing.
- **Gemini agents prefer BM25** (52 to 70% of searches), but hybrid search made 50 to 76% of first evidence discoveries.
- **Reading is mostly identity checking.** 74% of Vertex `read_chunks` calls started at a paper's first passage (title, authors, year).
- **Small models stop early.** Gemma 4B and 2B answered after exactly one search in 17 and 18 of 33 runs.
- **Six turns is enough.** G1 had seen 100% of gold evidence by turn 6 and 90% by turn 3.
- **The corpus title list is a fixed tax.** Fetched in 93% of Vertex agent runs, it accounts for 14 to 27% of input tokens, including on questions where it cannot help.
- **Many routes, one answer.** Hydrogen's two passes shared only 47% of passages yet scored within 0.04 on average.

The traces also exposed retrieval defects, which led to the search bench.

---

## 7. Hybrid search: the reranker problem

DK's hybrid search takes the top 2k results from semantic search and the top 2k from BM25, merges them, and has a small cross-encoder (Ettin 32M) rescore every candidate. First-stage scores are discarded; there is no rank fusion.

The bench replayed 2,668 unique agent queries from the final run through DK's search on both instances (36,344 searches, 0 errors, almost entirely local). Scored on 971 query and question pairs against gold passages, with paired CIs resampled by question.

| Instance and method | Hit@5 | Hit@20 | MRR@20 | Median latency |
| --- | --- | --- | --- | --- |
| Gemini, semantic only | 0.444 | 0.658 | 0.274 | |
| Gemini, current hybrid (Ettin) | 0.327 | 0.592 | 0.229 | 1,868 ms |
| Gemini, RRF, no reranker | 0.415 | 0.652 | 0.261 | 278 ms |
| Nomic, semantic only | 0.265 | 0.493 | 0.172 | |
| Nomic, current hybrid (Ettin) | 0.327 | 0.577 | 0.231 | 1,442 ms |
| Nomic, RRF, no reranker | 0.287 | 0.574 | 0.190 | 39 ms |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/reranker-dark.svg">
  <img alt="Hit at 5 for semantic search, shipped reranker and RRF: Gemini 44.39, 32.65 and 41.50 percent; Nomic 26.47, 32.65 and 28.73 percent. Reranker and RRF bars include median latency." src="figures/reranker-light.svg">
</picture>


- **The reranker erases Gemini's advantage.** Semantic only, Gemini beats Nomic by 17.9 pts at Hit@5. After the reranker, both score 0.327.
- **RRF restores it:** +8.9 pts Hit@5 over Gemini's current hybrid [+4.2, +13.9], about 6.7x faster.
- **On Nomic, the reranker still helps at the top** (RRF loses 4.1 pts of MRR) but is 37x slower.
- **Semantic weight 2 in RRF** tied semantic-only on Hit@5 and beat weight 1 on MRR (+1.5 [+0.4, +2.5]) while keeping keyword matching, so it was chosen for end-to-end tests.

Is the reranker broken? Mostly no:

- DK's pooling, classification head and tokenizer matched the reference model exactly. Only the int8 ONNX build (made for x86 AVX2) drifted on the Spark's ARM CPU (median Spearman 0.84); fp32 restored parity.
- The correctly run fp32 Ettin-32M scored 13.1 pts below RRF weight 2 at Hit@5, and the larger Ettin-150M 14.6 pts below.
- Both rerankers demoted about 84% of gold passages that semantic search had placed in its top 20.
- DK applies a sigmoid to Ettin's raw logits, so nearly every passage scores 0.96 to 0.99996 and the hybrid confidence cutoffs filter nothing.

The reranker is the wrong tool for this corpus, not a broken one. Details: [`PHASE1_REPORT.md`](PHASE1_REPORT.md).

### End-to-end: does better retrieval improve answers?

| Comparison | Score difference | List recall difference |
| --- | --- | --- |
| RRF vs shipped reranker, BM25 fix held constant (only the fusion changes) | +5.1 [+0.3, +9.8] | +11.4 [+1.0, +23.1] |
| RRF vs the final run's default-mode baseline (D4) | +3.3 [-1.1, +7.9] | +9.8 [+3.2, +16.7] |
| BM25 fix only vs D4 | -1.7 [-4.4, +0.7] | -1.6 [-8.0, +2.7] |

- **Default mode:** the causal estimate is the one-change comparison, +5.1 pts. Against the original baseline the gain is not significant, because the BM25-fix-only arm itself came in 1.7 pts below D4 (day-to-day drift).
- **Agent mode:** RRF tied at the ceiling (0.986 vs 0.984 on 30 matched questions) and ran 11% faster. Agents compensate for weaker retrieval by searching more.
- **A search hint backfired.** Steering agents toward hybrid and semantic search lowered scores by 1.9 pts, with the losses on list questions. BM25 is the right tool for enumerating papers.
- **Two regressions remain unexplained:** one metadata question and one expertise question dropped in every RRF pass. Their answers have not been inspected.

Details: [`PHASE1B_E2E_REPORT.md`](PHASE1B_E2E_REPORT.md), [`PHASE2_DEFAULT_CONFIRM_REPORT.md`](PHASE2_DEFAULT_CONFIRM_REPORT.md).

---

## 8. Defects found and patches

The evaluation found 20 defects and design gaps in DK and its local-model stack. The cleaned patch series is in [`../patches/`](../patches/README.md): core patches (C01 to C09) are general improvements, and experimental patches (X01 to X04) are evaluation switches.

| # | Defect | Effect measured | Patch |
| --- | --- | --- | --- |
| 1 | Per-turn note written into the system instruction breaks Vertex prompt caching | 0 of 70 turns cached; caching cut final-run cost about 63% | C05 |
| 2 | Vertex context window hardcoded at 1M | Transcripts grew to 332k tokens per turn | C01 |
| 3 | Transcript trimming rewrites earlier tool results | Cached share fell from 85% to 1% | Not patched; avoid trimming |
| 4 | No server-side abort | Cancelled runs kept billing | X01 |
| 5 | Local context window fixed at 32k | Gemma 26B agent +7.4 pts at 131k | X02 |
| 6 | node-llama-cpp's Gemma 4 chat format mangles tool calls | Broken output 16 of 18 to 0 of 18 after fix | C04 |
| 7 | No 429 retry for generation calls | Rate-limit bursts interrupted 38 runs; 6 never recovered | Not patched |
| 8 | `GET /search` with many document IDs returns HTTP 431 | Search fails when filtered to many documents | Not patched |
| 9 | BM25 query builder keeps only a to z and 0 to 9 and ORs every token, including the word "or" | Quoted phrases and operators in 62% of agent BM25 calls discarded; accented names never matched | C06 |
| 10 | Search tool description promises literal phrase matching | Agents wrote queries the engine could not run | C06 |
| 11 | Hybrid search has no rank-fusion option | Erases Gemini's embedding advantage | X03 |
| 12 | Sigmoid applied to Ettin's raw logits | Hybrid confidence cutoffs filter nothing | Not patched |
| 13 | int8 Ettin build targets x86 AVX2, drifts on ARM | Spearman 0.84 vs fp32 | Not patched |
| 14 | Hybrid candidate pool is 2 x topK with no floor | Thin pools at small topK | X03 (floor option; tested, not helpful) |
| 15 | Semantic confidence cutoffs fixed across embedding models | Latent: score scales differ | Not patched |
| 16 | `read_chunks` requires the exact 64-character document ID | All 29 read errors were mistyped IDs | Not patched |
| 17 | Out-of-range tool arguments clamped silently | 70% of Gemma 26B searches asked for more than 100 results | C08 |
| 18 | `corpus_details` returns titles only | Title list is 14 to 27% of agent input tokens | Not patched |
| 19 | Passages carry no section labels | Default mode cannot tell reference lists from body text | Not patched |
| 20 | Local provider never issues parallel tool calls | Gemma made one call per turn in every run | Not investigated |

Issue write-ups with reproductions: [`upstream-issues.md`](upstream-issues.md).

---

## 9. Cross-cutting findings

| # | Finding | Evidence |
| --- | --- | --- |
| 1 | Retrieval coverage varies by setup | On the 16 gold-evidence qset_v2 questions, Hydrogen agent retrieved 100% of gold-fact evidence; default mode retrieved 37.5 to 45% |
| 2 | Agent mode is the largest single improvement | +32.6, +30.9 and +13.8 pts over default mode on the same model |
| 3 | Carbon covers more facts than Gemma 26B given the same passages | Round 2 oracle test on v1 q01 to q37 (n=37 questions, two passes each): Carbon 98.0%, Gemma 26B 92.0%; paired difference +6.0 pts [+2.4, +9.8] |
| 4 | Gemini embeddings are far better alone, but the gain depends on how search combines them | +17.9 to +27 pts semantic-only; erased by the reranker; restored by RRF; no gain in agent mode |
| 5 | DK's shipped reranker hurts strong embeddings on this corpus | Phase 1 retrieval; fp32 reference worse still; +5.1 pts default-mode answers with RRF |
| 6 | More passages per answer is the cheapest default-mode gain | 5 to 15 passages: local +15.7 pts |
| 7 | Default mode cannot do lists, counts or catalog questions | 16 to 29% list recall; counts wrong |
| 8 | Default mode presents cited references as collection papers; agent mode does not | Gemma 80 times, agents 0 |
| 9 | Agent cost is a software problem as much as a model problem | Caching broken in stock DK; trimming breaks caching |
| 10 | Six to eight turns is enough for strong agents | Turn ladder; all evidence seen by turn 6 |
| 11 | Small local agents stop searching early | On qset_v2, Gemma 4B and 2B stopped after one search in 17 and 18 of 33 runs; no Gemma run made two calls in one turn |
| 12 | Metadata questions belong in a catalog, not RAG | Cost-guard aborts, runs reading hundreds of passages, answers from model memory |

---

## 10. What was wrong along the way

Several predictions failed when tested. They are recorded because the corrections changed the recommendations.

| Prediction | What the test showed | Consequence |
| --- | --- | --- |
| Semantic-only search beats hybrid with Gemini embeddings (from round 1 passage hit rates) | Lower key-fact recall in all six configurations | Score facts against what the model received, not passage hits |
| Fixing the BM25 query builder would close most of the gap to hybrid | +2.5 pts Hit@5 on operator queries, CI crosses zero; no effect in default mode | Kept as a correctness fix, not a quality lever |
| The reranker specifically demotes front-matter passages | Demotion was general: about 84% of gold passages, front matter and body alike | Pointed at fusion instead of a workaround |
| The reranker code had a bug | Implementation matched the reference; the correct fp32 model ranked worse still | Wrong tool, not a broken one |
| A larger reranker would fix ranking | Ettin-150M was 14.6 pts below RRF at Hit@5 | Size is not the answer |
| Steering agents toward hybrid search would help | -1.9 pts, losses on list questions | Hint dropped from the published patches |
| Gemini embeddings would keep their edge in agent mode | -2.2 pts vs Nomic | Cloud embeddings matter in default mode only |
| Zero invented papers across all setups (coding agent's summary) | True only for list questions | Corrected in the final record |

Two results held up that could have gone the other way: agent mode's large gain survived the judge check (r 0.98 against hand grades), and RRF's default-mode gain survived isolating the fusion change.

---

## 11. Recommendations

These assume the core patches (caching fix, context window) and, for local agent mode, the Gemma 4 chat-format fix. Without the caching fix, agent mode costs 3 to 5 times more than quoted here.

**Cloud models allowed, best quality**
- Agent mode with Gemini 4 Hydrogen, 8,192 thinking tokens, 15 results per search.
- Nomic embeddings: they tie Gemini in agent mode and keep the library on the machine (only the passages used in each answer go to the cloud).
- Turn cap of 6 to 8 and a per-question cost guard.
- Expected: 97 to 99% on hard questions, about $0.60 a question, about 2 minutes median.

**Quick lookups or a tight budget**
- Default mode with Hydrogen, 15 passages, Gemini embeddings and RRF at semantic weight 2: about $0.03 a question and 20 to 30 seconds. Close to agent mode on claim checks and single-paper lookups; cannot do lists or counts.
- Or agent mode with Gemini 3.8 Flash: 92% at $0.29 a question (introductory pricing at the time of testing).

**Fully offline**
- Gemma 4 26B with the chat-format fix, 2,048 thinking tokens, Nomic embeddings with the shipped reranker.
- Agent mode with a 131k local context for list and multi-paper questions (70%, but unstable between runs); default mode with 15 passages for single-paper lookups.
- Do not use Gemma 4B or 2B in agent mode.

**Do not**
- Use Gemini 3.5 Flash: it answered metadata from its own memory as fact.
- Pair Gemini embeddings with DK's shipped cross-encoder reranker.
- Try to fix ranking with a larger reranker or a bigger candidate pool.
- Steer agents away from BM25 with prompt hints.
- Raise the turn cap past 20, or cap the Vertex context below 1M (trimming breaks caching).

**Any deployment**
- Route metadata questions (counts by author, year, venue, citations) to a structured catalog, not RAG.
- Warn users that default mode can present cited references as collection papers.

---

## 12. Limitations

- **One corpus** of academic papers. Other document types may behave differently.
- **Small, hard question set.** 33 questions, written to be hard and heavy on lists. On everyday lookups the agent vs default gap will be smaller. More questions, not more passes, would narrow the intervals.
- **AI-written questions.** Real users will ask differently.
- **A Gemini judge grading Gemini answers**, controlled by fixed checklists and two blinded hand checks.
- **Answer-key changes:** one key corrected after the run; one dataset-release key may be incomplete.
- **Single passes** for several final-run setups.
- **The search bench measures agent phrasing**, and gold passages exist for only 16 questions.
- **Day-to-day drift** of about 1.7 pts between identical default-mode configurations.
- **Costs** are estimates from public list prices in December 2026 and use cached-token pricing on the patched build.

---

## 13. Open directions

- **Metadata catalog tool** with authors, year, venue and short document IDs, so census questions stop running away and agents stop reading front matter.
- **Search-policy skill:** hybrid or semantic for evidence, BM25 for names and enumeration, skip the title list unless needed. The search-hint result shows steering can backfire, so test it.
- **Question-type router** with a 6 to 8 turn cap: metadata to the catalog, lookups to default mode, lists and synthesis to agent mode.
- **429 retry with backoff** on generation calls before multi-user agent use.
- **Better local agents:** parallel tool calls for Gemma 4, a planner and reader split, a stronger local embedder.
- **Upstreaming:** rebase the core patches onto current upstream (see [`../patches/README.md`](../patches/README.md)).

---

## Reproducing

The numbers in this document come from the evaluated build. The published patches provide the evaluated feature set plus later hardening fixes; the full list of differences is in [`../patches/README.md`](../patches/README.md), under "Differences from the Evaluated Build".

**Settings recipe on `core` + `experimental` patches:**
- **Build:** `./scripts/apply-patches.sh --with-experimental` (includes `SEARCH_TOP_K_MAX=50`, hybrid fusion switches, server-side abort, and local context-window sizing).
- **Server environment:**
  - `DK_VERTEX_CONTEXT_WINDOW=1000000` (default).
  - `DK_HYBRID_FUSION=rerank` (default) for the `v2_final` runs (`G1` to `G9`, `D1` to `D5`), or `DK_HYBRID_FUSION=rrf` with `DK_HYBRID_RRF_SEMANTIC_WEIGHT=2` for the Phase 1b / Phase 2 RRF arms (`E1`, `E2`, `F2`).
  - `DK_LOCAL_CONTEXT_WINDOW=131072` for `G9` (unset keeps `'auto'` allocation with compaction capped at `32768`).
  - `DK_LLAMA_GPU=auto` on CUDA hosts.
- **Chat defaults and task budgets:** DK's out-of-the-box UI and harness defaults now match the evaluated build on Vertex Gemini 3+ without parameter overrides: the Vertex provider mirrors upstream Anthropic's fixed output ceiling (`64,000` for chat, `2,048` when `reasoning_budget` is `0` for titles) and omits `temperature` and `topK` on Gemini 3+ models while older Gemini models keep honoring caller settings. Set `rag_top_k: 15`, `agent_max_turns: 20` (agent mode) or `tools_enabled: false` (default mode), and `reasoning_budget: 8192` (`HIGH`) for Hydrogen and Gemini 3.8 Flash (`16384` / `XHIGH` or `8192` for Neon; `2048` for Gemma 4).

**Post-hardening verification:** Re-running Hydrogen agent mode with DK's unmodified UI defaults (`max_tokens: 4096, temperature: 0.2, top_k: 8`, `rag_top_k: 15`, `agent_max_turns: 20`, `reasoning_budget: 8192`) on `v2_11` and `v2_02` at both Core HEAD and Core+Experimental HEAD achieved **`1.00` key-fact score** and **`1.00` extracted recall** on all four runs with **zero `MAX_TOKENS` warnings** and real generated chat titles (matching `eval-snapshot`). On the same builds, `gemini-embedding-2` ingestion succeeded, `text-embedding-005` succeeded on `us-central1` (768 dims) and returned a clean HTTP 404 where unavailable (`locations/us`), `POST /sessions/[id]/abort` returned `404` on unknown sessions and stopped an active run cleanly, and `DK_LOCAL_CONTEXT_WINDOW=4096` with a local model triggered transcript compaction at `contextWindowTokens = 4096`.

**BM25 normalization check (`core/0006`):** The published `C06` patch uses `NFC` normalization instead of the evaluated build's `NFKD` + mark stripping so SQLite FTS5 `porter unicode61` does not break Greek or Hangul indexing. Re-running all 2,668 Phase 1 queries locally with both builders produced **bit-for-bit identical** scores (`Hit@5 = 0.2514`, `Hit@20 = 0.4945` on operator queries; `Hit@5 = 0.2667`, `Hit@20 = 0.5407` overall), confirming the `+2.5 pts` (`+2.49 pts`) Hit@5 operator-query estimate in section 10 holds with zero regression.

The corpus, question set and raw per-question outputs are not distributed. The harness, benchmark and trace-analysis code run against any DK library with your own questions; see [`../eval/qset/SCHEMA.md`](../eval/qset/SCHEMA.md) for the question format.

---

## Appendix: detailed reports

| Report | Covers |
| --- | --- |
| [`FINAL_REPORT.md`](FINAL_REPORT.md) | Final qset_v2 run: all 16 setups, paired comparisons, turn ladder |
| [`PHASE1_REPORT.md`](PHASE1_REPORT.md) | Hybrid search bench: variants, fusion weights, reranker diagnosis |
| [`PHASE1B_E2E_REPORT.md`](PHASE1B_E2E_REPORT.md) | End-to-end tests of RRF and the BM25 fix, search hint arm |
| [`PHASE2_DEFAULT_CONFIRM_REPORT.md`](PHASE2_DEFAULT_CONFIRM_REPORT.md) | Default-mode confirmation isolating the fusion change |
| [`history/round1_report.md`](history/round1_report.md) | Round 1 baseline v1 run across 5 arms and 3 library tiers |
| [`history/round2_followup_report.md`](history/round2_followup_report.md) | Round 2 oracle evidence test, miss attribution, semantic-only test, Gemma diagnosis |
| [`history/round3_report.md`](history/round3_report.md) | Round 3 `rag_top_k` sweep, agent cost controls, Gemma 4 Jinja fix |
| [`history/pilot1_report.md`](history/pilot1_report.md) | Pilot 1 pre-fix baseline: broken caching (0/70 turns), hardcoded 1M context, grader fixes |
| [`history/pilot2_report.md`](history/pilot2_report.md) | Pilot 2 prompt caching, 200k compaction, abort, and small-model agent smoke |
| [`upstream-issues.md`](upstream-issues.md) | Issue drafts with reproductions |
| [`../results/`](../results/) | Aggregate CSVs |

## References

1. Yang et al. CRAG: Comprehensive RAG Benchmark. [arXiv:2406.04744](https://arxiv.org/abs/2406.04744)
2. Tang and Yang. MultiHop-RAG: Benchmarking Retrieval-Augmented Generation for Multi-Hop Queries. [arXiv:2401.15391](https://arxiv.org/abs/2401.15391)
3. Edge et al. From Local to Global: A GraphRAG Approach to Query-Focused Summarization. [arXiv:2404.16130](https://arxiv.org/abs/2404.16130)
4. Barnett et al. Seven Failure Points When Engineering a Retrieval Augmented Generation System. [arXiv:2401.05856](https://arxiv.org/abs/2401.05856)
5. Dasigi et al. QASPER: A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers. [arXiv:2105.03011](https://arxiv.org/abs/2105.03011)
6. Deployable Knowledge. [github.com/Deployable-Knowledge/Deployable-Knowledge](https://github.com/Deployable-Knowledge/Deployable-Knowledge)
