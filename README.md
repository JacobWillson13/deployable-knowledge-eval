# Agentic RAG vs single-shot retrieval: evaluating Deployable Knowledge on local and cloud models

**Letting the model search on its own mattered far more than which model answered.** This repository is a 674-run evaluation of [Deployable Knowledge](https://github.com/Deployable-Knowledge/Deployable-Knowledge) (DK), an open-source document question-answering app, comparing local models with Vertex AI Gemini models across default (single-search) and agent (tool-using) retrieval. It also includes the patches that made the comparison possible and the 20 defects the evaluation found.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/cost_vs_quality-dark.svg">
  <img alt="Cost per question versus key-fact score for 14 setups. Hydrogen in agent mode scores 97 to 99 percent at about 60 cents per question; default-mode setups score 43.5 to 64.4 percent; local setups cost nothing and score 39.1 to 70.2 percent." src="docs/figures/cost_vs_quality-light.svg">
</picture>

## Results at a glance

| Finding | Evidence |
| --- | --- |
| Agent mode is the largest single improvement | Same model, agent vs default: +32.6 pts (Gemini 4 Hydrogen), +30.9 (Gemini 3.8 Flash), +13.8 (Gemma 4 26B) |
| Best configuration | Hydrogen in agent mode: 97 to 99% key-fact score on 33 hard questions, 99%+ list recall, about $0.60 per question |
| Retrieval is the bottleneck | Hydrogen agents retrieved the evidence for 95 to 100% of gold facts; default mode found 37.5 to 45% |
| DK's shipped reranker hurts strong embeddings | Rank fusion (RRF) instead of the cross-encoder: +5.1 pts default-mode answers [+0.3, +9.8], +11.4 pts list recall, about 6.7x faster search |
| Agent cost is a software problem | Stock DK broke Vertex prompt caching; the fix cut agent-mode cost by about 63% at list prices |
| Small local models stop searching early | Gemma 4B and 2B answered after one search in 17 and 18 of 33 runs; no Gemma run ever made two tool calls in one turn |

Brackets are 95% paired bootstrap confidence intervals over questions. The full story, from the first round to the final run, is in **[docs/EVALUATION.md](docs/EVALUATION.md)**.

## What I did

- **Built a native Vertex AI provider for DK** (Gemini chat with thought signatures, Gemini embeddings, token usage tracking), plus CUDA support for local models on an NVIDIA DGX Spark.
- **Designed a 33-question adversarial question set** aimed at known RAG failure modes (list questions up to 93 papers, near-duplicate studies, false premises, out-of-text metadata), with answer keys checked by a keyword sweep, a blind second annotator, and a fact-level key audit.
- **Ran 674 graded answers across 16 setups**, validated the LLM judge against 48 blinded hand grades (Pearson r 0.98), and reported paired bootstrap intervals throughout.
- **Traced 12,612 agent tool calls and replayed 36,344 searches** to find out why the winning agents win, which exposed 20 defects in DK and its local-model stack. 10 are fixed here in a reviewed, per-commit-tested series of 13 patches.

## Key findings

### Agent mode beats model choice

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/agent_vs_default-dark.svg">
  <img alt="Dumbbell chart of default-mode versus agent-mode key-fact score for three models: Hydrogen 64.4 to 97.0 percent, Gemini 3.8 Flash 61.3 to 92.2 percent, Gemma 26B 49.0 to 62.8 percent." src="docs/figures/agent_vs_default-light.svg">
</picture>

In default mode DK runs one search and hands the top passages to the model. In agent mode the model decides what to search for, how often, and what to read in full. The same model gains 14 to 33 points from that change.

### The gap is search, not reading

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/reading_vs_search-dark.svg">
  <img alt="Bar chart of the share of gold key facts whose evidence passage each published setup row retrieved (including pooled groups), on 16 gold-evidence questions: Hydrogen agent 100 percent, other Vertex agents 80 to 95 percent, Gemma 26B agent 57.5 percent, default mode 37.5 to 45 percent." src="docs/figures/reading_vs_search-light.svg">
</picture>

Every strong-agent run that fell short had already retrieved all the evidence. Default-mode and small-model runs mostly fell short with evidence missing. The winning agents issue searches in parallel: Hydrogen made two or more tool calls in 96% of its turns.

### DK's reranker erases the embedding advantage

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/reranker-dark.svg">
  <img alt="Grouped bar chart of Hit at 5 for Gemini and Nomic embeddings under three search methods. Gemini: semantic 44.39 percent, shipped reranker 32.65 percent, RRF 41.50 percent. Nomic: semantic 26.47 percent, shipped reranker 32.65 percent, RRF 28.73 percent." src="docs/figures/reranker-light.svg">
</picture>

On semantic search alone, Gemini embeddings beat Nomic by 17.9 points at Hit@5. DK's hybrid search reranks every candidate with a small cross-encoder, which brings both to the same score. Replacing the reranker with reciprocal rank fusion restores Gemini's lead and runs about 6.7 times faster. In end-to-end tests that isolated the change, default-mode answers improved by 5.1 points.

More figures (list recall by list size, scores by question group, turn caps, tool-call behavior) are in [docs/EVALUATION.md](docs/EVALUATION.md).

## How the evaluation works

```mermaid
flowchart LR
    C["~520 public research papers<br/>37,382 passages"] --> N["DK instance<br/>Nomic embeddings"]
    C --> G["DK instance<br/>Gemini embeddings"]
    Q["33 adversarial questions<br/>verified answer keys"] --> H
    N --> H["Python harness<br/>16 setups, 674 runs<br/>cost and time guards"]
    G --> H
    H --> J["Blind LLM judge<br/>checked against 48 hand grades"]
    J --> S["Paired bootstrap CIs"]
    H --> T["Trace analysis<br/>12,612 tool calls"]
    T --> B["Search bench<br/>36,344 replayed searches"]
    B --> E["End-to-end confirmation"]
```

- **Two identical DK instances** hold the same 37,382 passages and differ only in embedding model, so embedding comparisons are clean.
- **Deterministic passage IDs** let every answer-key fact cite its exact source passage in advance.
- **Grading** is the share of checklist key facts covered, judged blind by a model that was never under test. List questions also report recall over distinct works and count invented papers.
- **Statistics** are paired comparisons with question-clustered bootstrap intervals (2,000 resamples). Default mode turned out near-deterministic, so the effective sample size is the number of questions.
- **The study evolved in eight stages**, from a five-arm model comparison to a search-system study. Each stage, and every prediction that turned out wrong, is documented in [docs/EVALUATION.md](docs/EVALUATION.md).

A separate oracle test, on the earlier 37-question v1 set (two passes per model), handed each model the correct passages directly. Key-fact coverage was Gemma 2B 85.5%, Gemma 4B 91.8%, Gemma 26B 92.0%, Gemini 4 Neon 97.5% and Gemini 4 Carbon 98.0%. Those scores are comparable only with each other, not with the v2 results above.

## Recommendations

| Situation | Setup | Expected on hard questions |
| --- | --- | --- |
| Cloud allowed, best quality | Hydrogen agent mode, Nomic embeddings, 6 to 8 turn cap, per-question cost guard | 97 to 99%, about $0.60 and 2 minutes per question |
| Quick lookups or tight budget | Hydrogen default mode, 15 passages, Gemini embeddings with RRF | About $0.03 and 20 to 30 seconds; strong on lookups and claim checks, weak on lists |
| Budget agent | Gemini 3.8 Flash agent mode | 92% at $0.29 per question |
| Fully offline | Gemma 4 26B with the chat-format fix and a 131k context, agent mode for lists, default mode with 15 passages for lookups | 70% in agent mode, unstable between runs |

Avoid Gemini 3.5 Flash (it stated metadata from its own memory as fact), avoid pairing Gemini embeddings with DK's shipped reranker, and route catalog questions (counts by author, year or venue) to structured metadata rather than RAG.

## Repository layout

| Path | Contents |
| --- | --- |
| [`patches/`](patches/README.md) | Patch series for upstream DK v1.1.1: `core/` (general improvements) and `experimental/` (evaluation switches) |
| [`scripts/`](scripts/) | `apply-patches.sh` to apply the series to a fresh upstream clone |
| [`deploy/`](deploy/) | systemd unit, service settings, CUDA build notes, DGX Spark install guide |
| [`eval/harness/`](eval/harness/) | Evaluation harness: runner, grader, judge, cost guards, reporters |
| [`eval/qset/`](eval/qset/SCHEMA.md) | Question schema, builder and review tools, illustrative examples on public arXiv papers |
| [`benchmarks/hybrid-search/`](benchmarks/hybrid-search/) | Search bench and end-to-end retrieval tests (research-quality code) |
| [`analysis/trace/`](analysis/trace/) | Agent trace analysis scripts |
| [`results/`](results/) | Aggregate results as CSV |
| [`scripts/figures/`](scripts/figures/README.md) | Script that regenerates every figure from `results/` |
| [`docs/`](docs/EVALUATION.md) | Full evaluation narrative, run reports, history, upstream issue drafts |

## Using the patches

```sh
git clone https://github.com/JacobWillson13/deployable-knowledge-eval
cd deployable-knowledge-eval
# Choose one command below; each requires a fresh target directory.
./scripts/apply-patches.sh                       # core patches on upstream v1.1.1
./scripts/apply-patches.sh --with-experimental   # plus the evaluation switches
```

The script creates `./Deployable-Knowledge/`; build there using `cd Deployable-Knowledge && npm ci && npm run build`.

Then build and run DK as upstream documents. [`patches/README.md`](patches/README.md) lists every patch, its environment variables, and how the published series differs from the build the evaluation ran on. The settings needed to reproduce the evaluated configuration are in the Reproducing section of [docs/EVALUATION.md](docs/EVALUATION.md#reproducing).

The corpus, questions and raw per-question outputs are not distributed. The harness, search bench and trace scripts run against any DK library with your own questions.

## Limitations

One corpus of academic papers, 33 questions written to be hard (list questions are overrepresented, which widens the agent vs default gap), AI-written questions, and a Gemini judge controlled by fixed checklists and blinded hand checks. Costs are estimates from public list prices in December 2026. See [docs/EVALUATION.md](docs/EVALUATION.md#12-limitations) for the full list.

## License and credits

Patches modify [Deployable Knowledge](https://github.com/Deployable-Knowledge/Deployable-Knowledge), MIT licensed; see [UPSTREAM.md](UPSTREAM.md). Everything else in this repository is under the [LICENSE](LICENSE) file.

Built by Jacob Willson ([GitHub](https://github.com/JacobWillson13)).
