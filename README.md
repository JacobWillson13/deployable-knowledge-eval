# What actually moves RAG quality: a 674-run evaluation of Deployable Knowledge

![Upstream: Deployable Knowledge v1.1.1](https://img.shields.io/badge/upstream-Deployable%20Knowledge%20v1.1.1-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Most of the differences in quality and cost came from how the app searched, not which model answered.** Agents that searched well retrieved every piece of evidence. The app's own reranker erased the advantage of better embeddings. And the biggest cost driver was a prompt-caching bug, not model pricing.

This repository evaluates [Deployable Knowledge](https://github.com/Deployable-Knowledge/Deployable-Knowledge) (DK), an open-source document question-answering app, across local models (Gemma 4, Nomic embeddings) and Vertex AI models (Gemini), in both single-search and agent modes. It includes the evaluation harness, the search bench, the patches that made the comparison possible, and the 20 defects the evaluation found.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/cost_vs_quality-dark.svg">
  <img alt="Cost per question versus key-fact score for 14 setups. Hydrogen in agent mode scores 97 to 99 percent at about 60 cents per question; default-mode setups score 43.5 to 64.4 percent; local setups cost nothing and score 39.1 to 70.2 percent." src="docs/figures/cost_vs_quality-light.svg">
</picture>

## Findings

| # | Finding | Evidence |
| --- | --- | --- |
| 1 | The best answers came from models that searched well | Hydrogen agents retrieved the evidence for 95 to 100% of gold facts; single-search default mode found 37.5 to 45% |
| 2 | DK's shipped reranker erased the advantage of better embeddings | Gemini Hit@5 fell from 44.4% (semantic) to 32.7% after reranking; rank fusion restored 41.5% and ran 6.7x faster |
| 3 | Once agents search, local embeddings tie cloud ones | Gemini minus Nomic embeddings in agent mode: -2.2 pts [-5.6, 0.0] |
| 4 | Agent cost was a software bug, not model pricing | Broken prompt caching in stock DK; fixing it cut agent cost about 63%. Six turns scored as well as 40 |
| 5 | Agent mode is not always worth it | Default mode came within 5 pts on claim checks and beat agent mode on metadata at about 1/20 the cost; Gemma 4B and 2B scored lower as agents than in default mode |

Brackets are 95% paired bootstrap confidence intervals over questions. The full story, including every prediction that turned out wrong, is in **[docs/EVALUATION.md](docs/EVALUATION.md)**.

## What I did

- **Built a native Vertex AI provider for DK** (Gemini chat with thought signatures, Gemini embeddings, token usage tracking), plus CUDA support for local models on an NVIDIA DGX Spark.
- **Designed a 33-question adversarial question set** aimed at known RAG failure modes (list questions up to 93 papers, near-duplicate studies, false premises, out-of-text metadata), with answer keys checked by a keyword sweep, a blind second annotator, and a fact-level key audit.
- **Ran 674 graded answers across 16 setups**, validated the LLM judge against 48 blinded hand grades (Pearson r 0.98), and reported paired bootstrap intervals throughout.
- **Traced 12,612 agent tool calls and replayed 36,344 searches** to find out why the winning agents win. That work exposed 20 defects in DK and its local-model stack; 10 are fixed here in a reviewed, per-commit-tested series of 13 patches.

## 1. The best answers came from models that searched well

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/reading_vs_search-dark.svg">
  <img alt="Bar chart of the share of gold key facts whose evidence passage each setup retrieved, on 16 gold-evidence questions: Hydrogen agent 100 percent, other Vertex agents 80 to 95 percent, Gemma 26B agent 57.5 percent, default mode 37.5 to 45 percent." src="docs/figures/reading_vs_search-light.svg">
</picture>

Every strong-agent run that fell short had already retrieved all the evidence; its misses happened after reading. Default-mode and small-model runs mostly fell short with evidence missing. The difference is how the agents search: Hydrogen made two or more tool calls in 96% of its turns, while no Gemma run ever made two calls in one turn. Same model, agent mode added 14 to 33 points over single-search default mode.

## 2. The shipped reranker erased the embedding advantage

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/reranker-dark.svg">
  <img alt="Grouped bar chart of Hit at 5 for Gemini and Nomic embeddings under three search methods. Gemini: semantic 44.39 percent, shipped reranker 32.65 percent, RRF 41.50 percent. Nomic: semantic 26.47 percent, shipped reranker 32.65 percent, RRF 28.73 percent." src="docs/figures/reranker-light.svg">
</picture>

DK's hybrid search rescores every candidate with a small cross-encoder. On this corpus it pulled both embedding models to the same score, demoting about 84% of the gold passages semantic search had ranked in its top 20. It was not a bug: the implementation matched the reference model exactly, and a larger reranker did worse. Reciprocal rank fusion restored Gemini's lead, and in end-to-end tests that changed only the fusion step, default-mode answers improved by 5.1 points [+0.3, +9.8].

## 3. Once agents search, local embeddings tie cloud ones

In single-search mode, Gemini embeddings beat Nomic by 18 to 27 points on semantic retrieval. In agent mode the difference disappeared (-2.2 pts [-5.6, 0.0]), because the agent searches repeatedly and BM25 does much of the work. That has a practical consequence: with local embeddings, the document library never leaves the machine, and only the passages used in each answer go to the cloud model.

## 4. Agent cost was a software bug

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/turn_ladder-dark.svg">
  <img alt="Two panels for Hydrogen agent on seven list questions. Left: key-fact score 97.6, 96.7 and 92.9 percent at 6, 20 and 40 turns. Right: cost per question cached 0.73, 0.79 and 1.31 dollars versus uncached 1.32, 3.41 and 4.46 dollars." src="docs/figures/turn_ladder-light.svg">
</picture>

Early pilots billed agent mode at $7 to $11 per question. Token tracking traced it to DK rewriting the system prompt every turn, which broke Vertex prompt caching (0 of 70 turns cached), plus a hardcoded context window and no server-side abort. Fixing those cut agent cost by about 63%. More turns did not buy quality: 6 turns scored as well as 40 at a fraction of the cost.

## 5. Agent mode is not always worth it

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/group_heatmap-dark.svg">
  <img alt="Heatmap of key-fact score by question group for six setups. Vertex agents score 95 to 100 percent on most groups; default modes score 8 to 92 percent; on metadata questions Hydrogen default scores 92 percent versus 83 percent for Hydrogen agent." src="docs/figures/group_heatmap-light.svg">
</picture>

Agent mode won every question group except metadata, where single-search Hydrogen scored 92% against 83% for the agent, at about 1/20 the cost ($0.03 vs $0.67 per question). On claim checks it came within 5 points. And agent mode is only as good as the model driving it: Gemma 4B and 2B stopped after one search in about half their runs and scored lower as agents (44.0% and 39.1%) than in default mode (47.6% and 43.5%). The case is for routing by question type, not switching tools on everywhere.

More figures, including list recall by list size and the full agent vs default comparison, are in [docs/EVALUATION.md](docs/EVALUATION.md).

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
- **The study changed course as results came in**, from a five-arm model comparison to a search-system study. Each stage is documented in [docs/EVALUATION.md](docs/EVALUATION.md).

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
| [`scripts/`](scripts/) | `apply-patches.sh`, and [`scripts/figures/`](scripts/figures/README.md) to regenerate every figure from `results/` |
| [`deploy/`](deploy/) | systemd unit, service settings, CUDA build notes, DGX Spark install guide |
| [`eval/harness/`](eval/harness/) | Evaluation harness: runner, grader, judge, cost guards, reporters |
| [`eval/qset/`](eval/qset/SCHEMA.md) | Question schema, builder and review tools, illustrative examples on public arXiv papers |
| [`benchmarks/hybrid-search/`](benchmarks/hybrid-search/) | Search bench and end-to-end retrieval tests (research-quality code) |
| [`analysis/trace/`](analysis/trace/) | Agent trace analysis scripts |
| [`results/`](results/) | Aggregate results as CSV |
| [`docs/`](docs/EVALUATION.md) | Full evaluation narrative, run reports, history, upstream issue drafts |

## Using the patches

```sh
git clone https://github.com/JacobWillson13/deployable-knowledge-eval
cd deployable-knowledge-eval
# Choose one command below; each requires a fresh target directory.
./scripts/apply-patches.sh                       # core patches on upstream v1.1.1
./scripts/apply-patches.sh --with-experimental   # plus the evaluation switches
```

The script creates `./Deployable-Knowledge/`; build there with `cd Deployable-Knowledge && npm ci && npm run build`. `git am` needs `user.name` and `user.email` set in Git. [`patches/README.md`](patches/README.md) lists every patch, its environment variables, and how the published series differs from the build the evaluation ran on. The settings needed to reproduce the evaluated configuration are in the Reproducing section of [docs/EVALUATION.md](docs/EVALUATION.md#reproducing).

The corpus, questions and raw per-question outputs are not distributed. The harness, search bench and trace scripts run against any DK library with your own questions.

## Limitations

One corpus of academic papers, 33 questions written to be hard (list questions are overrepresented, which widens the agent vs default gap), AI-written questions, and a Gemini judge controlled by fixed checklists and blinded hand checks. Costs are estimates from public list prices in December 2026. See [docs/EVALUATION.md](docs/EVALUATION.md#12-limitations) for the full list.

## License and credits

Patches modify [Deployable Knowledge](https://github.com/Deployable-Knowledge/Deployable-Knowledge), MIT licensed; see [UPSTREAM.md](UPSTREAM.md). Everything else in this repository is under the [LICENSE](LICENSE) file.

Built by Jacob Willson ([GitHub](https://github.com/JacobWillson13)).
