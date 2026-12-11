# Reproducible README figures

From the repository root, create an isolated environment and render both themes:

```sh
python3 -m venv .venv-figs
.venv-figs/bin/python -m pip install -r scripts/figures/requirements.txt
.venv-figs/bin/python scripts/figures/make_figures.py
```

The pinned environment was verified with Python 3.15.0. The script uses the
noninteractive Matplotlib backend and a temporary writable font-cache directory.
No model calls, external data, network access, or corpus files are needed to
regenerate figures after installing the dependencies.

`--theme light` or `--theme dark` renders one theme. The default renders both.
Each of the eight names below produces `docs/figures/<name>-light.svg`,
`<name>-dark.svg`, and matching 1600 × 900 PNG checks. SVG text is converted to
paths. SVG timestamps and identifiers are deterministic. F1 additionally produces
`docs/figures/social-preview.png`, a light 1280 × 640 export with padding to retain
the complete composition without stretching it. Only this PNG is committed;
the other PNGs and `.venv-figs/` are ignored.

| Figure | Name | Measure and denominator |
| --- | --- | --- |
| F1 | `cost_vs_quality` | Corrected key-fact score, published 95% CI, mean cached cost; 33 v2 questions per setup, Neon 32 |
| F2 | `agent_vs_default` | Agent/default question means and published paired difference CI; same 33 v2 questions per model |
| F3 | `reading_vs_search` | Gold-fact evidence retrieved; same 16 gold-evidence v2 questions; one bar per published row, with pooled groups preserved |
| F4 | `reranker` | Hit@5; 971 gold query–question pairs per method and embedding setup; median latency on reranker/RRF |
| F5 | `list_ladder` | Extracted recall on five v2 list questions, with actual required sizes 5, 20, 27, 60, 93 |
| F6 | `group_heatmap` | Corrected key-fact score by group; question count printed on each row |
| F7 | `turn_ladder` | Score and cached/uncached costs on the same seven v2 questions at every turn cap |
| F8 | `agent_behavior` | Share of agent turns with 2+ tool calls; all agent turns in the published final-run trace table |

The script copies `results/runs.csv` in memory, rescoring `v2_33` to 1.00 for
`G1:p2`, `G2:p2`, and `G5:p1`, and excluding `G3:p1:v2_05`. It averages passes
within each question before calculating scores. Excluding the failed Neon run
also brings its mean cached cost to $1.34, matching `docs/EVALUATION.md`.
Raw result CSVs are never edited.

Published post-correction score and paired confidence intervals are extracted
from `docs/FINAL_REPORT.md`, rather than re-estimated from rounded run scores.
The evidence and tool-call bars come from separate tables in
`docs/EVALUATION.md` §6. Before plotting, each documentation-only table is written
to a cited CSV in `results/figure_data/`; each record carries its source section
and line number. Regeneration refreshes those extracts if the cited docs change.
Headline scores, cached costs, intervals, group values, and retrieval metrics are
checked against `EVALUATION.md` at its published precision. Per-question list
recall is checked against `FINAL_REPORT.md` §4, since `EVALUATION.md` does not
print those individual values. Legacy telemetry rungs 30 and 100 are displayed
as their actual required counts, 27 and 93.

No oracle result is plotted. The oracle test used v1 q01–q37 (37 questions,
two passes); final-run figures use v2. F3 and F8 deliberately use separate bars
because their measures have different denominators. F8 includes the seven
setups present in the published trace table; absolute turn counts are not
available there, so its subtitle names the denominator without inventing n.

Every run also writes `figures-report.md` in the repository root with the figure
findings, an exhaustive value table, source references, omissions, and the oracle
and documentation audits. Keep that report uncommitted. Its recorded documentation
edits describe this change; the generator never modifies README.md or docs/*.md.

For visual review, inspect every light/dark PNG and the social preview, including
at 800 pixels wide. Check direct labels, tick spacing, clipping, source lines,
and the reversed blue heatmap ramp. Re-run after any layout or data changes.
