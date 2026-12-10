# Agent Trace Analysis Scripts

Scripts for analyzing multi-turn agent tool-calling traces (`traces.jsonl`), run telemetry (`runs.csv`), and gold-chunk retrieval labels (`gold_chunks.csv`) from the v2 evaluation.

> **Data availability:** Raw trace files (`traces.jsonl`) and corpus-derived `gold_chunks.csv` are **not distributed** in this repository because they contain excerpts from the evaluated corpus of about 520 publicly available academic research papers (not redistributed). The sanitized aggregate run telemetry table is included at `../../results/runs.csv`.

## Expected Local Layout

To run these scripts against your own evaluation outputs, create a local `data/` directory (gitignored) containing:

- `data/runs.csv` — per-run telemetry table
- `data/traces.jsonl` — per-run tool-call and turn traces
- `data/gold_chunks.csv` — mapping from question IDs to gold source chunk IDs

## Execution Order

Run from this directory (`analysis/trace/`):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install pandas numpy scipy

python3 scripts/01_validate.py
python3 scripts/02_behavior.py
python3 scripts/03_probe.py
python3 scripts/04_gold.py         # caches out/search_calls_gold.pkl for scripts 05-07
python3 scripts/05_cost_fail.py
python3 scripts/06_variance_small.py
python3 scripts/07_counterfactual.py
```
