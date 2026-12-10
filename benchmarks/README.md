# Hybrid Search Benchmarks (Research Code)

> **Research-quality code.** These scripts were written to run and analyze the Phase 1, Phase 1b, and Phase 2 retrieval and end-to-end ablations reported in `docs/PHASE1_REPORT.md`, `docs/PHASE1B_E2E_REPORT.md`, and `docs/PHASE2_DEFAULT_CONFIRM_REPORT.md`. They expect externally prepared evaluation artifacts (indexed DK instances, `traces.jsonl`, `gold_chunks.csv`, `questions_v2.jsonl`, and local instance `start.sh`/`stop.sh` wrappers) that are not distributed in this repository.

## Dependencies

Install the harness and benchmark Python packages in a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r benchmarks/requirements.txt
```

The four `.mjs` reranker parity scripts under `hybrid-search/phase1b_e2e/` require Node.js 22 and a built Deployable Knowledge checkout (`DK_APP_DIR`).

## Environment Variables

All paths default to `DK_EVAL_ROOT` (falling back to the current working directory `.` rather than a hardcoded home path):

- `DK_EVAL_ROOT` — root workspace containing `runs/`, `analysis/`, `instances/`, `qset_v2/`, and `cache/`.
- `DK_HARNESS_DIR` — path to `eval/harness` (defaults to this repository's `eval/harness`).
- `DK_EVAL_CONFIG_V2` — path to your v2 harness YAML config (used by end-to-end runners).
- `DK_APP_DIR` — path to the patched Deployable Knowledge checkout (used by `.mjs` parity scripts).
- `DK_CACHE_DIR` / `HF_HOME` — optional cache directories for Transformers.js and Hugging Face reference models.
- `DK_BENCH_PYTHON` — optional Python interpreter path for `run_partC_grid.py` (defaults to `sys.executable`).

## Directory Overview

- `hybrid-search/phase1_bench/` — Retrieval-only grid over `semantic`, `bm25`, `rerank`, `rrf`, and `rrf_rerank` (`bench_search.py`, `run_partC_grid.py`, `score_bench.py`, `build_report.py`).
- `hybrid-search/phase1b_e2e/` — Weighted RRF ablations, cross-encoder fp32/q8 parity checks (`.mjs` + `sentence-transformers`), and Part E end-to-end confirmation scripts.
- `hybrid-search/phase2_default_confirm/` — 4-pass default-mode confirmation runner and report builder (`run_partF.py`, `build_confirm_report.py`).

## Safe Dry-Run / CLI Inspection

You can inspect CLI options without starting any DK instance or making cloud API calls:

```bash
python3 benchmarks/hybrid-search/phase1_bench/bench_search.py --help
python3 benchmarks/hybrid-search/phase1_bench/run_partC_grid.py --help
```
