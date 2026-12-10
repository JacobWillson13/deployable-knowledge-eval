#!/usr/bin/env python3
"""Part C timing check and full 8-config grid orchestrator."""

import argparse
import json
import os
import pathlib
import statistics
import subprocess
import sys
import time
import urllib.parse
import urllib.request

EVAL_ROOT = pathlib.Path(os.environ.get("DK_EVAL_ROOT", ".")).expanduser()
BENCH_DIR = EVAL_ROOT / "runs/phase1_bench"
RAW_DIR = BENCH_DIR / "raw"
QUERIES_PATH = BENCH_DIR / "queries.jsonl"
VENV_PY = pathlib.Path(os.environ.get("DK_BENCH_PYTHON", sys.executable))
BENCH_PY = pathlib.Path(__file__).resolve().parent / "bench_search.py"
CACHE_DIR = EVAL_ROOT / "cache/transformersjs"

INST_DIRS = {
    "gemini": EVAL_ROOT / "instances/eval-gemini",
    "nomic": EVAL_ROOT / "instances/eval-nomic",
}
PORTS = {"gemini": 5192, "nomic": 5191}

# Full 8-config Part C grid (all with Part B BM25 fix on):
# Note: rerank_ettin_floor0 at topK=20 is identical to Part B (already completed).
PART_C_CONFIGS = [
    {
        "name": "rerank_ettin_floor0",
        "fusion": "rerank",
        "reranker": "ettin-32m",
        "floor": 0,
        "already_done_in_partB": True,
    },
    {
        "name": "rerank_ettin_floor50",
        "fusion": "rerank",
        "reranker": "ettin-32m",
        "floor": 50,
    },
    {
        "name": "rerank_msmarco_floor0",
        "fusion": "rerank",
        "reranker": "ms-marco-minilm-l6-v2",
        "floor": 0,
    },
    {
        "name": "rerank_msmarco_floor50",
        "fusion": "rerank",
        "reranker": "ms-marco-minilm-l6-v2",
        "floor": 50,
    },
    {
        "name": "rrf_floor0",
        "fusion": "rrf",
        "reranker": "ettin-32m",
        "floor": 0,
    },
    {
        "name": "rrf_floor50",
        "fusion": "rrf",
        "reranker": "ettin-32m",
        "floor": 50,
    },
    {
        "name": "rrf_rerank_ettin",
        "fusion": "rrf_rerank",
        "reranker": "ettin-32m",
        "floor": 0,
    },
    {
        "name": "rrf_rerank_msmarco",
        "fusion": "rrf_rerank",
        "reranker": "ms-marco-minilm-l6-v2",
        "floor": 0,
    },
]


def restart_instance(inst: str, cfg: dict) -> None:
    d = INST_DIRS[inst]
    subprocess.run([str(d / "stop.sh")], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    env = os.environ.copy()
    env["DK_TRANSFORMERS_CACHE_DIR"] = str(CACHE_DIR)
    env["DK_HYBRID_FUSION"] = cfg["fusion"]
    env["DK_HYBRID_MIN_CANDIDATES"] = str(cfg["floor"])
    env["RAG_CROSS_ENCODER"] = cfg["reranker"]
    subprocess.run([str(d / "start.sh")], env=env, check=True)


def query_once(port: int, query: str, top_k: int = 20) -> tuple[float, int, int, int]:
    qs = urllib.parse.urlencode({"query": query, "topK": str(top_k)})
    url = f"http://127.0.0.1:{port}/search?{qs}"
    t0 = time.monotonic()
    with urllib.request.urlopen(url, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt_ms = (time.monotonic() - t0) * 1000.0
    return dt_ms, len(data.get("semantic", [])), len(data.get("bm25", [])), len(data.get("hybrid", []))


def cmd_time_check() -> None:
    all_qs = [json.loads(l) for l in QUERIES_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    gold_sample = [q for q in all_qs if q["is_gold"]][:10]
    list_sample = [q for q in all_qs if q["is_list"] and not q["is_gold"]][:10]
    sample = gold_sample + list_sample
    warmup_q = all_qs[0]["query"]

    rows = []
    # Gemini overhead over nomic observed in Part B at topK=20: ~450 ms/query
    GEMINI_OVERHEAD_MS = 450.0
    N_QUERIES = 1744

    for cfg in PART_C_CONFIGS:
        restart_instance("nomic", cfg)
        # Warmup (loads vector index + cross-encoder weights, downloads ms-marco on first run)
        w_ms, ws, wb, wh = query_once(PORTS["nomic"], warmup_q, 20)
        times = []
        for q in sample:
            dt_ms, ns, nb, nh = query_once(PORTS["nomic"], q["query"], 20)
            times.append(dt_ms)
        med = statistics.median(times)
        mean = statistics.mean(times)
        # Parallel gemini+nomic wall time is bounded by max(nomic, gemini) ~ mean + GEMINI_OVERHEAD_MS
        est_min_parallel = (N_QUERIES * (mean + GEMINI_OVERHEAD_MS) / 1000.0) / 60.0
        rows.append(
            {
                "config": cfg["name"],
                "already_done": bool(cfg.get("already_done_in_partB")),
                "warmup_ms": round(w_ms, 1),
                "med_ms_nomic": round(med, 1),
                "mean_ms_nomic": round(mean, 1),
                "proj_min_parallel": round(est_min_parallel, 1),
            }
        )
        print(
            f"{cfg['name']:24s} warmup={w_ms:7.0f}ms med={med:6.1f}ms mean={mean:6.1f}ms "
            f"proj_parallel={est_min_parallel:5.1f}m done_in_B={bool(cfg.get('already_done_in_partB'))}",
            flush=True,
        )

    total_all_min = sum(r["proj_min_parallel"] for r in rows)
    total_rem_min = sum(r["proj_min_parallel"] for r in rows if not r["already_done"])
    summary = {
        "n_sample": len(sample),
        "n_queries_per_config": N_QUERIES,
        "gemini_overhead_ms_assumed": GEMINI_OVERHEAD_MS,
        "configs": rows,
        "projected_total_all_8_hours": round(total_all_min / 60.0, 2),
        "projected_remaining_7_hours": round(total_rem_min / 60.0, 2),
    }
    out_path = BENCH_DIR / "partC_timing_check.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nProjected total (all 8 configs): {summary['projected_total_all_8_hours']:.2f} hours")
    print(f"Projected remaining (7 new configs, parallel gemini+nomic): {summary['projected_remaining_7_hours']:.2f} hours")


def cmd_run_grid(args) -> None:
    selected = [c for c in PART_C_CONFIGS if not c.get("already_done_in_partB")]
    if args.only:
        only_set = set(args.only.split(","))
        selected = [c for c in PART_C_CONFIGS if c["name"] in only_set]

    for cfg in selected:
        for inst in ("gemini", "nomic"):
            restart_instance(inst, cfg)
        subprocess.run(
            [
                str(VENV_PY),
                str(BENCH_PY),
                "run",
                "--part",
                "partC",
                "--config",
                cfg["name"],
                "--subset",
                "gold_list",
                "--top-k",
                "20",
                "--instances",
                "gemini,nomic",
                "--out-dir",
                str(RAW_DIR),
            ],
            check=True,
        )


def cmd_run_top50_list() -> None:
    top50_configs = [
        {"name": "current_top50_list", "fusion": "rerank", "reranker": "ettin-32m", "floor": 0},
        {"name": "rrf_top50_list", "fusion": "rrf", "reranker": "ettin-32m", "floor": 0},
    ]
    for cfg in top50_configs:
        for inst in ("gemini", "nomic"):
            restart_instance(inst, cfg)
        subprocess.run(
            [
                str(VENV_PY),
                str(BENCH_PY),
                "run",
                "--part",
                "partC_top50",
                "--config",
                cfg["name"],
                "--subset",
                "list",
                "--top-k",
                "50",
                "--instances",
                "gemini,nomic",
                "--out-dir",
                str(RAW_DIR),
            ],
            check=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("time-check")
    p_run = sub.add_parser("run-grid")
    p_run.add_argument("--only", default=None)
    sub.add_parser("run-top50-list")
    args = ap.parse_args()
    if args.cmd == "time-check":
        cmd_time_check()
    elif args.cmd == "run-top50-list":
        cmd_run_top50_list()
    else:
        cmd_run_grid(args)


if __name__ == "__main__":
    main()
