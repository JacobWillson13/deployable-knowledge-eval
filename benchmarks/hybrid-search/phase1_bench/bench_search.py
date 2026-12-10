#!/usr/bin/env python3
"""Phase 1 hybrid search benchmark runner for DK eval instances."""

import argparse
import concurrent.futures
import csv
import json
import os
import pathlib
import re
import statistics
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

EVAL_ROOT = pathlib.Path(os.environ.get("DK_EVAL_ROOT", ".")).expanduser()
TRACES_PATH = EVAL_ROOT / "analysis/traces.jsonl"
GOLD_PATH = EVAL_ROOT / "analysis/gold_chunks.csv"
BENCH_DIR = EVAL_ROOT / "runs/phase1_bench"
STATUS_PATH = BENCH_DIR / "STATUS.txt"
QUERIES_PATH = BENCH_DIR / "queries.jsonl"

PORTS = {
    "gemini": 5192,
    "nomic": 5191,
}
LOG_PATHS = {
    "gemini": EVAL_ROOT / "instances/eval-gemini/logs/app.jsonl",
    "nomic": EVAL_ROOT / "instances/eval-nomic/logs/app.jsonl",
}
LIST_QIDS = {"v2_01", "v2_02", "v2_03", "v2_04", "v2_05", "v2_20"}
BM25_OPS_RE = re.compile(r'"|\b(?:OR|AND)\b')

# Conservative Gemini Embedding 2 price per 1M input tokens (USD) for cap guard.
VERTEX_EMBED_USD_PER_M = 0.20
# User-set safety cap (USD); override via DK_SPEND_CAP_USD.
VERTEX_CAP_USD = float(os.environ.get("DK_SPEND_CAP_USD", "10.0"))

status_lock = threading.Lock()


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def append_status(line: str) -> None:
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    with status_lock:
        with STATUS_PATH.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()


def read_vertex_embed_tokens_since(log_path: pathlib.Path, start_iso: str) -> tuple[int, int]:
    """Return (batch_count, input_tokens) logged in app*.jsonl at or after start_iso."""
    log_dir = log_path.parent
    if not log_dir.exists():
        return 0, 0
    batches = 0
    tokens = 0
    for p in sorted(log_dir.glob("app*.jsonl")):
        with p.open("rb") as f:
            for raw in f:
                if b"Vertex embedding batch completed" not in raw:
                    continue
                try:
                    rec = json.loads(raw.decode("utf-8", errors="ignore"))
                    ts = rec.get("time") or ""
                    if ts < start_iso:
                        continue
                    fields = rec.get("fields") or {}
                    tokens += int(fields.get("inputTokens") or 0)
                    batches += 1
                except Exception:
                    continue
    return batches, tokens


def cmd_extract() -> None:
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    gold_qids = set()
    with GOLD_PATH.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            gold_qids.add(row["question_id"])

    by_query: dict[str, dict] = {}
    with TRACES_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("tool_name") != "search":
                continue
            q = rec.get("query")
            if not isinstance(q, str) or not q.strip():
                continue
            entry = by_query.get(q)
            if entry is None:
                entry = {
                    "query": q,
                    "occurrences": [],
                    "question_ids": set(),
                    "setups": set(),
                    "search_types": set(),
                    "_occ_seen": set(),
                }
                by_query[q] = entry
            qid = rec["question_id"]
            setup = rec["setup"]
            stype = rec.get("search_type") or "default"
            entry["question_ids"].add(qid)
            entry["setups"].add(setup)
            entry["search_types"].add(stype)
            occ_key = (qid, setup, stype)
            if occ_key not in entry["_occ_seen"]:
                entry["_occ_seen"].add(occ_key)
                entry["occurrences"].append(
                    {"question_id": qid, "setup": setup, "search_type": stype}
                )

    items = list(by_query.values())
    # Deterministic order: primary question_id, then query text
    items.sort(key=lambda x: (sorted(x["question_ids"])[0], x["query"]))

    with QUERIES_PATH.open("w", encoding="utf-8") as out:
        for idx, item in enumerate(items):
            qids = sorted(item["question_ids"])
            row = {
                "query_id": f"q_{idx:04d}",
                "query": item["query"],
                "question_id": qids[0],
                "question_ids": qids,
                "setups": sorted(item["setups"]),
                "search_types": sorted(item["search_types"]),
                "occurrences": item["occurrences"],
                "is_gold": any(qid in gold_qids for qid in qids),
                "is_list": any(qid in LIST_QIDS for qid in qids),
                "has_bm25_ops": bool(BM25_OPS_RE.search(item["query"])),
            }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")

    n_gold = sum(1 for x in items if any(q in gold_qids for q in x["question_ids"]))
    n_list = sum(1 for x in items if any(q in LIST_QIDS for q in x["question_ids"]))
    n_union = sum(
        1
        for x in items
        if any(q in gold_qids or q in LIST_QIDS for q in x["question_ids"])
    )
    n_ops = sum(1 for x in items if BM25_OPS_RE.search(x["query"]))
    print(
        f"Extracted {len(items)} unique queries to {QUERIES_PATH} "
        f"(gold={n_gold}, list={n_list}, gold_or_list={n_union}, bm25_ops={n_ops})"
    )


def fetch_search(port: int, query: str, top_k: int, timeout_s: float = 120.0) -> tuple[dict | None, float, str | None]:
    qs = urllib.parse.urlencode({"query": query, "topK": str(top_k)})
    url = f"http://127.0.0.1:{port}/search?{qs}"
    last_err = None
    for attempt in range(2):
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(url, timeout=timeout_s) as resp:
                body = resp.read().decode("utf-8")
            dt_ms = (time.monotonic() - t0) * 1000.0
            data = json.loads(body)
            return data, dt_ms, None
        except Exception as exc:
            dt_ms = (time.monotonic() - t0) * 1000.0
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt == 0:
                time.sleep(1.0)
    return None, dt_ms, last_err


def compact_hits(items: list[dict] | None) -> list[list[str]]:
    if not items:
        return []
    return [[it.get("chunkId", ""), it.get("documentId", "")] for it in items]


def run_instance(
    part: str,
    config: str,
    inst: str,
    queries: list[dict],
    top_k: int,
    out_dir: pathlib.Path,
) -> dict:
    port = PORTS[inst]
    out_path = out_dir / f"{part}_{config}_{inst}.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)

    done_ids: set[str] = set()
    existing_errors = 0
    existing_latencies: list[float] = []
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    done_ids.add(rec["query_id"])
                    if rec.get("error"):
                        existing_errors += 1
                    elif rec.get("latency_ms") is not None:
                        existing_latencies.append(float(rec["latency_ms"]))
                except Exception:
                    continue

    total = len(queries)
    done = len(done_ids)
    errors = existing_errors
    latencies = list(existing_latencies)

    log_path = LOG_PATHS[inst]
    start_iso = utc_now()

    if done == total:
        med = round(statistics.median(latencies), 1) if latencies else 0.0
        append_status(
            f"{utc_now()} part={part} instance={inst} config={config} done={done}/{total} errors={errors} med_ms={med} (resumed_complete)"
        )
        return {"instance": inst, "done": done, "total": total, "errors": errors, "med_ms": med, "embed_tokens": 0}

    with out_path.open("a", encoding="utf-8") as out_f:
        for q in queries:
            qid = q["query_id"]
            if qid in done_ids:
                continue
            data, dt_ms, err = fetch_search(port, q["query"], top_k)
            if err is not None or data is None:
                errors += 1
                rec = {
                    "query_id": qid,
                    "query": q["query"],
                    "latency_ms": round(dt_ms, 2),
                    "error": err or "empty_response",
                    "semantic": [],
                    "bm25": [],
                    "hybrid": [],
                }
            else:
                latencies.append(dt_ms)
                rec = {
                    "query_id": qid,
                    "query": q["query"],
                    "latency_ms": round(dt_ms, 2),
                    "error": None,
                    "semantic": compact_hits(data.get("semantic")),
                    "bm25": compact_hits(data.get("bm25")),
                    "hybrid": compact_hits(data.get("hybrid")),
                }
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_f.flush()
            done += 1

            if done % 250 == 0 or done == total:
                med = round(statistics.median(latencies), 1) if latencies else 0.0
                extra = ""
                if inst == "gemini":
                    _, tok = read_vertex_embed_tokens_since(log_path, start_iso)
                    usd = tok * VERTEX_EMBED_USD_PER_M / 1_000_000.0
                    extra = f" embed_tok={tok} est_usd={usd:.4f}"
                    if usd >= VERTEX_CAP_USD:
                        append_status(
                            f"{utc_now()} part={part} instance={inst} config={config} done={done}/{total} errors={errors} ABORT_VERTEX_CAP{extra}"
                        )
                        raise RuntimeError(f"Vertex cap ${VERTEX_CAP_USD} reached: ${usd:.4f}")
                append_status(
                    f"{utc_now()} part={part} instance={inst} config={config} done={done}/{total} errors={errors} med_ms={med}{extra}"
                )

    med = round(statistics.median(latencies), 1) if latencies else 0.0
    _, embed_tok = read_vertex_embed_tokens_since(log_path, start_iso) if inst == "gemini" else (0, 0)
    return {
        "instance": inst,
        "done": done,
        "total": total,
        "errors": errors,
        "med_ms": med,
        "embed_tokens": embed_tok,
    }


def cmd_run(args) -> None:
    if not QUERIES_PATH.exists():
        cmd_extract()

    all_queries = [json.loads(l) for l in QUERIES_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.subset == "gold_list":
        queries = [q for q in all_queries if q["is_gold"] or q["is_list"]]
    elif args.subset == "gold":
        queries = [q for q in all_queries if q["is_gold"]]
    elif args.subset == "list":
        queries = [q for q in all_queries if q["is_list"]]
    else:
        queries = all_queries

    out_dir = pathlib.Path(args.out_dir)
    instances = [x.strip() for x in args.instances.split(",") if x.strip()]

    append_status(
        f"{utc_now()} part={args.part} instance={','.join(instances)} config={args.config} START total={len(queries)} topK={args.top_k}"
    )

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(instances)) as ex:
        futs = {
            ex.submit(run_instance, args.part, args.config, inst, queries, args.top_k, out_dir): inst
            for inst in instances
        }
        for fut in concurrent.futures.as_completed(futs):
            inst = futs[fut]
            try:
                results.append(fut.result())
            except Exception as exc:
                append_status(
                    f"{utc_now()} part={args.part} instance={inst} config={args.config} FAILED err={exc}"
                )
                raise

    summary_path = out_dir / f"{args.part}_{args.config}_meta.json"
    summary_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("extract")

    p_run = sub.add_parser("run")
    p_run.add_argument("--part", required=True)
    p_run.add_argument("--config", required=True)
    p_run.add_argument("--subset", choices=["all", "gold_list", "gold", "list"], default="all")
    p_run.add_argument("--top-k", type=int, default=50)
    p_run.add_argument("--instances", default="gemini,nomic")
    p_run.add_argument("--out-dir", default=str(BENCH_DIR / "raw"))

    args = ap.parse_args()
    if args.cmd == "extract":
        cmd_extract()
    else:
        cmd_run(args)


if __name__ == "__main__":
    main()
