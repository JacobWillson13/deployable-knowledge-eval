#!/usr/bin/env python3
"""Score Phase 1 search replay JSONL outputs using the trace_scripts venv."""

import argparse
import csv
import json
import os
import pathlib
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

EVAL_ROOT = pathlib.Path(os.environ.get("DK_EVAL_ROOT", ".")).expanduser()
BENCH_DIR = EVAL_ROOT / "runs/phase1_bench"
QUERIES_PATH = BENCH_DIR / "queries.jsonl"
GOLD_PATH = EVAL_ROOT / "analysis/gold_chunks.csv"
QSET_PATH = EVAL_ROOT / "qset_v2/final/questions_v2.jsonl"
LIST_QIDS = {"v2_01", "v2_02", "v2_03", "v2_04", "v2_05", "v2_20"}


def load_ground_truth():
    gold_by_q: dict[str, set[str]] = defaultdict(set)
    with GOLD_PATH.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            gold_by_q[row["question_id"]].add(row["gold_chunk_id"])

    list_by_q: dict[str, set[str]] = {}
    with QSET_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            q = json.loads(line)
            if q["qid"] in LIST_QIDS:
                list_by_q[q["qid"]] = set(q.get("required_document_ids") or [])

    return gold_by_q, list_by_q


def load_queries():
    queries = {}
    with QUERIES_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            q = json.loads(line)
            queries[q["query_id"]] = q
    return queries


def score_file(
    result_path: pathlib.Path,
    queries: dict,
    gold_by_q: dict[str, set[str]],
    list_by_q: dict[str, set[str]],
    methods=("semantic", "bm25", "hybrid"),
):
    results = {}
    latencies = []
    errors = 0
    with result_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            results[rec["query_id"]] = rec
            if rec.get("error"):
                errors += 1
            elif rec.get("latency_ms") is not None:
                latencies.append(float(rec["latency_ms"]))

    med_ms = float(np.median(latencies)) if latencies else float("nan")
    p95_ms = float(np.percentile(latencies, 95)) if latencies else float("nan")

    gold_rows = []
    list_rows = []

    for qid_key, rec in results.items():
        qmeta = queries.get(qid_key)
        if not qmeta:
            continue
        has_ops = bool(qmeta["has_bm25_ops"])
        for question_id in qmeta["question_ids"]:
            if question_id in gold_by_q:
                gset = gold_by_q[question_id]
                for method in methods:
                    hits = rec.get(method) or []
                    cids = [h[0] for h in hits]
                    first_rank = None
                    for idx, cid in enumerate(cids, start=1):
                        if cid in gset:
                            first_rank = idx
                            break
                    gold_rows.append(
                        {
                            "query_id": qid_key,
                            "question_id": question_id,
                            "method": method,
                            "has_ops": has_ops,
                            "n_hits": len(cids),
                            "empty": int(len(cids) == 0),
                            "hit5": int(first_rank is not None and first_rank <= 5),
                            "hit10": int(first_rank is not None and first_rank <= 10),
                            "hit20": int(first_rank is not None and first_rank <= 20),
                            "mrr": (1.0 / first_rank) if first_rank is not None else 0.0,
                        }
                    )
            if question_id in list_by_q:
                req_docs = list_by_q[question_id]
                denom = len(req_docs)
                for method in methods:
                    hits = rec.get(method) or []
                    dids_20 = {h[1] for h in hits[:20] if len(h) > 1}
                    dids_50 = {h[1] for h in hits[:50] if len(h) > 1}
                    list_rows.append(
                        {
                            "query_id": qid_key,
                            "question_id": question_id,
                            "method": method,
                            "has_ops": has_ops,
                            "n_hits": len(hits),
                            "empty": int(len(hits) == 0),
                            "rec20": len(dids_20 & req_docs) / denom if denom else 0.0,
                            "rec50": len(dids_50 & req_docs) / denom if denom else 0.0,
                        }
                    )

    gdf = pd.DataFrame(gold_rows)
    ldf = pd.DataFrame(list_rows)
    return {
        "n_queries": len(results),
        "errors": errors,
        "med_ms": med_ms,
        "p95_ms": p95_ms,
        "gold_df": gdf,
        "list_df": ldf,
    }


def summarize_one(label: str, scored: dict, methods=("semantic", "bm25", "hybrid")):
    gdf = scored["gold_df"]
    ldf = scored["list_df"]
    rows = []
    for m in methods:
        gm = gdf[gdf["method"] == m] if len(gdf) else pd.DataFrame()
        lm = ldf[ldf["method"] == m] if len(ldf) else pd.DataFrame()
        rows.append(
            {
                "run": label,
                "method": m,
                "n_gold": len(gm),
                "hit@5": round(gm["hit5"].mean(), 4) if len(gm) else np.nan,
                "hit@10": round(gm["hit10"].mean(), 4) if len(gm) else np.nan,
                "hit@20": round(gm["hit20"].mean(), 4) if len(gm) else np.nan,
                "mrr": round(gm["mrr"].mean(), 4) if len(gm) else np.nan,
                "n_list": len(lm),
                "rec@20": round(lm["rec20"].mean(), 4) if len(lm) else np.nan,
                "rec@50": round(lm["rec50"].mean(), 4) if len(lm) else np.nan,
                "empty_pct": round(
                    100.0
                    * (
                        (gm["empty"].sum() if len(gm) else 0)
                        + (lm["empty"].sum() if len(lm) else 0)
                    )
                    / max(1, len(gm) + len(lm)),
                    2,
                ),
                "med_ms": round(scored["med_ms"], 1),
                "errors": scored["errors"],
            }
        )
    return pd.DataFrame(rows)


def summarize_bm25_split(label: str, scored: dict):
    gdf = scored["gold_df"]
    ldf = scored["list_df"]
    rows = []
    for split_name, flag in [("ops(quotes/OR/AND)", True), ("plain", False)]:
        gm = gdf[(gdf["method"] == "bm25") & (gdf["has_ops"] == flag)] if len(gdf) else pd.DataFrame()
        lm = ldf[(ldf["method"] == "bm25") & (ldf["has_ops"] == flag)] if len(ldf) else pd.DataFrame()
        rows.append(
            {
                "run": label,
                "bm25_split": split_name,
                "n_gold": len(gm),
                "hit@5": round(gm["hit5"].mean(), 4) if len(gm) else np.nan,
                "hit@10": round(gm["hit10"].mean(), 4) if len(gm) else np.nan,
                "hit@20": round(gm["hit20"].mean(), 4) if len(gm) else np.nan,
                "mrr": round(gm["mrr"].mean(), 4) if len(gm) else np.nan,
                "n_list": len(lm),
                "rec@20": round(lm["rec20"].mean(), 4) if len(lm) else np.nan,
                "rec@50": round(lm["rec50"].mean(), 4) if len(lm) else np.nan,
                "empty_pct": round(
                    100.0
                    * (
                        (gm["empty"].sum() if len(gm) else 0)
                        + (lm["empty"].sum() if len(lm) else 0)
                    )
                    / max(1, len(gm) + len(lm)),
                    2,
                ),
            }
        )
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="label=path pairs")
    ap.add_argument("--methods", default="semantic,bm25,hybrid")
    ap.add_argument("--bm25-split", action="store_true")
    ap.add_argument("--save-csv", default=None)
    args = ap.parse_args()

    methods = tuple(m.strip() for m in args.methods.split(",") if m.strip())
    gold_by_q, list_by_q = load_ground_truth()
    queries = load_queries()

    main_dfs = []
    split_dfs = []
    for spec in args.files:
        label, path_s = spec.split("=", 1)
        scored = score_file(pathlib.Path(path_s), queries, gold_by_q, list_by_q, methods=methods)
        main_dfs.append(summarize_one(label, scored, methods=methods))
        if args.bm25_split and "bm25" in methods:
            split_dfs.append(summarize_bm25_split(label, scored))

    out_df = pd.concat(main_dfs, ignore_index=True)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 200)
    print("=== MAIN METRICS ===")
    print(out_df.to_string(index=False))
    if args.save_csv:
        out_df.to_csv(args.save_csv, index=False)

    if split_dfs:
        sdf = pd.concat(split_dfs, ignore_index=True)
        print("\n=== BM25 SPLIT (QUOTES/OR/AND vs PLAIN) ===")
        print(sdf.to_string(index=False))


if __name__ == "__main__":
    main()
