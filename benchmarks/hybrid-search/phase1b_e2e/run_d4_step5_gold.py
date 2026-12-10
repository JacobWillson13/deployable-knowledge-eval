#!/usr/bin/env python3
"""Part D.4 Step 5: Rerank all 971 gold pairs (969 unique gold queries, current hybrid union topK=20)
offline with reference fp32 cross-encoder/ettin-reranker-32m-v1 and cross-encoder/ettin-reranker-150m-v1."""

import csv
import json
import os
from pathlib import Path
import pathlib
import re
import sqlite3
import time
import unicodedata
from collections import defaultdict
from datetime import datetime, timezone

os.environ.setdefault("HF_HOME", str(Path(os.environ.get("DK_EVAL_ROOT", ".")) / "cache/hf_parity"))

import numpy as np
import torch
from sentence_transformers import CrossEncoder

EVAL_ROOT = pathlib.Path(os.environ.get("DK_EVAL_ROOT", ".")).expanduser()
BENCH_DIR = EVAL_ROOT / "runs/phase1_bench"
RAW_DIR = BENCH_DIR / "raw"
OUT_DIR = EVAL_ROOT / "runs/phase1b_e2e"
STATUS_PATH = OUT_DIR / "STATUS.txt"
QUERIES_PATH = BENCH_DIR / "queries.jsonl"
GOLD_PATH = EVAL_ROOT / "analysis/gold_chunks.csv"
DB_PATH = EVAL_ROOT / "instances/eval-gemini/app.db"
FTS_OPS = {"OR", "AND", "NOT"}


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log_status(line: str):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with STATUS_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()
    print(line, flush=True)


def build_match_expr(query: str) -> str | None:
    norm = "".join(
        ch for ch in unicodedata.normalize("NFKD", query) if unicodedata.category(ch)[0] != "M"
    )
    clauses, seen = [], set()

    def tok_alnum(s: str) -> list[str]:
        out, cur = [], []
        for ch in s:
            if unicodedata.category(ch)[0] in ("L", "N"):
                cur.append(ch)
            else:
                if cur:
                    out.append("".join(cur))
                    cur = []
        if cur:
            out.append("".join(cur))
        return out

    for m in re.finditer(r'"([^"]*)"|([^"]+)', norm):
        quoted, unquoted = m.group(1), m.group(2)
        if quoted is not None:
            toks = tok_alnum(quoted.lower())
            if toks:
                c = '"' + " ".join(toks) + '"'
                if c not in seen:
                    seen.add(c)
                    clauses.append(c)
        elif unquoted:
            for raw in tok_alnum(unquoted):
                if raw in FTS_OPS:
                    continue
                c = '"' + raw.lower() + '"'
                if c not in seen:
                    seen.add(c)
                    clauses.append(c)
    return " OR ".join(clauses) if clauses else None


def prepare_all_gold_unions():
    queries = {
        json.loads(l)["query_id"]: json.loads(l)
        for l in QUERIES_PATH.open()
        if l.strip()
    }
    gold_qkeys = sorted(qid for qid, q in queries.items() if q["is_gold"])

    sem40 = {}
    with (RAW_DIR / "partA_baseline_gemini.jsonl").open() as f:
        for l in f:
            r = json.loads(l)
            if r["query_id"] in set(gold_qkeys):
                sem40[r["query_id"]] = [h[0] for h in r["semantic"][:40]]

    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    unions = {}
    needed_cids = set()
    for qk in gold_qkeys:
        expr = build_match_expr(queries[qk]["query"].strip())
        if expr:
            rows = conn.execute(
                """
                SELECT dc.id
                FROM chunk_fts
                JOIN document_chunks dc ON dc.rowid = chunk_fts.rowid
                JOIN documents d ON d.id = dc.document_id
                WHERE chunk_fts MATCH ? AND d.active = 1
                ORDER BY bm25(chunk_fts)
                LIMIT 40
                """,
                (expr,),
            ).fetchall()
            bm40 = [r[0] for r in rows]
        else:
            bm40 = []
        seen = set()
        u = []
        for cid in sem40[qk] + bm40:
            if cid not in seen:
                seen.add(cid)
                u.append(cid)
        unions[qk] = {"query": queries[qk]["query"], "union_cids": u}
        needed_cids.update(u)

    chunk_texts = {}
    for cid in needed_cids:
        row = conn.execute("SELECT content FROM document_chunks WHERE id = ?", (cid,)).fetchone()
        if row:
            chunk_texts[cid] = row[0]
    conn.close()
    return gold_qkeys, unions, chunk_texts


def run_model(model_name: str, short_tag: str, gold_qkeys: list[str], unions: dict, chunk_texts: dict, reuse_path: pathlib.Path | None = None):
    out_path = OUT_DIR / f"partD_4_gold971_{short_tag}.jsonl"
    done_ids = set()
    if out_path.exists():
        with out_path.open() as f:
            for l in f:
                if l.strip():
                    done_ids.add(json.loads(l)["query_id"])

    # Reuse already-scored 287 queries for 32m if available
    reused = {}
    if reuse_path and reuse_path.exists():
        reused = json.loads(reuse_path.read_text())

    if reused and not done_ids:
        with out_path.open("a", encoding="utf-8") as f:
            for qk in gold_qkeys:
                if qk in reused:
                    cids = unions[qk]["union_cids"]
                    logits = reused[qk]["union_logits"]
                    if len(logits) == len(cids):
                        order = sorted(range(len(cids)), key=lambda i: (-logits[i], i))
                        rec = {
                            "query_id": qk,
                            "top20_cids": [cids[i] for i in order[:20]],
                            "top20_logits": [round(float(logits[i]), 5) for i in order[:20]],
                        }
                        f.write(json.dumps(rec) + "\n")
                        done_ids.add(qk)
        log_status(f"{utc_now()} part=partD4 config={short_tag} reused={len(done_ids)}/{len(gold_qkeys)}")

    remaining = [qk for qk in gold_qkeys if qk not in done_ids]
    if not remaining:
        log_status(f"{utc_now()} part=partD4 config={short_tag} done={len(done_ids)}/{len(gold_qkeys)} errors=0")
        return

    torch.set_num_threads(min(16, os.cpu_count() or 8))
    log_status(f"{utc_now()} part=partD4 config={short_tag} START remaining={len(remaining)}/{len(gold_qkeys)}")
    model = CrossEncoder(model_name, device="cpu", activation_fn=torch.nn.Identity())

    done = len(done_ids)
    total = len(gold_qkeys)
    t0 = time.time()
    # Process in chunks of 25 queries for steady progress logging and crash-safe resume
    with out_path.open("a", encoding="utf-8") as out_f:
        for i in range(0, len(remaining), 25):
            batch_qks = remaining[i : i + 25]
            pairs = []
            slices = []
            for qk in batch_qks:
                qtext = unions[qk]["query"]
                cids = unions[qk]["union_cids"]
                s = len(pairs)
                for cid in cids:
                    pairs.append((qtext, chunk_texts.get(cid, "")))
                slices.append((qk, cids, s, len(pairs)))
            logits = np.asarray(model.predict(pairs, batch_size=32, show_progress_bar=False), dtype=np.float64)
            for qk, cids, s, e in slices:
                ql = logits[s:e]
                order = sorted(range(len(cids)), key=lambda j: (-ql[j], j))
                rec = {
                    "query_id": qk,
                    "top20_cids": [cids[j] for j in order[:20]],
                    "top20_logits": [round(float(ql[j]), 5) for j in order[:20]],
                }
                out_f.write(json.dumps(rec) + "\n")
                done += 1
            out_f.flush()
            if done % 100 < 25 or done == total:
                elapsed = time.time() - t0
                log_status(f"{utc_now()} part=partD4 config={short_tag} done={done}/{total} errors=0 elapsed_s={elapsed:.0f}")


def main():
    gold_qkeys, unions, chunk_texts = prepare_all_gold_unions()
    run_model(
        "cross-encoder/ettin-reranker-32m-v1",
        "ref_ettin32m",
        gold_qkeys,
        unions,
        chunk_texts,
        reuse_path=OUT_DIR / "partD_4_ref_ettin32m_full.json",
    )
    run_model(
        "cross-encoder/ettin-reranker-150m-v1",
        "ref_ettin150m",
        gold_qkeys,
        unions,
        chunk_texts,
    )


if __name__ == "__main__":
    main()
