#!/usr/bin/env python3
"""Part D.1 & D.2: Paired CIs for semantic-only vs rrf_floor0 and weighted RRF (w=1.5, 2, 3) on eval-gemini."""

import csv
import json
import os
import pathlib
import re
import sqlite3
import unicodedata
from collections import defaultdict

import numpy as np
import pandas as pd

EVAL_ROOT = pathlib.Path(os.environ.get("DK_EVAL_ROOT", ".")).expanduser()
BENCH_DIR = EVAL_ROOT / "runs/phase1_bench"
RAW_DIR = BENCH_DIR / "raw"
OUT_DIR = EVAL_ROOT / "runs/phase1b_e2e"
QUERIES_PATH = BENCH_DIR / "queries.jsonl"
GOLD_PATH = EVAL_ROOT / "analysis/gold_chunks.csv"
QSET_PATH = EVAL_ROOT / "qset_v2/final/questions_v2.jsonl"
DB_PATH = EVAL_ROOT / "instances/eval-gemini/app.db"

LIST_QIDS = {"v2_01", "v2_02", "v2_03", "v2_04", "v2_05", "v2_20"}
DIAG_QIDS = ["v2_07", "v2_08", "v2_09", "v2_16"]
FTS_OPS = {"OR", "AND", "NOT"}
N_BOOT = 2000
BOOT_SEED = 42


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


def fuse_rrf(sem_list: list[list[str]], bm25_list: list[list[str]], sem_w: float, top_k: int = 20) -> list[list[str]]:
    scores: dict[str, float] = {}
    order: dict[str, int] = {}
    pair_map: dict[str, list[str]] = {}
    nxt = 0
    for lst, w in ((sem_list, sem_w), (bm25_list, 1.0)):
        for idx, pair in enumerate(lst):
            cid = pair[0]
            if cid not in scores:
                scores[cid] = 0.0
                order[cid] = nxt
                pair_map[cid] = pair
                nxt += 1
            scores[cid] += w / (60.0 + idx + 1)
    ranked = sorted(scores.keys(), key=lambda c: (-scores[c], order[c]))[:top_k]
    return [pair_map[c] for c in ranked]


def score_ranking(ranked_by_qid: dict[str, list[list[str]]], queries: dict, gold_by_q: dict, list_by_q: dict):
    gold_rows = []
    list_rows = []
    for qid_key, hits in ranked_by_qid.items():
        qmeta = queries[qid_key]
        cids = [h[0] for h in hits[:20]]
        dids20 = {h[1] for h in hits[:20] if len(h) > 1}
        for question_id in qmeta["question_ids"]:
            if question_id in gold_by_q:
                gset = gold_by_q[question_id]
                first_rank = None
                for idx, cid in enumerate(cids, start=1):
                    if cid in gset:
                        first_rank = idx
                        break
                gold_rows.append(
                    {
                        "pair_id": f"{qid_key}:{question_id}",
                        "query_id": qid_key,
                        "question_id": question_id,
                        "hit5": int(first_rank is not None and first_rank <= 5),
                        "hit10": int(first_rank is not None and first_rank <= 10),
                        "hit20": int(first_rank is not None and first_rank <= 20),
                        "mrr20": (1.0 / first_rank) if first_rank is not None else 0.0,
                    }
                )
            if question_id in list_by_q:
                req = list_by_q[question_id]
                list_rows.append(
                    {
                        "pair_id": f"{qid_key}:{question_id}",
                        "query_id": qid_key,
                        "question_id": question_id,
                        "rec20": len(dids20 & req) / len(req) if req else 0.0,
                    }
                )
    return pd.DataFrame(gold_rows), pd.DataFrame(list_rows)


def paired_ci(df_new: pd.DataFrame, df_ref: pd.DataFrame, metric: str):
    m = df_new[["pair_id", "question_id", metric]].merge(
        df_ref[["pair_id", metric]], on="pair_id", suffixes=("_new", "_ref")
    )
    diffs = (m[f"{metric}_new"] - m[f"{metric}_ref"]).to_numpy(dtype=float)
    pt = float(diffs.mean())
    grp = m.assign(diff=diffs).groupby("question_id", sort=True)["diff"].agg(["sum", "count"])
    sums = grp["sum"].to_numpy(dtype=float)
    cnts = grp["count"].to_numpy(dtype=float)
    g = len(sums)
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, g, size=(N_BOOT, g))
    bmeans = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    lo, hi = np.percentile(bmeans, [2.5, 97.5])
    return pt, float(lo), float(hi)


def fmt(pt, lo, hi):
    sig = "*" if (lo > 0 or hi < 0) else ""
    return f"{pt:+.4f} [{lo:+.4f}, {hi:+.4f}]{sig}"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gold_by_q = defaultdict(set)
    gold_list_rows = []
    with GOLD_PATH.open() as f:
        for r in csv.DictReader(f):
            gold_by_q[r["question_id"]].add(r["gold_chunk_id"])
            gold_list_rows.append(r)

    list_by_q = {}
    with QSET_PATH.open() as f:
        for l in f:
            q = json.loads(l)
            if q["qid"] in LIST_QIDS:
                list_by_q[q["qid"]] = set(q.get("required_document_ids") or [])

    queries = {
        json.loads(l)["query_id"]: json.loads(l)
        for l in QUERIES_PATH.open()
        if l.strip()
    }
    gold_list_qids = {qid for qid, q in queries.items() if q["is_gold"] or q["is_list"]}

    # Load semantic top-50 from Part A
    sem50 = {}
    with (RAW_DIR / "partA_baseline_gemini.jsonl").open() as f:
        for l in f:
            r = json.loads(l)
            if r["query_id"] in gold_list_qids:
                sem50[r["query_id"]] = r["semantic"]

    # Compute exact Part B BM25 top-50 locally from eval-gemini/app.db
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    bm25_50 = {}
    for qid in sorted(gold_list_qids):
        expr = build_match_expr(queries[qid]["query"].strip())
        if not expr:
            bm25_50[qid] = []
        else:
            rows = conn.execute(
                """
                SELECT dc.id, dc.document_id
                FROM chunk_fts
                JOIN document_chunks dc ON dc.rowid = chunk_fts.rowid
                JOIN documents d ON d.id = dc.document_id
                WHERE chunk_fts MATCH ? AND d.active = 1
                ORDER BY bm25(chunk_fts)
                LIMIT 50
                """,
                (expr,),
            ).fetchall()
            bm25_50[qid] = [[r[0], r[1]] for r in rows]

    # Build variants
    variants = {
        "semantic_only": {qid: sem50[qid][:20] for qid in gold_list_qids},
        "rrf_w1.0": {qid: fuse_rrf(sem50[qid][:40], bm25_50[qid][:40], 1.0, 20) for qid in gold_list_qids},
        "rrf_w1.5": {qid: fuse_rrf(sem50[qid][:40], bm25_50[qid][:40], 1.5, 20) for qid in gold_list_qids},
        "rrf_w2.0": {qid: fuse_rrf(sem50[qid][:40], bm25_50[qid][:40], 2.0, 20) for qid in gold_list_qids},
        "rrf_w3.0": {qid: fuse_rrf(sem50[qid][:40], bm25_50[qid][:40], 3.0, 20) for qid in gold_list_qids},
    }

    scored = {}
    print("=== PART D.1 & D.2: ABSOLUTE METRICS (eval-gemini, topK=20, 1744 gold+list queries) ===")
    abs_rows = []
    for name, rmap in variants.items():
        g, l = score_ranking(rmap, queries, gold_by_q, list_by_q)
        scored[name] = (g, l)
        row = {
            "config": name,
            "hit@5": round(g["hit5"].mean(), 4),
            "hit@10": round(g["hit10"].mean(), 4),
            "hit@20": round(g["hit20"].mean(), 4),
            "mrr@20": round(g["mrr20"].mean(), 4),
            "list_rec@20": round(l["rec20"].mean(), 4),
        }
        abs_rows.append(row)
        print(
            f"{name:14s} | Hit@5={row['hit@5']:.4f} | Hit@10={row['hit@10']:.4f} | "
            f"Hit@20={row['hit@20']:.4f} | MRR@20={row['mrr@20']:.4f} | ListRec@20={row['list_rec@20']:.4f}"
        )

    print("\n=== PAIRED vs rrf_w1.0 (rrf_floor0) ===")
    vs_rrf = []
    for name in ("semantic_only", "rrf_w1.5", "rrf_w2.0", "rrf_w3.0"):
        g, l = scored[name]
        g0, l0 = scored["rrf_w1.0"]
        d5 = paired_ci(g, g0, "hit5")
        d10 = paired_ci(g, g0, "hit10")
        d20 = paired_ci(g, g0, "hit20")
        dm = paired_ci(g, g0, "mrr20")
        dr = paired_ci(l, l0, "rec20")
        vs_rrf.append({"config": name, "dHit@5": d5, "dHit@10": d10, "dHit@20": d20, "dMRR@20": dm, "dRec@20": dr})
        print(
            f"{name:14s} - rrf_w1.0 | dHit@5={fmt(*d5)} | dHit@10={fmt(*d10)} | "
            f"dHit@20={fmt(*d20)} | dMRR@20={fmt(*dm)} | dRec@20={fmt(*dr)}"
        )

    print("\n=== PAIRED vs semantic_only ===")
    vs_sem = []
    for name in ("rrf_w1.0", "rrf_w1.5", "rrf_w2.0", "rrf_w3.0"):
        g, l = scored[name]
        gs, ls = scored["semantic_only"]
        d5 = paired_ci(g, gs, "hit5")
        d10 = paired_ci(g, gs, "hit10")
        d20 = paired_ci(g, gs, "hit20")
        dm = paired_ci(g, gs, "mrr20")
        dr = paired_ci(l, ls, "rec20")
        vs_sem.append({"config": name, "dHit@5": d5, "dHit@10": d10, "dHit@20": d20, "dMRR@20": dm, "dRec@20": dr})
        print(
            f"{name:14s} - semantic | dHit@5={fmt(*d5)} | dHit@10={fmt(*d10)} | "
            f"dHit@20={fmt(*d20)} | dMRR@20={fmt(*dm)} | dRec@20={fmt(*dr)}"
        )

    # Save D.1+D.2 JSON
    (OUT_DIR / "partD_12_results.json").write_text(
        json.dumps({"absolute": abs_rows, "vs_rrf_w1": vs_rrf, "vs_semantic": vs_sem}, indent=2) + "\n"
    )

    # Prepare D.3 input payload for Node cross-encoder scorer (v2_07, v2_08, v2_09, v2_16)
    diag_queries = []
    needed_cids = set()
    for qid_key in sorted(gold_list_qids):
        qmeta = queries[qid_key]
        matching_dqs = [q for q in qmeta["question_ids"] if q in DIAG_QIDS]
        if not matching_dqs:
            continue
        sem40 = [h[0] for h in sem50[qid_key][:40]]
        bm40 = [h[0] for h in bm25_50[qid_key][:40]]
        sem_full = [h[0] for h in sem50[qid_key]]
        bm_full = [h[0] for h in bm25_50[qid_key]]
        # Union in exact hybrid-search.ts order ([...semantic, ...bm25])
        union = []
        seen = set()
        for cid in sem40 + bm40:
            if cid not in seen:
                seen.add(cid)
                union.append(cid)
        # Also include gold chunks for that question if not in union so we still know their raw reranker score!
        q_golds = sorted(set().union(*(gold_by_q[dq] for dq in matching_dqs)))
        extra_golds = [gc for gc in q_golds if gc not in seen]
        needed_cids.update(union)
        needed_cids.update(extra_golds)
        diag_queries.append(
            {
                "query_id": qid_key,
                "question_ids": matching_dqs,
                "query": qmeta["query"],
                "union_cids": union,
                "extra_gold_cids": extra_golds,
                "sem_ranks": {gc: (sem_full.index(gc) + 1 if gc in sem_full else None) for gc in q_golds},
                "bm25_ranks": {gc: (bm_full.index(gc) + 1 if gc in bm_full else None) for gc in q_golds},
            }
        )

    # Fetch chunk content + metadata for needed_cids
    chunk_texts = {}
    gold_meta = {}
    for cid in needed_cids:
        row = conn.execute(
            """
            SELECT dc.content, dc.page_index, dc.chunk_index, d.title
            FROM document_chunks dc JOIN documents d ON d.id = dc.document_id
            WHERE dc.id = ?
            """,
            (cid,),
        ).fetchone()
        if row:
            chunk_texts[cid] = row[0]
            gold_meta[cid] = {"page_index": row[1], "chunk_index": row[2], "title": row[3], "preview300": row[0][:300]}
    conn.close()

    diag_golds = [r for r in gold_list_rows if r["question_id"] in DIAG_QIDS]
    (OUT_DIR / "partD_3_input.json").write_text(
        json.dumps(
            {
                "diag_golds": diag_golds,
                "diag_queries": diag_queries,
                "chunk_texts": chunk_texts,
                "gold_meta": {r["gold_chunk_id"]: gold_meta.get(r["gold_chunk_id"], {}) for r in diag_golds},
            }
        )
    )
    print(f"\nPrepared Part D.3 input: {len(diag_golds)} gold chunks across {len(diag_queries)} queries for {DIAG_QIDS}")


if __name__ == "__main__":
    main()
