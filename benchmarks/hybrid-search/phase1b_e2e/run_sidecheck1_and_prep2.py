#!/usr/bin/env python3
"""Side Check 1: Document-level Hit@5/10/20 on all 971 gold pairs + prepare Side Check 2 (33 NL queries)."""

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
DB_PATH = EVAL_ROOT / "instances/eval-gemini/app.db"
QSET_PATH = EVAL_ROOT / "qset_v2/final/questions_v2.jsonl"
FTS_OPS = {"OR", "AND", "NOT"}
N_BOOT, SEED = 2000, 42


def build_match_expr(query: str) -> str | None:
    norm = "".join(ch for ch in unicodedata.normalize("NFKD", query) if unicodedata.category(ch)[0] != "M")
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
        q1, u1 = m.group(1), m.group(2)
        if q1 is not None:
            toks = tok_alnum(q1.lower())
            if toks:
                c = '"' + " ".join(toks) + '"'
                if c not in seen:
                    seen.add(c)
                    clauses.append(c)
        elif u1:
            for raw in tok_alnum(u1):
                if raw in FTS_OPS:
                    continue
                c = '"' + raw.lower() + '"'
                if c not in seen:
                    seen.add(c)
                    clauses.append(c)
    return " OR ".join(clauses) if clauses else None


def main():
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    chunk_to_doc = dict(conn.execute("SELECT id, document_id FROM document_chunks").fetchall())

    # Gold chunk IDs AND gold document IDs (any doc containing a gold chunk for that question)
    gold_chunks_by_q = defaultdict(set)
    gold_docs_by_q = defaultdict(set)
    with (EVAL_ROOT / "analysis/gold_chunks.csv").open() as f:
        for r in csv.DictReader(f):
            qid = r["question_id"]
            cid = r["gold_chunk_id"]
            gold_chunks_by_q[qid].add(cid)
            did = chunk_to_doc.get(cid)
            if did:
                gold_docs_by_q[qid].add(did)

    queries = {json.loads(l)["query_id"]: json.loads(l) for l in (BENCH_DIR / "queries.jsonl").open() if l.strip()}
    gold_qkeys = sorted(qk for qk, q in queries.items() if q["is_gold"])
    gold_qkey_set = set(gold_qkeys)

    # Load all Part A semantic[:50] (for both Side Check 1 and Side Check 2!)
    partA_by_qkey = {}
    partA_by_text = {}
    with (RAW_DIR / "partA_baseline_gemini.jsonl").open() as f:
        for l in f:
            r = json.loads(l)
            if r["query_id"] in gold_qkey_set:
                partA_by_qkey[r["query_id"]] = [h[0] for h in r["semantic"][:40]]
            partA_by_text[r["query"]] = r

    dk_ettin = {}
    with (RAW_DIR / "partB_bm25fix_top20_gemini.jsonl").open() as f:
        for l in f:
            r = json.loads(l)
            if r["query_id"] in gold_qkey_set:
                dk_ettin[r["query_id"]] = [h[0] for h in r["hybrid"][:20]]

    # Recompute rrf_w2.0 for gold queries
    rrf_w2 = {}
    for qk in gold_qkeys:
        expr = build_match_expr(queries[qk]["query"].strip())
        bm40 = (
            [
                r[0]
                for r in conn.execute(
                    "SELECT dc.id FROM chunk_fts JOIN document_chunks dc ON dc.rowid=chunk_fts.rowid JOIN documents d ON d.id=dc.document_id WHERE chunk_fts MATCH ? AND d.active=1 ORDER BY bm25(chunk_fts) LIMIT 40",
                    (expr,),
                ).fetchall()
            ]
            if expr
            else []
        )
        sc, ordm, nxt = {}, {}, 0
        for lst, w in ((partA_by_qkey[qk], 2.0), (bm40, 1.0)):
            for idx, cid in enumerate(lst):
                if cid not in sc:
                    sc[cid] = 0.0
                    ordm[cid] = nxt
                    nxt += 1
                sc[cid] += w / (60.0 + idx + 1)
        rrf_w2[qk] = sorted(sc.keys(), key=lambda c: (-sc[c], ordm[c]))[:20]

    ref32 = {
        json.loads(l)["query_id"]: json.loads(l)["top20_cids"]
        for l in (OUT_DIR / "partD_4_gold971_ref_ettin32m.jsonl").open()
        if l.strip()
    }
    ref150 = {
        json.loads(l)["query_id"]: json.loads(l)["top20_cids"]
        for l in (OUT_DIR / "partD_4_gold971_ref_ettin150m.jsonl").open()
        if l.strip()
    }

    def to_doc_df(rmap):
        rows = []
        for qk in gold_qkeys:
            cids = rmap[qk][:20]
            dids = [chunk_to_doc.get(c, "") for c in cids]
            for qid in queries[qk]["question_ids"]:
                if qid not in gold_docs_by_q:
                    continue
                gdocs = gold_docs_by_q[qid]
                fr = next((i + 1 for i, d in enumerate(dids) if d in gdocs), None)
                rows.append(
                    {
                        "pair_id": f"{qk}:{qid}",
                        "question_id": qid,
                        "hit5": int(fr is not None and fr <= 5),
                        "hit10": int(fr is not None and fr <= 10),
                        "hit20": int(fr is not None and fr <= 20),
                        "mrr20": 1.0 / fr if fr else 0.0,
                    }
                )
        return pd.DataFrame(rows)

    dfs = {
        "semantic_only": to_doc_df({qk: partA_by_qkey[qk][:20] for qk in gold_qkeys}),
        "rrf_w2.0": to_doc_df(rrf_w2),
        "dk_ettin32m_q8": to_doc_df(dk_ettin),
        "ref_ettin32m_fp32": to_doc_df(ref32),
        "ref_ettin150m_fp32": to_doc_df(ref150),
    }

    def pci(dn, dr, m):
        mg = dn[["pair_id", "question_id", m]].merge(dr[["pair_id", m]], on="pair_id", suffixes=("_n", "_r"))
        d = (mg[f"{m}_n"] - mg[f"{m}_r"]).to_numpy(dtype=float)
        pt = float(d.mean())
        grp = mg.assign(d=d).groupby("question_id", sort=True)["d"].agg(["sum", "count"])
        sums, cnts = grp["sum"].to_numpy(float), grp["count"].to_numpy(float)
        g = len(sums)
        rng = np.random.default_rng(SEED)
        idx = rng.integers(0, g, size=(N_BOOT, g))
        bm = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
        lo, hi = np.percentile(bm, [2.5, 97.5])
        return pt, float(lo), float(hi)

    def fmt(pt, lo, hi):
        sig = "*" if (lo > 0 or hi < 0) else ""
        return f"{pt:+.4f} [{lo:+.4f}, {hi:+.4f}]{sig}"

    print("=== SIDE CHECK 1: DOCUMENT-LEVEL HITS (971 gold pairs, topK=20) ===")
    sc1_abs = []
    for k, df in dfs.items():
        row = {
            "method": k,
            "doc_hit@5": round(df["hit5"].mean(), 4),
            "doc_hit@10": round(df["hit10"].mean(), 4),
            "doc_hit@20": round(df["hit20"].mean(), 4),
            "doc_mrr@20": round(df["mrr20"].mean(), 4),
        }
        sc1_abs.append(row)
        print(
            f"{k:20s} | DocHit@5={row['doc_hit@5']:.4f} | DocHit@10={row['doc_hit@10']:.4f} | "
            f"DocHit@20={row['doc_hit@20']:.4f} | DocMRR@20={row['doc_mrr@20']:.4f}"
        )

    sc1_cis = {}
    for ref_name in ("semantic_only", "rrf_w2.0"):
        print(f"\n--- Doc-Level Paired CIs vs {ref_name} ---")
        sc1_cis[ref_name] = {}
        for k in dfs:
            if k == ref_name:
                continue
            r5 = pci(dfs[k], dfs[ref_name], "hit5")
            r10 = pci(dfs[k], dfs[ref_name], "hit10")
            r20 = pci(dfs[k], dfs[ref_name], "hit20")
            rm = pci(dfs[k], dfs[ref_name], "mrr20")
            sc1_cis[ref_name][k] = {"dH5": r5, "dH10": r10, "dH20": r20, "dMRR20": rm}
            print(f"{k:20s} - {ref_name:13s} | dH@5={fmt(*r5)} | dH@10={fmt(*r10)} | dH@20={fmt(*r20)} | dMRR20={fmt(*rm)}")

    (OUT_DIR / "sidecheck1_doc_hits.json").write_text(json.dumps({"absolute": sc1_abs, "paired_cis": sc1_cis}, indent=2) + "\n")

    # Side Check 2: Prepare the 33 verbatim qset_v2 question texts at topK=15 (union = sem[:30] U bm25[:30])
    qs33 = [json.loads(l) for l in QSET_PATH.open() if l.strip()]
    found_in_A = sum(1 for q in qs33 if q["question"] in partA_by_text)
    print(f"\n=== SIDE CHECK 2 PREP: {found_in_A}/33 verbatim questions found in Part A semantic cache ===")

    nl_items = []
    needed_cids = set()
    for q in qs33:
        qtext = q["question"]
        sem30 = [h[0] for h in partA_by_text[qtext]["semantic"][:30]]
        expr = build_match_expr(qtext.strip())
        bm30 = (
            [
                r[0]
                for r in conn.execute(
                    "SELECT dc.id FROM chunk_fts JOIN document_chunks dc ON dc.rowid=chunk_fts.rowid JOIN documents d ON d.id=dc.document_id WHERE chunk_fts MATCH ? AND d.active=1 ORDER BY bm25(chunk_fts) LIMIT 30",
                    (expr,),
                ).fetchall()
            ]
            if expr
            else []
        )
        # Union in exact DK hybrid-search order (topK=15 -> candidateTopK=30)
        union, seen = [], set()
        for cid in sem30 + bm30:
            if cid not in seen:
                seen.add(cid)
                union.append(cid)
        # rrf_w2.0 top 15
        sc, ordm, nxt = {}, {}, 0
        for lst, w in ((sem30, 2.0), (bm30, 1.0)):
            for idx, cid in enumerate(lst):
                if cid not in sc:
                    sc[cid] = 0.0
                    ordm[cid] = nxt
                    nxt += 1
                sc[cid] += w / (60.0 + idx + 1)
        rrf_top15 = sorted(sc.keys(), key=lambda c: (-sc[c], ordm[c]))[:15]

        needed_cids.update(union)
        nl_items.append(
            {
                "qid": q["qid"],
                "category": q["category"],
                "question": qtext,
                "sem15": sem30[:15],
                "rrf_w2_15": rrf_top15,
                "union_cids": union,
            }
        )

    chunk_texts = {}
    for cid in needed_cids:
        row = conn.execute("SELECT content FROM document_chunks WHERE id = ?", (cid,)).fetchone()
        if row:
            chunk_texts[cid] = row[0]
    conn.close()

    (OUT_DIR / "sidecheck2_nl33_input.json").write_text(
        json.dumps({"items": nl_items, "chunk_texts": chunk_texts})
    )
    print(f"Prepared sidecheck2_nl33_input.json: {len(nl_items)} questions, {len(needed_cids)} unique union chunks")


if __name__ == "__main__":
    main()
