#!/usr/bin/env python3
"""Side Check 2: Rerank the 33 verbatim qset_v2 NL questions (topK=15, union 30+30) with ref Ettin-32M & 150M and score."""

from __future__ import annotations

import csv
import json
import os
import pathlib
import sqlite3
from collections import defaultdict

LIST_QIDS = {"v2_01", "v2_02", "v2_03", "v2_04", "v2_05", "v2_20"}


def eval_root() -> pathlib.Path:
    return pathlib.Path(os.environ.get("DK_EVAL_ROOT", ".")).expanduser()


def main() -> None:
    root = eval_root()
    os.environ.setdefault("HF_HOME", str(root / "cache/hf_parity"))

    import numpy as np
    import torch
    from sentence_transformers import CrossEncoder

    out_dir = root / "runs/phase1b_e2e"
    db_path = root / "instances/eval-gemini/app.db"
    qset_path = root / "qset_v2/final/questions_v2.jsonl"

    payload = json.loads((out_dir / "sidecheck2_nl33_input.json").read_text(encoding="utf-8"))
    items = payload["items"]
    chunk_texts = payload["chunk_texts"]

    torch.set_num_threads(min(12, os.cpu_count() or 8))

    ref_out = {}
    for tag, mname in [
        ("ref_ettin32m_fp32", "cross-encoder/ettin-reranker-32m-v1"),
        ("ref_ettin150m_fp32", "cross-encoder/ettin-reranker-150m-v1"),
    ]:
        model = CrossEncoder(mname, device="cpu", activation_fn=torch.nn.Identity())
        pairs, slices = [], []
        for it in items:
            s = len(pairs)
            for cid in it["union_cids"]:
                pairs.append((it["question"], chunk_texts.get(cid, "")))
            slices.append((it["qid"], it["union_cids"], s, len(pairs)))
        logits = np.asarray(model.predict(pairs, batch_size=32, show_progress_bar=False), dtype=np.float64)
        res = {}
        for qid, cids, s, e in slices:
            ql = logits[s:e]
            order = sorted(range(len(cids)), key=lambda i: (-ql[i], i))
            res[qid] = [cids[i] for i in order[:15]]
        ref_out[tag] = res
        print(f"Scored 33 NL questions with {tag} ({len(pairs)} pairs)", flush=True)

    dk_out = json.loads((out_dir / "sidecheck2_nl33_dk.json").read_text(encoding="utf-8"))

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    chunk_to_doc = dict(conn.execute("SELECT id, document_id FROM document_chunks").fetchall())
    conn.close()

    gold_chunks: dict[str, set[str]] = defaultdict(set)
    gold_docs: dict[str, set[str]] = defaultdict(set)
    with (root / "analysis/gold_chunks.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            gold_chunks[r["question_id"]].add(r["gold_chunk_id"])
            if r["gold_chunk_id"] in chunk_to_doc:
                gold_docs[r["question_id"]].add(chunk_to_doc[r["gold_chunk_id"]])

    list_req = {}
    with qset_path.open(encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            if q["qid"] in LIST_QIDS:
                list_req[q["qid"]] = set(q.get("required_document_ids") or [])

    methods = ["semantic_only", "rrf_w2.0", "dk_ettin32m_q8", "ref_ettin32m_fp32", "ref_ettin150m_fp32"]

    def get_top15(it: dict, method: str) -> list[str]:
        if method == "semantic_only":
            return it["sem15"]
        if method == "rrf_w2.0":
            return it["rrf_w2_15"]
        if method == "dk_ettin32m_q8":
            return dk_out[it["qid"]]
        return ref_out[method][it["qid"]]

    gold_table = []
    list_table = []

    for it in items:
        qid = it["qid"]
        if qid in gold_chunks:
            row = {"qid": qid, "category": it["category"]}
            for m in methods:
                cids = get_top15(it, m)
                dids = [chunk_to_doc.get(c, "") for c in cids]
                row[f"{m}_chunk"] = int(any(c in gold_chunks[qid] for c in cids))
                row[f"{m}_doc"] = int(any(d in gold_docs[qid] for d in dids))
            gold_table.append(row)
        if qid in list_req:
            req = list_req[qid]
            row = {"qid": qid, "n_req": len(req)}
            for m in methods:
                cids = get_top15(it, m)
                dids = {chunk_to_doc.get(c, "") for c in cids}
                row[m] = round(len(dids & req) / len(req), 4)
            list_table.append(row)

    (out_dir / "sidecheck2_nl33_results.json").write_text(
        json.dumps({"gold": gold_table, "list": list_table}, indent=2) + "\n", encoding="utf-8"
    )

    print("\n=== SIDE CHECK 2: 16 GOLD NL QUERIES (verbatim, topK=15) — Chunk / Doc Hit@15 ===")
    for r in gold_table:
        parts = [f"{r[m + '_chunk']}/{r[m + '_doc']}" for m in methods]
        print(f"  {r['qid']} ({r['category']:15s}): " + "  ".join(f"{m[:7]}={p}" for m, p in zip(methods, parts)))
    print("  TOTALS (out of 16):")
    for m in methods:
        ch = sum(r[f"{m}_chunk"] for r in gold_table)
        dc = sum(r[f"{m}_doc"] for r in gold_table)
        print(f"    {m:20s}: ChunkHit@15 = {ch:2d}/16 ({ch / 16:.4f}), DocHit@15 = {dc:2d}/16 ({dc / 16:.4f})")

    print("\n=== SIDE CHECK 2: 6 LIST NL QUERIES (verbatim, topK=15) — Doc Recall@15 ===")
    for r in list_table:
        parts = "  ".join(f"{m[:7]}={r[m]:.3f}" for m in methods)
        print(f"  {r['qid']} (req={r['n_req']:2d}): {parts}")
    print("  MEAN Doc Recall@15:")
    for m in methods:
        print(f"    {m:20s}: {np.mean([r[m] for r in list_table]):.4f}")


if __name__ == "__main__":
    main()
