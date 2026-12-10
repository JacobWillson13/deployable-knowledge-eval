#!/usr/bin/env python3
"""Summarize Part D.3 reranker diagnosis for v2_07, v2_08, v2_09, v2_16."""

from __future__ import annotations

import json
import os
import pathlib
import statistics


def eval_root() -> pathlib.Path:
    return pathlib.Path(os.environ.get("DK_EVAL_ROOT", ".")).expanduser()


def _median(values: list[float | int]) -> float | None:
    return round(statistics.median(values), 3) if values else None


def main() -> None:
    out_dir = eval_root() / "runs/phase1b_e2e"
    inp = json.loads((out_dir / "partD_3_input.json").read_text(encoding="utf-8"))
    ettin = json.loads((out_dir / "partD_3_ettin.json").read_text(encoding="utf-8"))
    msmarco = json.loads((out_dir / "partD_3_msmarco.json").read_text(encoding="utf-8"))

    queries_by_q: dict[str, list[dict]] = {}
    for q in inp["diag_queries"]:
        for qid in q["question_ids"]:
            queries_by_q.setdefault(qid, []).append(q)

    summary_rows = []
    for g in inp["diag_golds"]:
        qid = g["question_id"]
        cid = g["gold_chunk_id"]
        kf = g["key_fact"]
        meta = inp["gold_meta"][cid]
        qs = queries_by_q.get(qid, [])

        sem_ranks_all = []
        bm25_ranks_all = []
        et_scores_all, et_ranks_all = [], []
        ms_scores_all, ms_ranks_all = [], []

        sem20_sem, sem20_bm25, sem20_et_r, sem20_et_s, sem20_ms_r, sem20_ms_s = [], [], [], [], [], []
        sem20_top1_et, sem20_top1_ms = [], []
        in_union_cnt = 0
        demoted_et_cnt = 0
        demoted_ms_cnt = 0

        for q in qs:
            qkey = q["query_id"]
            sr = q["sem_ranks"].get(cid)
            br = q["bm25_ranks"].get(cid)
            er = ettin[qkey][cid]
            mr = msmarco[qkey][cid]

            if sr is not None:
                sem_ranks_all.append(sr)
            if br is not None:
                bm25_ranks_all.append(br)
            if er["score"] is not None:
                et_scores_all.append(er["score"])
            if er["rank"] is not None:
                et_ranks_all.append(er["rank"])
                in_union_cnt += 1
            if mr["score"] is not None:
                ms_scores_all.append(mr["score"])
            if mr["rank"] is not None:
                ms_ranks_all.append(mr["rank"])

            if sr is not None and sr <= 20:
                sem20_sem.append(sr)
                if br is not None:
                    sem20_bm25.append(br)
                if er["rank"] is not None:
                    sem20_et_r.append(er["rank"])
                    sem20_et_s.append(er["score"])
                    sem20_top1_et.append(er["top1_score"])
                    if er["rank"] > sr:
                        demoted_et_cnt += 1
                if mr["rank"] is not None:
                    sem20_ms_r.append(mr["rank"])
                    sem20_ms_s.append(mr["score"])
                    sem20_top1_ms.append(mr["top1_score"])
                    if mr["rank"] > sr:
                        demoted_ms_cnt += 1

        row = {
            "question_id": qid,
            "gold_chunk_id": cid,
            "key_fact": kf,
            "doc_title": meta["title"],
            "page_index": meta["page_index"],
            "chunk_index": meta["chunk_index"],
            "n_q_total": len(qs),
            "n_in_union": in_union_cnt,
            "n_sem_top20": len(sem20_sem),
            "sem_med_on_sem20": _median(sem20_sem),
            "bm25_med_on_sem20": _median(sem20_bm25),
            "ettin_rank_med_on_sem20": _median(sem20_et_r),
            "ettin_score_med_on_sem20": _median(sem20_et_s),
            "ettin_top1_med_on_sem20": _median(sem20_top1_et),
            "msmarco_rank_med_on_sem20": _median(sem20_ms_r),
            "msmarco_score_med_on_sem20": _median(sem20_ms_s),
            "msmarco_top1_med_on_sem20": _median(sem20_top1_ms),
            "demoted_by_ettin": f"{demoted_et_cnt}/{len(sem20_et_r)}",
            "demoted_by_msmarco": f"{demoted_ms_cnt}/{len(sem20_ms_r)}",
            "sem_best": min(sem_ranks_all) if sem_ranks_all else None,
            "bm25_best": min(bm25_ranks_all) if bm25_ranks_all else None,
            "ettin_best_rank": min(et_ranks_all) if et_ranks_all else None,
            "msmarco_best_rank": min(ms_ranks_all) if ms_ranks_all else None,
            "ettin_score_med_all": _median(et_scores_all),
            "msmarco_score_med_all": _median(ms_scores_all),
            "preview300": meta["preview300"],
        }
        summary_rows.append(row)

    (out_dir / "partD_3_summary.json").write_text(
        json.dumps(summary_rows, indent=2) + "\n", encoding="utf-8"
    )

    for r in summary_rows:
        print(
            f"=== {r['question_id']} | {r['gold_chunk_id'][:12]} | p{r['page_index']} c{r['chunk_index']} | {r['doc_title'][:50]} ==="
        )
        print(f"  KF: {r['key_fact']}")
        print(
            f"  n_q={r['n_q_total']}, in_union={r['n_in_union']}, sem<=20={r['n_sem_top20']} | "
            f"On sem<=20 (medians): sem_r={r['sem_med_on_sem20']}, bm25_r={r['bm25_med_on_sem20']}, "
            f"ettin_r={r['ettin_rank_med_on_sem20']} (s={r['ettin_score_med_on_sem20']} vs top1={r['ettin_top1_med_on_sem20']}, demoted {r['demoted_by_ettin']}), "
            f"msmarco_r={r['msmarco_rank_med_on_sem20']} (s={r['msmarco_score_med_on_sem20']} vs top1={r['msmarco_top1_med_on_sem20']}, demoted {r['demoted_by_msmarco']})"
        )
        print(
            f"  Best ranks: sem={r['sem_best']}, bm25={r['bm25_best']}, ettin={r['ettin_best_rank']}, msmarco={r['msmarco_best_rank']}"
        )
        print(f"  First 300 chars: {r['preview300']!r}\n")


if __name__ == "__main__":
    main()
