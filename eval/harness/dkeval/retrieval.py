from __future__ import annotations

import asyncio
import csv
import json
from typing import Any

from .config import HarnessContext
from .dk_client import DKClient

METHODS = ("semantic", "bm25", "hybrid")


def _score_standard_method(
    ranked: list[dict[str, Any]],
    source_chunk_ids: set[str],
    source_doc_ids: set[str],
    distractor_file_ids: set[str],
    docs_by_doc_id: dict[str, Any],
) -> dict[str, Any]:
    first_src_chunk_rank: int | None = None
    first_dist_rank: int | None = None

    for idx, item in enumerate(ranked, 1):
        cid = item.get("chunkId", "")
        did = item.get("documentId", "")
        fid = docs_by_doc_id[did].file_id if did in docs_by_doc_id else None
        if first_src_chunk_rank is None and cid in source_chunk_ids:
            first_src_chunk_rank = idx
        if first_dist_rank is None and fid and fid in distractor_file_ids:
            first_dist_rank = idx

    hit_1 = 1.0 if first_src_chunk_rank == 1 else 0.0
    hit_5 = 1.0 if (first_src_chunk_rank is not None and first_src_chunk_rank <= 5) else 0.0
    hit_10 = 1.0 if (first_src_chunk_rank is not None and first_src_chunk_rank <= 10) else 0.0
    mrr = (1.0 / first_src_chunk_rank) if first_src_chunk_rank is not None else 0.0
    doc_hit_5 = (
        1.0
        if any(item.get("documentId") in source_doc_ids for item in ranked[:5])
        else 0.0
    )

    if distractor_file_ids:
        intruded = (
            first_dist_rank is not None
            and (first_src_chunk_rank is None or first_dist_rank < first_src_chunk_rank)
        )
        distractor_intrusion: float | None = 1.0 if intruded else 0.0
    else:
        distractor_intrusion = None

    return {
        "first_source_chunk_rank": first_src_chunk_rank,
        "first_distractor_rank": first_dist_rank,
        "chunk_hit_at_1": hit_1,
        "chunk_hit_at_5": hit_5,
        "chunk_hit_at_10": hit_10,
        "chunk_mrr": round(mrr, 6),
        "doc_hit_at_5": doc_hit_5,
        "distractor_intrusion": distractor_intrusion,
    }


def _score_enum_method(
    ranked: list[dict[str, Any]],
    required_groups: list[list[str]],
    docs_by_doc_id: dict[str, Any],
) -> dict[str, Any]:
    top20_fids = {
        docs_by_doc_id[item["documentId"]].file_id
        for item in ranked[:20]
        if item.get("documentId") in docs_by_doc_id
    }
    if not required_groups:
        return {"required_groups_total": 0, "required_groups_hit_20": 0, "doc_recall_at_20": None}
    hits = sum(1 for grp in required_groups if any(fid in top20_fids for fid in grp))
    return {
        "required_groups_total": len(required_groups),
        "required_groups_hit_20": hits,
        "doc_recall_at_20": round(hits / len(required_groups), 6),
    }


async def run_retrieval(
    ctx: HarnessContext,
    instances_filter: list[str] | None = None,
    tiers_filter: list[str] | None = None,
    qids_filter: list[str] | None = None,
    top_k: int = 20,
) -> dict[str, Any]:
    inst_names = instances_filter or list(ctx.cfg["instances"].keys())
    tier_names = tiers_filter or list(ctx.cfg["tiers"].keys())

    eligible_questions = []
    for q in ctx.questions:
        if qids_filter and q["qid"] not in qids_filter:
            continue
        has_chunks = bool(q.get("source_chunk_ids"))
        is_enum_count = q.get("type") in ("enumeration", "count")
        if has_chunks or is_enum_count:
            eligible_questions.append(q)

    client = DKClient(timeout_s=120.0)
    out_jsonl = ctx.run_dir / "retrieval.jsonl"
    out_csv = ctx.run_dir / "retrieval_summary.csv"

    records: list[dict[str, Any]] = []
    try:
        for inst_name in inst_names:
            inst_cfg = ctx.cfg["instances"][inst_name]
            await client.ensure_instance_up(inst_cfg)
            for tier_name in tier_names:
                tag = ctx.cfg["tiers"][tier_name]["tag"]
                tier_doc_ids = await client.get_tier_doc_ids(inst_name, inst_cfg, tag)
                tier_fids = {
                    ctx.docs_by_doc_id[did].file_id
                    for did in tier_doc_ids
                    if did in ctx.docs_by_doc_id
                }
                print(
                    f"[retrieval] instance={inst_name} tier={tier_name} "
                    f"({len(tier_doc_ids)} docs, {len(eligible_questions)} questions)",
                    flush=True,
                )

                sem = asyncio.Semaphore(4)

                async def _eval_one(q: dict[str, Any]) -> dict[str, Any]:
                    async with sem:
                        res = await client.search(
                            inst_cfg["base_url"],
                            q["question"],
                            top_k,
                            tier_doc_ids,
                        )
                    src_cids = set(q.get("source_chunk_ids", []))
                    src_dids = set(q.get("source_document_ids", []))
                    dist_fids = set(q.get("distractor_file_ids", []))
                    dist_in_tier = bool(dist_fids & tier_fids)
                    is_enum_count = q.get("type") in ("enumeration", "count")
                    req_groups = (
                        (q.get("tier_truth", {}).get(tier_name, {}) or {}).get(
                            "required_groups", []
                        )
                        if is_enum_count
                        else []
                    )

                    metrics_by_method: dict[str, Any] = {}
                    ranked_lists: dict[str, list[dict[str, Any]]] = {}
                    for m in METHODS:
                        raw_list = res.get(m, [])
                        ranked_lists[m] = [
                            {
                                "rank": i + 1,
                                "chunkId": item["chunkId"],
                                "documentId": item["documentId"],
                                "file_id": (
                                    ctx.docs_by_doc_id[item["documentId"]].file_id
                                    if item["documentId"] in ctx.docs_by_doc_id
                                    else None
                                ),
                                "pageIndex": item.get("pageIndex"),
                                "chunkIndex": item.get("chunkIndex"),
                                "sourceTitle": item.get("sourceTitle"),
                            }
                            for i, item in enumerate(raw_list)
                        ]
                        if src_cids:
                            metrics_by_method[m] = _score_standard_method(
                                raw_list,
                                src_cids,
                                src_dids,
                                dist_fids,
                                ctx.docs_by_doc_id,
                            )
                            metrics_by_method[m]["distractor_in_tier"] = dist_in_tier
                        elif is_enum_count:
                            metrics_by_method[m] = _score_enum_method(
                                raw_list,
                                req_groups,
                                ctx.docs_by_doc_id,
                            )

                    return {
                        "instance": inst_name,
                        "tier": tier_name,
                        "qid": q["qid"],
                        "type": q["type"],
                        "group": q["group"],
                        "has_source_chunks": bool(src_cids),
                        "is_enum_count": is_enum_count,
                        "metrics": metrics_by_method,
                        "ranked_lists": ranked_lists,
                    }

                batch_recs = await asyncio.gather(*(_eval_one(q) for q in eligible_questions))
                records.extend(batch_recs)
    finally:
        await client.close()

    existing_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    if out_jsonl.exists():
        with open(out_jsonl, encoding="utf-8") as ef:
            for ln in ef:
                if ln.strip():
                    er = json.loads(ln)
                    existing_by_key[(er["instance"], er["tier"], er["qid"])] = er
    for r in records:
        existing_by_key[(r["instance"], r["tier"], r["qid"])] = r
    merged_records = list(existing_by_key.values())

    with open(out_jsonl, "w", encoding="utf-8") as f:
        for r in merged_records:
            f.write(json.dumps(r) + "\n")

    summary_rows = aggregate_retrieval_records(merged_records)
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "instance",
            "tier",
            "method",
            "n_chunk_questions",
            "chunk_hit_at_1",
            "chunk_hit_at_5",
            "chunk_hit_at_10",
            "chunk_mrr",
            "doc_hit_at_5",
            "n_distractor_questions",
            "distractor_intrusion_rate",
            "n_distractor_in_tier_questions",
            "distractor_intrusion_in_tier_rate",
            "n_enum_count_questions",
            "enum_doc_recall_at_20",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"[retrieval] Wrote {out_jsonl} ({len(records)} rows) and {out_csv}", flush=True)
    return {"records": len(records), "summary": summary_rows}


def aggregate_retrieval_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in records:
        groups.setdefault((r["instance"], r["tier"]), []).append(r)

    def _mean(vals: list[float]) -> float | None:
        return round(sum(vals) / len(vals), 4) if vals else None

    rows: list[dict[str, Any]] = []
    for (inst, tier), items in sorted(groups.items()):
        for m in METHODS:
            std = [r["metrics"][m] for r in items if r["has_source_chunks"] and m in r["metrics"]]
            dist_all = [x["distractor_intrusion"] for x in std if x.get("distractor_intrusion") is not None]
            dist_in_tier = [
                x["distractor_intrusion"]
                for x in std
                if x.get("distractor_intrusion") is not None and x.get("distractor_in_tier")
            ]
            enum_items = [
                r["metrics"][m]["doc_recall_at_20"]
                for r in items
                if r["is_enum_count"]
                and m in r["metrics"]
                and r["metrics"][m].get("doc_recall_at_20") is not None
            ]
            rows.append(
                {
                    "instance": inst,
                    "tier": tier,
                    "method": m,
                    "n_chunk_questions": len(std),
                    "chunk_hit_at_1": _mean([x["chunk_hit_at_1"] for x in std]),
                    "chunk_hit_at_5": _mean([x["chunk_hit_at_5"] for x in std]),
                    "chunk_hit_at_10": _mean([x["chunk_hit_at_10"] for x in std]),
                    "chunk_mrr": _mean([x["chunk_mrr"] for x in std]),
                    "doc_hit_at_5": _mean([x["doc_hit_at_5"] for x in std]),
                    "n_distractor_questions": len(dist_all),
                    "distractor_intrusion_rate": _mean(dist_all),
                    "n_distractor_in_tier_questions": len(dist_in_tier),
                    "distractor_intrusion_in_tier_rate": _mean(dist_in_tier),
                    "n_enum_count_questions": len(enum_items),
                    "enum_doc_recall_at_20": _mean(enum_items),
                }
            )
    return rows
