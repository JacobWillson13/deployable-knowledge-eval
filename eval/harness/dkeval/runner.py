from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import HarnessContext
from .dk_client import DKClient, InstanceGate, log_memory_event


@dataclass(frozen=True)
class RunTask:
    mode: str
    arm: str
    tier: str
    qid: str

    @property
    def key(self) -> tuple[str, str, str, str]:
        return (self.mode, self.arm, self.tier, self.qid)


def build_task_list(
    ctx: HarnessContext,
    mode_arg: str,
    arms_filter: list[str] | None,
    tiers_filter: list[str] | None,
    qids_filter: list[str] | None,
) -> list[RunTask]:
    modes = ["tools_off", "tools_on"] if mode_arg == "default" else [mode_arg]
    tasks: list[RunTask] = []

    for mode in modes:
        plan_cfg = ctx.cfg["default_plan"][mode]
        arms = arms_filter or list(plan_cfg["arms"])
        tiers = tiers_filter or list(plan_cfg["tiers"])
        allowed_groups = set(plan_cfg["groups"]) if plan_cfg.get("groups") and not qids_filter else None

        for arm in arms:
            for tier in tiers:
                for q in ctx.questions:
                    if qids_filter and q["qid"] not in qids_filter:
                        continue
                    if allowed_groups and q["group"] not in allowed_groups:
                        continue
                    if tier not in q.get("valid_tiers", ["core10", "t100", "full"]):
                        continue
                    tasks.append(RunTask(mode=mode, arm=arm, tier=tier, qid=q["qid"]))
    return tasks


def load_completed_keys(responses_path: Path) -> set[tuple[str, str, str, str]]:
    if not responses_path.exists():
        return set()
    done: set[tuple[str, str, str, str]] = set()
    with open(responses_path, encoding="utf-8") as f:
        for ln in f:
            s = ln.strip()
            if not s:
                continue
            rec = json.loads(s)
            if rec.get("status") == "ok":
                done.add((rec["mode"], rec["arm"], rec["tier"], rec["qid"]))
    return done


async def execute_single_task(
    ctx: HarnessContext,
    client: DKClient,
    gates: dict[str, InstanceGate],
    write_lock: asyncio.Lock,
    responses_path: Path,
    task: RunTask,
) -> dict[str, Any]:
    arm_cfg = ctx.cfg["arms"][task.arm]
    inst_name = arm_cfg["instance"]
    inst_cfg = ctx.cfg["instances"][inst_name]
    tier_tag = ctx.cfg["tiers"][task.tier]["tag"]
    defaults = ctx.cfg["chat_defaults"]
    q = ctx.questions_by_id[task.qid]
    tools_enabled = task.mode == "tools_on"

    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            async with gates[inst_name].use_request():
                provider_id = await client.resolve_provider_id(
                    inst_name, inst_cfg, arm_cfg["provider_kind"]
                )
                tier_doc_ids = await client.get_tier_doc_ids(inst_name, inst_cfg, tier_tag)
                session_id = await client.create_session(inst_cfg["base_url"])

                payload = {
                    "message": q["question"],
                    "skill_id": None,
                    "model_id": arm_cfg["model"],
                    "provider_id": provider_id,
                    "max_tokens": int(defaults["max_tokens"]),
                    "temperature": float(defaults["temperature"]),
                    "top_k": int(defaults["top_k"]),
                    "reasoning_budget": int(arm_cfg["reasoning_budget"]),
                    "agent_max_turns": int(defaults["agent_max_turns"]),
                    "tools_enabled": tools_enabled,
                    "enabled_tools": list(defaults["enabled_tools"]) if tools_enabled else [],
                    "conversational": False,
                    "prompt_template_id": defaults.get("prompt_template_id"),
                    "persona": defaults.get("persona", ""),
                    "document_ids": tier_doc_ids,
                    "rag_top_k": int(defaults["rag_top_k"]),
                    "search_enabled": True,
                }

                stream_res = await client.stream_message(
                    inst_cfg["base_url"], session_id, payload
                )
                sess_msgs = await client.get_session_messages(inst_cfg["base_url"], session_id)
                asst_msg = next((m for m in sess_msgs if m.get("role") == "assistant"), None) or {}
                meta = asst_msg.get("metadata") or {}
                raw_outputs = meta.get("outputs") or []

                # Pull chunk text first from /search when tools_off, then fill any missing IDs from DK's app.db
                chunk_text_map: dict[str, str] = {}
                output_chunk_ids = [
                    (o.get("data") or {}).get("chunkId")
                    for o in raw_outputs
                    if (o.get("data") or {}).get("chunkId")
                ]
                if not tools_enabled and output_chunk_ids:
                    search_data = await client.search(
                        inst_cfg["base_url"],
                        q["question"],
                        max(int(defaults["rag_top_k"]), 10),
                        tier_doc_ids,
                    )
                    for m_list in search_data.values():
                        if isinstance(m_list, list):
                            for item in m_list:
                                if "chunkId" in item and "content" in item:
                                    chunk_text_map[item["chunkId"]] = item["content"]

                missing_cids = [cid for cid in output_chunk_ids if cid not in chunk_text_map]
                if missing_cids:
                    db_texts = await asyncio.to_thread(
                        ctx.lookup_chunk_texts_from_db, inst_name, missing_cids
                    )
                    chunk_text_map.update(db_texts)

                enriched_sources = []
                for out_item in raw_outputs:
                    data = dict(out_item.get("data") or {})
                    cid = data.get("chunkId")
                    did = data.get("documentId")
                    doc_rec = ctx.docs_by_doc_id.get(did) if did else None
                    enriched_sources.append(
                        {
                            "toolName": out_item.get("toolName"),
                            "toolCallId": out_item.get("toolCallId"),
                            "chunkId": cid,
                            "documentId": did,
                            "file_id": doc_rec.file_id if doc_rec else None,
                            "filename": doc_rec.filename if doc_rec else None,
                            "paper_title": doc_rec.title if doc_rec else data.get("title"),
                            "pageIndex": data.get("pageIndex"),
                            "chunkIndex": data.get("chunkIndex"),
                            "position": data.get("position"),
                            "content": chunk_text_map.get(cid, "") if cid else "",
                        }
                    )

                complete_ev = stream_res["complete_event"]
                usage = complete_ev.get("usage") or meta.get("usage") or {}
                usage_by_turn = complete_ev.get("usageByTurn") or meta.get("usageByTurn") or []
                est_cost = ctx.estimate_cost_usd(
                    arm_cfg["model"],
                    input_tokens=usage.get("inputTokens", 0),
                    output_tokens=usage.get("outputTokens", 0),
                    thinking_tokens=usage.get("thinkingTokens", 0),
                )

                record = {
                    "status": "ok",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "mode": task.mode,
                    "arm": task.arm,
                    "instance": inst_name,
                    "provider_kind": arm_cfg["provider_kind"],
                    "model": arm_cfg["model"],
                    "reasoning_budget": arm_cfg["reasoning_budget"],
                    "tier": task.tier,
                    "qid": task.qid,
                    "question_type": q["type"],
                    "question_group": q["group"],
                    "question": q["question"],
                    "session_id": session_id,
                    "attempt": attempt + 1,
                    "ttft_s": stream_res["ttft_s"],
                    "total_s": stream_res["total_s"],
                    "stream_end_s": stream_res["stream_end_s"],
                    "model_turns": complete_ev.get("modelTurns", 1),
                    "tool_calls": complete_ev.get("toolCalls", 0),
                    "usage": usage,
                    "usageByTurn": usage_by_turn,
                    "estimated_cost_usd": round(est_cost, 6),
                    "answer_text": stream_res["answer_text"],
                    "thinking_text": stream_res["thinking_text"],
                    "sources": enriched_sources,
                    "stream_events": stream_res["events"],
                }
                async with write_lock:
                    with open(responses_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(record, ensure_ascii=False) + "\n")
                print(
                    f"[run ok] {task.mode} | {task.arm} ({inst_name}) | {task.tier} | {task.qid} "
                    f"-> ttft={record['ttft_s']}s total={record['total_s']}s "
                    f"turns={record['model_turns']} tools={record['tool_calls']} "
                    f"tokens={usage.get('totalTokens')}",
                    flush=True,
                )
                return record
        except Exception as exc:
            last_exc = exc
            print(
                f"[run warn] attempt {attempt + 1}/2 failed for {task.key}: {exc}",
                flush=True,
            )
            if attempt == 0:
                await asyncio.sleep(2.0)

    fail_record = {
        "status": "error",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "mode": task.mode,
        "arm": task.arm,
        "instance": inst_name,
        "model": arm_cfg["model"],
        "reasoning_budget": arm_cfg["reasoning_budget"],
        "tier": task.tier,
        "qid": task.qid,
        "question_type": q["type"],
        "question_group": q["group"],
        "error": str(last_exc),
    }
    async with write_lock:
        with open(responses_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(fail_record, ensure_ascii=False) + "\n")
    print(f"[run ERROR] {task.key}: {last_exc}", flush=True)
    return fail_record


async def run_evaluation(
    ctx: HarnessContext,
    mode_arg: str = "tools_off",
    arms_filter: list[str] | None = None,
    tiers_filter: list[str] | None = None,
    qids_filter: list[str] | None = None,
) -> dict[str, Any]:
    responses_path = ctx.run_dir / "responses.jsonl"
    all_tasks = build_task_list(ctx, mode_arg, arms_filter, tiers_filter, qids_filter)
    completed = load_completed_keys(responses_path)
    pending = [t for t in all_tasks if t.key not in completed]

    print(
        f"[run] total_planned={len(all_tasks)} already_completed={len(all_tasks) - len(pending)} "
        f"pending={len(pending)} run_dir={ctx.run_dir}",
        flush=True,
    )
    if not pending:
        return {"planned": len(all_tasks), "executed": 0, "errors": 0}

    timeout_s = float(ctx.cfg["concurrency"].get("request_timeout_seconds", 600))
    client = DKClient(timeout_s=timeout_s)
    gates = {name: InstanceGate() for name in ctx.cfg["instances"]}
    write_lock = asyncio.Lock()

    try:
        # Ensure all required instances are up before starting
        needed_instances = {ctx.cfg["arms"][t.arm]["instance"] for t in pending}
        for inst_name in sorted(needed_instances):
            await client.ensure_instance_up(ctx.cfg["instances"][inst_name])

        # Partition into sequential Gemma instance blocks and 4-way parallel Vertex tasks
        gemma_by_instance: dict[str, list[RunTask]] = {}
        vertex_tasks: list[RunTask] = []
        for t in pending:
            arm_cfg = ctx.cfg["arms"][t.arm]
            if arm_cfg.get("is_local_gemma"):
                gemma_by_instance.setdefault(arm_cfg["instance"], []).append(t)
            else:
                vertex_tasks.append(t)

        async def _gemma_worker() -> list[dict[str, Any]]:
            out: list[dict[str, Any]] = []
            # Deterministic instance order: nomic (A1) first, then gemini (A2)
            for inst_name in [k for k in ctx.cfg["instances"] if k in gemma_by_instance]:
                block = gemma_by_instance[inst_name]
                if not block:
                    continue
                mem_before = log_memory_event(
                    ctx.run_dir,
                    "before_gemma_block",
                    {"instance": inst_name, "tasks": len(block)},
                )
                print(
                    f"[gemma block start] instance={inst_name} tasks={len(block)} "
                    f"avail_gib={mem_before.get('mem_gib', {}).get('available')}",
                    flush=True,
                )
                for task in block:
                    res = await execute_single_task(
                        ctx, client, gates, write_lock, responses_path, task
                    )
                    out.append(res)

                mem_loaded = log_memory_event(
                    ctx.run_dir,
                    "after_gemma_block_before_restart",
                    {"instance": inst_name, "tasks": len(block)},
                )
                print(
                    f"[gemma block done] instance={inst_name} (loaded avail_gib="
                    f"{mem_loaded.get('mem_gib', {}).get('available')}); restarting {inst_name}...",
                    flush=True,
                )

                if ctx.cfg["concurrency"].get("restart_instance_after_gemma_block", True):
                    async with gates[inst_name].exclusive_restart():
                        await client.restart_instance(ctx.cfg["instances"][inst_name])
                    mem_after = log_memory_event(
                        ctx.run_dir,
                        "after_gemma_block_restarted",
                        {"instance": inst_name},
                    )
                    print(
                        f"[gemma unloaded] instance={inst_name} ready; "
                        f"avail_gib={mem_after.get('mem_gib', {}).get('available')}",
                        flush=True,
                    )
            return out

        vertex_sem = asyncio.Semaphore(int(ctx.cfg["concurrency"].get("vertex_max_concurrent", 4)))

        async def _vertex_one(task: RunTask) -> dict[str, Any]:
            async with vertex_sem:
                return await execute_single_task(
                    ctx, client, gates, write_lock, responses_path, task
                )

        async def _vertex_worker() -> list[dict[str, Any]]:
            if not vertex_tasks:
                return []
            return list(await asyncio.gather(*(_vertex_one(t) for t in vertex_tasks)))

        t_start = time.perf_counter()
        if ctx.cfg["concurrency"].get("parallel_vertex_with_gemma", True):
            gemma_res, vertex_res = await asyncio.gather(_gemma_worker(), _vertex_worker())
        else:
            gemma_res = await _gemma_worker()
            vertex_res = await _vertex_worker()

        all_res = gemma_res + vertex_res
        errors = sum(1 for r in all_res if r.get("status") != "ok")
        wall_s = round(time.perf_counter() - t_start, 2)
        print(
            f"[run finished] executed={len(all_res)} errors={errors} wall_s={wall_s}s",
            flush=True,
        )
        return {"planned": len(all_tasks), "executed": len(all_res), "errors": errors, "wall_s": wall_s}
    finally:
        await client.close()
