from __future__ import annotations

import asyncio
import json
import os
import subprocess
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .dk_client import DKClient, log_memory_event
from .v2_config import V2Context


@dataclass(frozen=True)
class V2RunTask:
    arm: str
    qid: str

    @property
    def key(self) -> tuple[str, str]:
        return (self.arm, self.qid)


def _read_pid_environ(working_dir: Path) -> dict[str, str]:
    pid_file = working_dir / "server.pid"
    if not pid_file.exists():
        return {}
    pid = pid_file.read_text(encoding="utf-8").strip()
    env_path = Path(f"/proc/{pid}/environ")
    if not env_path.exists():
        return {}
    raw = env_path.read_bytes().split(b"\x00")
    out: dict[str, str] = {}
    for item in raw:
        if b"=" in item:
            k, v = item.split(b"=", 1)
            out[k.decode("utf-8", errors="replace")] = v.decode("utf-8", errors="replace")
    return out


async def _start_instance_with_env(
    client: DKClient,
    inst_cfg: dict[str, Any],
    env_overrides: dict[str, str] | None = None,
    force_restart: bool = False,
) -> dict[str, Any]:
    env = os.environ.copy()
    if env_overrides:
        for k, v in env_overrides.items():
            env[str(k)] = str(v)

    if force_restart:
        await asyncio.to_thread(subprocess.run, [inst_cfg["stop_script"]], check=True)
        await asyncio.to_thread(subprocess.run, [inst_cfg["start_script"]], env=env, check=True)
        return await client.wait_embedding_ready(inst_cfg["base_url"], timeout_s=120.0)

    try:
        return await client.wait_embedding_ready(inst_cfg["base_url"], timeout_s=3.0)
    except Exception:
        await asyncio.to_thread(subprocess.run, [inst_cfg["start_script"]], env=env, check=True)
        return await client.wait_embedding_ready(inst_cfg["base_url"], timeout_s=120.0)


def _classify_tool_label(raw_label: str) -> str:
    low = (raw_label or "").strip().lower()
    if low == "search" or low.startswith("searched "):
        return "search"
    if low == "read_chunks" or low.startswith("read chunk"):
        return "read_chunks"
    if low == "corpus_details" or "corpus detail" in low:
        return "corpus_details"
    return "other"


def _count_tool_calls(trace: list[dict[str, Any]], stream_events: list[dict[str, Any]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    raw_counts: Counter[str] = Counter()
    used_trace = False
    for item in trace or []:
        if isinstance(item, dict) and item.get("kind") == "tool":
            used_trace = True
            label = str(item.get("name") or item.get("title") or "other")
            bucket = _classify_tool_label(label)
            counts[bucket] += 1
            raw_counts[bucket] += 1

    if not used_trace:
        # Fallback to stream progress events
        seen_ids: set[str] = set()
        for ev in stream_events or []:
            if ev.get("type") != "agent":
                continue
            prog = ev.get("progress") or {}
            if prog.get("kind") == "tool" and prog.get("status") in ("completed", "failed"):
                tr = prog.get("trace") or {}
                tid = str(tr.get("id") or f"{prog.get('name')}-{len(seen_ids)}")
                if tid in seen_ids:
                    continue
                seen_ids.add(tid)
                label = str(prog.get("name") or tr.get("title") or "other")
                bucket = _classify_tool_label(label)
                counts[bucket] += 1
                raw_counts[bucket] += 1

    return {
        "search": int(counts.get("search", 0)),
        "read_chunks": int(counts.get("read_chunks", 0)),
        "corpus_details": int(counts.get("corpus_details", 0)),
        "other": int(counts.get("other", 0)),
        "raw_counts": dict(raw_counts),
    }


def _normalize_usage(u: dict[str, Any] | None) -> dict[str, int | None]:
    u = u or {}
    return {
        "inputTokens": int(u["inputTokens"]) if isinstance(u.get("inputTokens"), (int, float)) else 0,
        "outputTokens": int(u["outputTokens"]) if isinstance(u.get("outputTokens"), (int, float)) else 0,
        "thinkingTokens": int(u["thinkingTokens"]) if isinstance(u.get("thinkingTokens"), (int, float)) else 0,
        "cachedTokens": int(u["cachedTokens"]) if isinstance(u.get("cachedTokens"), (int, float)) else None,
        "totalTokens": int(u["totalTokens"]) if isinstance(u.get("totalTokens"), (int, float)) else 0,
    }


def load_completed_v2_keys(responses_path: Path) -> set[tuple[str, str]]:
    if not responses_path.exists():
        return set()
    done: set[tuple[str, str]] = set()
    with open(responses_path, encoding="utf-8") as f:
        for ln in f:
            s = ln.strip()
            if not s:
                continue
            rec = json.loads(s)
            if rec.get("status") in ("ok", "timeout", "cost_cap_aborted"):
                done.add((rec["arm"], rec["qid"]))
    return done


async def _abort_session(client: DKClient, base_url: str, session_id: str) -> dict[str, Any]:
    try:
        resp = await client._client.post(f"{base_url}/sessions/{session_id}/abort", timeout=15.0)
        return resp.json() if resp.status_code == 200 else {"status_code": resp.status_code}
    except Exception as exc:
        return {"error": str(exc)}


async def _stream_message_with_cost_guard(
    ctx: V2Context,
    client: DKClient,
    base_url: str,
    session_id: str,
    payload: dict[str, Any],
    model_id: str,
    per_question_cap_usd: float,
    is_local_gemma: bool,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    ttft_s: float | None = None
    complete_s: float | None = None
    events: list[dict[str, Any]] = []
    text_parts: list[str] = []
    reasoning_by_id: dict[str, str] = {}
    complete_ev: dict[str, Any] | None = None
    stream_error: str | None = None

    live_turns_usage: list[dict[str, Any]] = []
    aborted_for_cost = False
    abort_info: dict[str, Any] | None = None

    async with client._client.stream(
        "POST",
        f"{base_url}/sessions/{session_id}/messages",
        json=payload,
    ) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            now = time.perf_counter()
            s = line.strip()
            if not s:
                continue
            ev = json.loads(s)
            events.append(ev)
            etype = ev.get("type")
            if etype == "text":
                delta = ev.get("delta", "")
                if delta and ttft_s is None:
                    ttft_s = now - t0
                text_parts.append(delta)
            elif etype == "text-reset":
                text_parts.clear()
                ttft_s = None
            elif etype == "agent":
                prog = ev.get("progress") or {}
                trace = prog.get("trace")
                if isinstance(trace, dict) and trace.get("kind") == "reasoning":
                    reasoning_by_id[trace.get("id", "reasoning-1")] = trace.get("output", "")
                if (
                    prog.get("kind") == "model"
                    and prog.get("status") == "completed"
                    and isinstance(prog.get("usage"), dict)
                ):
                    tu = _normalize_usage(prog["usage"])
                    live_turns_usage.append(tu)
                    if not is_local_gemma and per_question_cap_usd > 0:
                        sum_in = sum(x["inputTokens"] or 0 for x in live_turns_usage)
                        sum_out = sum(x["outputTokens"] or 0 for x in live_turns_usage)
                        sum_th = sum(x["thinkingTokens"] or 0 for x in live_turns_usage)
                        sum_c = sum(x["cachedTokens"] or 0 for x in live_turns_usage)
                        est = ctx.estimate_costs(
                            model_id,
                            input_tokens=sum_in,
                            output_tokens=sum_out,
                            thinking_tokens=sum_th,
                            cached_tokens=sum_c,
                        )
                        # Guard on effective (cached-discounted) running cost
                        if est["cost_with_cache_usd"] >= per_question_cap_usd:
                            aborted_for_cost = True
                            abort_info = await _abort_session(client, base_url, session_id)
                            break
            elif etype == "complete":
                complete_s = now - t0
                complete_ev = ev
            elif etype == "error":
                stream_error = ev.get("message", "Unknown stream error")

    stream_end_s = time.perf_counter() - t0
    if aborted_for_cost:
        return {
            "aborted_for_cost": True,
            "abort_info": abort_info,
            "live_turns_usage": live_turns_usage,
            "ttft_s": round(ttft_s, 4) if ttft_s is not None else None,
            "total_s": round(stream_end_s, 4),
            "answer_text": "".join(text_parts),
            "thinking_text": "\n".join(v for v in reasoning_by_id.values() if v),
            "complete_event": None,
            "events": events,
        }
    if stream_error:
        raise RuntimeError(f"DK stream error: {stream_error}")
    if complete_ev is None:
        raise RuntimeError("DK stream ended without a 'complete' event")

    return {
        "aborted_for_cost": False,
        "abort_info": None,
        "live_turns_usage": live_turns_usage,
        "ttft_s": round(ttft_s, 4) if ttft_s is not None else None,
        "total_s": round(complete_s if complete_s is not None else stream_end_s, 4),
        "stream_end_s": round(stream_end_s, 4),
        "answer_text": "".join(text_parts),
        "thinking_text": "\n".join(v for v in reasoning_by_id.values() if v),
        "complete_event": complete_ev,
        "events": events,
    }


async def _get_all_active_doc_ids(client: DKClient, base_url: str) -> list[str]:
    resp = await client._client.get(f"{base_url}/documents/ids", params={"mode": "active"})
    resp.raise_for_status()
    return list(resp.json().get("ids") or [])


async def _execute_v2_task(
    ctx: V2Context,
    client: DKClient,
    doc_ids: list[str],
    write_lock: asyncio.Lock,
    stop_event: asyncio.Event,
    responses_path: Path,
    task: V2RunTask,
) -> dict[str, Any] | None:
    if stop_event.is_set():
        return None

    arm_cfg = ctx.cfg["arms"][task.arm]
    inst_name = arm_cfg["instance"]
    inst_cfg = ctx.cfg["instances"][inst_name]
    defaults = ctx.cfg["chat_defaults"]
    limits = ctx.cfg["limits"]
    q = ctx.questions_by_id[task.qid]

    mode = str(arm_cfg["mode"])  # "default" or "agent"
    tools_enabled = mode == "agent"
    agent_max_turns = int(arm_cfg.get("agent_max_turns", 20 if tools_enabled else 1))
    rag_top_k = int(arm_cfg.get("rag_top_k", 15))
    timeout_s = float(limits.get("question_timeout_seconds", 900.0))
    max_timeout_retries = min(1, int(limits.get("max_timeout_retries", 0)))
    max_error_retries = int(limits.get("max_error_retries", 1))
    is_gemma = bool(arm_cfg.get("is_local_gemma", False))

    if not is_gemma and ctx.current_spend_usd(use_no_discount=False) >= ctx.spend_cap_usd():
        stop_event.set()
        print(
            f"[v2-run STOP] Spend cap ${ctx.spend_cap_usd():.2f} reached before {task.key}",
            flush=True,
        )
        return None

    timeout_attempts = 0
    error_attempts = 0
    attempt_num = 0
    last_exc: Exception | None = None
    last_wall_s = 0.0
    last_session_id: str | None = None

    while True:
        attempt_num += 1
        t0 = time.perf_counter()
        try:
            provider_id = await client.resolve_provider_id(
                inst_name, inst_cfg, arm_cfg["provider_kind"]
            )
            session_id = await client.create_session(inst_cfg["base_url"])
            last_session_id = session_id

            max_tokens = arm_cfg.get("max_tokens", defaults.get("max_tokens"))
            temperature = arm_cfg.get("temperature", defaults.get("temperature"))
            top_k = arm_cfg.get("top_k", defaults.get("top_k"))
            payload = {
                "message": q["question"],
                "skill_id": None,
                "model_id": arm_cfg["model"],
                "provider_id": provider_id,
                **({"max_tokens": int(max_tokens)} if max_tokens is not None else {}),
                **({"temperature": float(temperature)} if temperature is not None else {}),
                **({"top_k": int(top_k)} if top_k is not None else {}),
                "reasoning_budget": int(arm_cfg["reasoning_budget"]),
                "agent_max_turns": agent_max_turns,
                "tools_enabled": tools_enabled,
                "enabled_tools": list(defaults["agent_enabled_tools"]) if tools_enabled else [],
                "conversational": False,
                "prompt_template_id": defaults.get("prompt_template_id"),
                "persona": defaults.get("persona", ""),
                "document_ids": doc_ids,
                "rag_top_k": rag_top_k,
                "search_enabled": True,
            }

            stream_res = await asyncio.wait_for(
                _stream_message_with_cost_guard(
                    ctx=ctx,
                    client=client,
                    base_url=inst_cfg["base_url"],
                    session_id=session_id,
                    payload=payload,
                    model_id=arm_cfg["model"],
                    per_question_cap_usd=ctx.per_question_cost_cap_usd(),
                    is_local_gemma=is_gemma,
                ),
                timeout=timeout_s,
            )
            wall_time_s = round(time.perf_counter() - t0, 4)

            if stream_res.get("aborted_for_cost"):
                ubt = stream_res.get("live_turns_usage") or []
                sum_in = sum(x["inputTokens"] or 0 for x in ubt)
                sum_out = sum(x["outputTokens"] or 0 for x in ubt)
                sum_th = sum(x["thinkingTokens"] or 0 for x in ubt)
                sum_c = sum(x["cachedTokens"] or 0 for x in ubt)
                has_c = any(x["cachedTokens"] is not None for x in ubt)
                agg_u = {
                    "inputTokens": sum_in,
                    "outputTokens": sum_out,
                    "thinkingTokens": sum_th,
                    "cachedTokens": sum_c if has_c else None,
                    "totalTokens": sum_in + sum_out + sum_th,
                }
                costs = ctx.estimate_costs(
                    arm_cfg["model"],
                    input_tokens=sum_in,
                    output_tokens=sum_out,
                    thinking_tokens=sum_th,
                    cached_tokens=sum_c,
                )
                tool_counts = _count_tool_calls([], stream_res["events"])
                cache_frac = round(sum_c / sum_in, 4) if sum_in > 0 else 0.0
                ab_rec = {
                    "status": "cost_cap_aborted",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "arm": task.arm,
                    "qid": task.qid,
                    "category": q["category"],
                    "question_type": q["type"],
                    "expected_behavior": q.get("expected_behavior", "answer"),
                    "rung": q.get("rung"),
                    "instance": inst_name,
                    "provider_kind": arm_cfg["provider_kind"],
                    "model": arm_cfg["model"],
                    "mode": mode,
                    "search_type": arm_cfg.get("search_type", "hybrid"),
                    "rag_top_k": rag_top_k,
                    "agent_max_turns": agent_max_turns,
                    "reasoning_budget": int(arm_cfg["reasoning_budget"]),
                    "question": q["question"],
                    "session_id": session_id,
                    "attempt": attempt_num,
                    "wall_time_s": wall_time_s,
                    "ttft_s": stream_res["ttft_s"],
                    "model_turns": len(ubt),
                    "tool_turns": max(0, len(ubt) - 1),
                    "tool_calls_total": sum(tool_counts[k] for k in ("search", "read_chunks", "corpus_details", "other")),
                    "tool_calls_by_name": {k: tool_counts[k] for k in ("search", "read_chunks", "corpus_details", "other")},
                    "hit_turn_cap": False,
                    "hit_timeout": False,
                    "hit_cost_cap": True,
                    "abort_info": stream_res.get("abort_info"),
                    "cached_tokens_captured": has_c,
                    "cache_hit_fraction": cache_frac,
                    "usage": agg_u,
                    "usage_by_turn": ubt,
                    "cost_no_discount_usd": costs["cost_no_discount_usd"],
                    "cost_with_cache_usd": costs["cost_with_cache_usd"],
                    "cached_price_estimated": costs["cached_price_estimated"],
                    "answer_text": "",
                    "thinking_text": stream_res["thinking_text"],
                    "sources": [],
                    "error": f"Aborted after {len(ubt)} turns: running cost ${costs['cost_with_cache_usd']:.4f} >= ${ctx.per_question_cost_cap_usd():.2f}",
                }
                async with write_lock:
                    with open(responses_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(ab_rec, ensure_ascii=False) + "\n")
                    sp = ctx.record_spend(
                        source="pilot_gen_cost_aborted",
                        key=f"{task.arm}:{task.qid}",
                        model_id=arm_cfg["model"],
                        input_tokens=sum_in,
                        output_tokens=sum_out,
                        thinking_tokens=sum_th,
                        cached_tokens=sum_c,
                    )
                    print(
                        f"[v2-run COST-ABORT] {task.arm} | {task.qid} after {len(ubt)} turns "
                        f"in={sum_in} cached={sum_c} ({100*cache_frac:.1f}%) "
                        f"cost=${costs['cost_with_cache_usd']:.4f} | running_cached=${sp['running_with_cache_usd']:.4f}",
                        flush=True,
                    )
                    if sp["running_with_cache_usd"] >= ctx.spend_cap_usd():
                        stop_event.set()
                return ab_rec

            sess_msgs = await client.get_session_messages(inst_cfg["base_url"], session_id)
            asst_msg = next((m for m in sess_msgs if m.get("role") == "assistant"), None) or {}
            meta = asst_msg.get("metadata") or {}
            agent_meta = meta.get("agent") or {}
            trace = agent_meta.get("trace") or []
            raw_outputs = meta.get("outputs") or []

            # Enrich cited/retrieved sources with chunk content from app.db
            output_chunk_ids = [
                (o.get("data") or {}).get("chunkId")
                for o in raw_outputs
                if (o.get("data") or {}).get("chunkId")
            ]
            chunk_text_map = await asyncio.to_thread(
                ctx.lookup_chunk_texts_from_db, inst_name, output_chunk_ids
            )
            enriched_sources = []
            for out_item in raw_outputs:
                data = dict(out_item.get("data") or {})
                cid = data.get("chunkId")
                did = data.get("documentId")
                p_rec = ctx.papers_by_doc_id.get(did) if did else None
                enriched_sources.append(
                    {
                        "toolName": out_item.get("toolName"),
                        "toolCallId": out_item.get("toolCallId"),
                        "chunkId": cid,
                        "documentId": did,
                        "file_id": p_rec.file_id if p_rec else None,
                        "title_group": p_rec.title_group if p_rec else None,
                        "filename": p_rec.filename if p_rec else None,
                        "paper_title": p_rec.title if p_rec else data.get("title"),
                        "pageIndex": data.get("pageIndex"),
                        "chunkIndex": data.get("chunkIndex"),
                        "position": data.get("position"),
                        "content": chunk_text_map.get(cid, "") if cid else "",
                    }
                )

            complete_ev = stream_res["complete_event"]
            raw_usage = complete_ev.get("usage") or meta.get("usage") or {}
            raw_ubt = complete_ev.get("usageByTurn") or meta.get("usageByTurn") or []
            usage = _normalize_usage(raw_usage)
            usage_by_turn = [_normalize_usage(t) for t in raw_ubt]
            cached_captured = (
                usage["cachedTokens"] is not None
                or any(t["cachedTokens"] is not None for t in usage_by_turn)
            )
            cached_tok_total = int(usage["cachedTokens"] or 0)
            in_tok_total = int(usage["inputTokens"] or 0)
            cache_hit_fraction = round(cached_tok_total / in_tok_total, 4) if in_tok_total > 0 else 0.0

            model_turns = int(complete_ev.get("modelTurns") or agent_meta.get("modelTurns") or 1)
            tool_turns = int(agent_meta.get("toolTurns") or 0)
            tool_counts = _count_tool_calls(trace, stream_res["events"])
            tool_calls_total = int(
                complete_ev.get("toolCalls")
                if complete_ev.get("toolCalls") is not None
                else (
                    tool_counts["search"]
                    + tool_counts["read_chunks"]
                    + tool_counts["corpus_details"]
                    + tool_counts["other"]
                )
            )
            hit_turn_cap = bool(tools_enabled and tool_turns >= agent_max_turns)

            costs = ctx.estimate_costs(
                arm_cfg["model"],
                input_tokens=usage["inputTokens"] or 0,
                output_tokens=usage["outputTokens"] or 0,
                thinking_tokens=usage["thinkingTokens"] or 0,
                cached_tokens=cached_tok_total,
            )

            record = {
                "status": "ok",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "arm": task.arm,
                "qid": task.qid,
                "category": q["category"],
                "question_type": q["type"],
                "expected_behavior": q.get("expected_behavior", "answer"),
                "rung": q.get("rung"),
                "instance": inst_name,
                "provider_kind": arm_cfg["provider_kind"],
                "model": arm_cfg["model"],
                "mode": mode,
                "search_type": arm_cfg.get("search_type", "hybrid"),
                "rag_top_k": rag_top_k,
                "agent_max_turns": agent_max_turns,
                "reasoning_budget": int(arm_cfg["reasoning_budget"]),
                "question": q["question"],
                "session_id": session_id,
                "attempt": attempt_num,
                "wall_time_s": wall_time_s,
                "ttft_s": stream_res["ttft_s"],
                "complete_s": stream_res["total_s"],
                "model_turns": model_turns,
                "tool_turns": tool_turns,
                "tool_calls_total": tool_calls_total,
                "tool_calls_by_name": {
                    "search": tool_counts["search"],
                    "read_chunks": tool_counts["read_chunks"],
                    "corpus_details": tool_counts["corpus_details"],
                    "other": tool_counts["other"],
                },
                "tool_calls_raw_counts": tool_counts["raw_counts"],
                "hit_turn_cap": hit_turn_cap,
                "hit_timeout": False,
                "hit_cost_cap": False,
                "context_window_tokens": agent_meta.get("contextWindowTokens"),
                "cached_tokens_captured": cached_captured,
                "cache_hit_fraction": cache_hit_fraction,
                "usage": usage,
                "usage_by_turn": usage_by_turn,
                "cost_no_discount_usd": costs["cost_no_discount_usd"],
                "cost_with_cache_usd": costs["cost_with_cache_usd"],
                "cached_price_estimated": costs["cached_price_estimated"],
                "answer_text": stream_res["answer_text"],
                "thinking_text": stream_res["thinking_text"],
                "sources": enriched_sources,
                "complete_event": complete_ev,
                "session_metadata": meta,
            }

            async with write_lock:
                with open(responses_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                spend_rec = ctx.record_spend(
                    source="pilot_gen",
                    key=f"{task.arm}:{task.qid}",
                    model_id=arm_cfg["model"],
                    input_tokens=usage["inputTokens"] or 0,
                    output_tokens=usage["outputTokens"] or 0,
                    thinking_tokens=usage["thinkingTokens"] or 0,
                    cached_tokens=cached_tok_total,
                )
                print(
                    f"[v2-run ok] {task.arm} ({arm_cfg['model']}) | {task.qid} | "
                    f"time={wall_time_s:.1f}s turns={model_turns}(tool={tool_turns}) "
                    f"tools={record['tool_calls_by_name']} "
                    f"in={usage['inputTokens']} cached={usage['cachedTokens']}({100*cache_hit_fraction:.1f}%) "
                    f"out={usage['outputTokens']} th={usage['thinkingTokens']} "
                    f"cap={hit_turn_cap} cost=${costs['cost_no_discount_usd']:.4f} "
                    f"(cached=${costs['cost_with_cache_usd']:.4f}) | "
                    f"running_cached=${spend_rec['running_with_cache_usd']:.4f}",
                    flush=True,
                )
                if not is_gemma and spend_rec["running_with_cache_usd"] >= ctx.spend_cap_usd():
                    print(
                        f"[v2-run STOP] Spend cap ${ctx.spend_cap_usd():.2f} reached!",
                        flush=True,
                    )
                    stop_event.set()
            return record

        except asyncio.TimeoutError as exc:
            last_wall_s = round(time.perf_counter() - t0, 4)
            last_exc = exc
            timeout_attempts += 1
            if last_session_id:
                await _abort_session(client, inst_cfg["base_url"], last_session_id)
            print(
                f"[v2-run TIMEOUT] {task.key} attempt {attempt_num} exceeded {timeout_s:.0f}s "
                f"(wall={last_wall_s:.1f}s) — server abort requested",
                flush=True,
            )
            if timeout_attempts > max_timeout_retries:
                fail_rec = {
                    "status": "timeout",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "arm": task.arm,
                    "qid": task.qid,
                    "category": q["category"],
                    "question_type": q["type"],
                    "expected_behavior": q.get("expected_behavior", "answer"),
                    "rung": q.get("rung"),
                    "instance": inst_name,
                    "provider_kind": arm_cfg["provider_kind"],
                    "model": arm_cfg["model"],
                    "mode": mode,
                    "search_type": arm_cfg.get("search_type", "hybrid"),
                    "rag_top_k": rag_top_k,
                    "agent_max_turns": agent_max_turns,
                    "reasoning_budget": int(arm_cfg["reasoning_budget"]),
                    "question": q["question"],
                    "session_id": last_session_id,
                    "attempt": attempt_num,
                    "wall_time_s": last_wall_s,
                    "ttft_s": None,
                    "model_turns": 0,
                    "tool_turns": 0,
                    "tool_calls_total": 0,
                    "tool_calls_by_name": {"search": 0, "read_chunks": 0, "corpus_details": 0, "other": 0},
                    "hit_turn_cap": False,
                    "hit_timeout": True,
                    "cached_tokens_captured": False,
                    "usage": _normalize_usage({}),
                    "usage_by_turn": [],
                    "cost_no_discount_usd": 0.0,
                    "cost_with_cache_usd": 0.0,
                    "cached_price_estimated": False,
                    "answer_text": "",
                    "thinking_text": "",
                    "sources": [],
                    "error": f"Timed out after {timeout_s:.0f}s",
                }
                async with write_lock:
                    with open(responses_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(fail_rec, ensure_ascii=False) + "\n")
                return fail_rec
            await asyncio.sleep(2.0)

        except Exception as exc:
            last_wall_s = round(time.perf_counter() - t0, 4)
            last_exc = exc
            error_attempts += 1
            print(
                f"[v2-run WARN] {task.key} attempt {attempt_num} failed ({type(exc).__name__}): {exc}",
                flush=True,
            )
            if error_attempts > max_error_retries:
                fail_rec = {
                    "status": "error",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "arm": task.arm,
                    "qid": task.qid,
                    "category": q["category"],
                    "question_type": q["type"],
                    "expected_behavior": q.get("expected_behavior", "answer"),
                    "rung": q.get("rung"),
                    "instance": inst_name,
                    "provider_kind": arm_cfg["provider_kind"],
                    "model": arm_cfg["model"],
                    "mode": mode,
                    "search_type": arm_cfg.get("search_type", "hybrid"),
                    "rag_top_k": rag_top_k,
                    "agent_max_turns": agent_max_turns,
                    "reasoning_budget": int(arm_cfg["reasoning_budget"]),
                    "question": q["question"],
                    "session_id": last_session_id,
                    "attempt": attempt_num,
                    "wall_time_s": last_wall_s,
                    "ttft_s": None,
                    "model_turns": 0,
                    "tool_turns": 0,
                    "tool_calls_total": 0,
                    "tool_calls_by_name": {"search": 0, "read_chunks": 0, "corpus_details": 0, "other": 0},
                    "hit_turn_cap": False,
                    "hit_timeout": False,
                    "cached_tokens_captured": False,
                    "usage": _normalize_usage({}),
                    "usage_by_turn": [],
                    "cost_no_discount_usd": 0.0,
                    "cost_with_cache_usd": 0.0,
                    "cached_price_estimated": False,
                    "answer_text": "",
                    "thinking_text": "",
                    "sources": [],
                    "error": f"{type(exc).__name__}: {exc}",
                }
                async with write_lock:
                    with open(responses_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(fail_rec, ensure_ascii=False) + "\n")
                return fail_rec
            await asyncio.sleep(3.0)


async def run_v2_evaluation(
    ctx: V2Context,
    arms_filter: list[str] | None = None,
    qids_filter: list[str] | None = None,
    pilot_only: bool = False,
    vertex_concurrency: int | None = None,
) -> None:
    arms = arms_filter or list(ctx.cfg["arms"].keys())
    if qids_filter:
        qids = [qid for qid in qids_filter if qid in ctx.questions_by_id]
    elif pilot_only:
        qids = list(ctx.cfg.get("pilot_questions") or [])
    else:
        qids = [q["qid"] for q in ctx.questions]

    responses_path = ctx.run_dir / "responses_v2.jsonl"
    completed = load_completed_v2_keys(responses_path)

    gemma_arms = [a for a in arms if ctx.cfg["arms"][a].get("is_local_gemma")]
    vertex_arms = [a for a in arms if not ctx.cfg["arms"][a].get("is_local_gemma")]

    timeout_s = float(ctx.cfg["limits"].get("question_timeout_seconds", 900.0))
    client = DKClient(timeout_s=timeout_s + 60.0)
    write_lock = asyncio.Lock()
    stop_event = asyncio.Event()

    try:
        # 1) Local Gemma blocks — strictly one instance at a time, restart + free -g before/after
        for arm in gemma_arms:
            pending = [V2RunTask(arm=arm, qid=qid) for qid in qids if (arm, qid) not in completed]
            if not pending:
                print(f"[v2-run] Gemma arm {arm}: all {len(qids)} questions already completed.")
                continue

            arm_cfg = ctx.cfg["arms"][arm]
            inst_name = arm_cfg["instance"]
            inst_cfg = ctx.cfg["instances"][inst_name]

            # Ensure no other instance has Gemma loaded
            for other_name, other_cfg in ctx.cfg["instances"].items():
                if other_name != inst_name:
                    await asyncio.to_thread(subprocess.run, [other_cfg["stop_script"]], check=False)

            mem_before = log_memory_event(ctx.run_dir, f"gemma_block_before_{arm}", {"arm": arm, "instance": inst_name})
            print(f"[v2-run] Gemma {arm} start free -g:\n{mem_before['raw']}", flush=True)

            await _start_instance_with_env(
                client, inst_cfg, env_overrides=arm_cfg.get("env_overrides"), force_restart=True
            )
            doc_ids = await _get_all_active_doc_ids(client, inst_cfg["base_url"])
            print(f"[v2-run] Gemma {arm} ({inst_name}): running {len(pending)} questions on {len(doc_ids)} docs...", flush=True)

            for task in pending:
                await _execute_v2_task(ctx, client, doc_ids, write_lock, stop_event, responses_path, task)

            log_memory_event(ctx.run_dir, f"gemma_block_after_run_before_restart_{arm}", {"arm": arm, "instance": inst_name})
            if ctx.cfg["limits"].get("restart_instance_after_gemma_block", True):
                print(f"[v2-run] Restarting {inst_name} after Gemma block {arm} to free memory...", flush=True)
                await client.restart_instance(inst_cfg)
            mem_after = log_memory_event(ctx.run_dir, f"gemma_block_after_restart_{arm}", {"arm": arm, "instance": inst_name})
            print(f"[v2-run] Gemma {arm} end free -g (after restart):\n{mem_after['raw']}", flush=True)

        # 2) Vertex arms — start target instance with env_overrides (e.g. VERTEX_CONTEXT_WINDOW_TOKENS=200000)
        if vertex_arms and not stop_event.is_set():
            v_conc = int(vertex_concurrency or ctx.cfg["limits"].get("vertex_max_concurrent", 3))
            sem = asyncio.Semaphore(v_conc)

            # Group by (instance, sorted env_overrides)
            grouped: dict[tuple[str, tuple[tuple[str, str], ...]], list[str]] = {}
            for arm in vertex_arms:
                arm_cfg = ctx.cfg["arms"][arm]
                env_items = tuple(sorted((str(k), str(v)) for k, v in (arm_cfg.get("env_overrides") or {}).items()))
                grouped.setdefault((arm_cfg["instance"], env_items), []).append(arm)

            for (inst_name, env_items), group_arms in grouped.items():
                pending = []
                for arm in group_arms:
                    arm_qids = (
                        qids
                        if qids_filter
                        else list(ctx.cfg["arms"][arm].get("default_questions") or qids)
                    )
                    for qid in arm_qids:
                        if (arm, qid) not in completed:
                            pending.append(V2RunTask(arm=arm, qid=qid))
                if not pending:
                    print(f"[v2-run] Vertex arms {group_arms}: all tasks already completed.")
                    continue

                inst_cfg = ctx.cfg["instances"][inst_name]
                env_dict = dict(env_items)
                print(f"[v2-run] Starting {inst_name} with env overrides {env_dict} for arms {group_arms}...", flush=True)
                await _start_instance_with_env(client, inst_cfg, env_overrides=env_dict, force_restart=True)
                proc_env = _read_pid_environ(Path(inst_cfg["working_dir"]))
                env_check = {
                    "instance": inst_name,
                    "requested_env": env_dict,
                    "observed_in_proc_environ": {k: proc_env.get(k) for k in env_dict},
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
                with open(ctx.run_dir / "env_check.json", "w", encoding="utf-8") as f:
                    json.dump(env_check, f, indent=2)
                print(f"[v2-run] Env check: {env_check}", flush=True)

                doc_ids = await _get_all_active_doc_ids(client, inst_cfg["base_url"])
                print(
                    f"[v2-run] Vertex arms {group_arms} ({inst_name}): running {len(pending)} tasks "
                    f"(concurrency={v_conc}) on {len(doc_ids)} docs...",
                    flush=True,
                )

                async def _bounded(t: V2RunTask) -> None:
                    async with sem:
                        await _execute_v2_task(ctx, client, doc_ids, write_lock, stop_event, responses_path, t)

                await asyncio.gather(*[asyncio.create_task(_bounded(t)) for t in pending])
    finally:
        await client.close()
