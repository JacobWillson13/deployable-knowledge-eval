#!/usr/bin/env python3
"""Step 6: Final consolidated evaluation runner (v2_final) for Deployable Knowledge."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dkeval.config import load_context as load_v1_context
from dkeval.dk_client import DKClient
from dkeval.v2_config import V2Context, load_v2_context
from dkeval.v2_grader import CorpusMatcher, grade_single_answer
from dkeval.v2_runner import (
    _abort_session,
    _count_tool_calls,
    _get_all_active_doc_ids,
    _normalize_usage,
)
from dkeval.vertex_judge import VertexJudgeClient
from dkeval.followup_helpers import (
    ATTRIBUTION_JUDGE_SYSTEM,
    ORACLE_SYSTEM_PROMPT,
    format_blind_chunks_received,
    format_tools_off_context,
    load_ordered_gold_chunks,
)

RUN_DIR_NAME = "v2_final"
# User-set safety cap (USD); override via DK_SPEND_CAP_USD.
STEP6_SPEND_CAP_USD = float(os.environ.get("DK_SPEND_CAP_USD", "10.0"))
LADDER_QIDS = ["v2_01", "v2_02", "v2_03", "v2_04", "v2_05", "v2_20", "v2_21"]

FALLBACK_EMPTY_MESSAGES = (
    "I couldn't produce a final response within the configured tool-turn limit.",
    "I couldn't produce a final response.",
)

# All 16 arms per Step 6 specification
ARMS: dict[str, dict[str, Any]] = {
    "D1": {
        "instance": "nomic",
        "provider_kind": "llamacpp",
        "model": "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf",
        "mode": "default",
        "rag_top_k": 15,
        "agent_max_turns": 1,
        "reasoning_budget": 2048,
        "passes": 2,
        "is_local_gemma": True,
        "cost_cap_usd": 0.0,
        "timeout_s": 1200.0,
    },
    "D2": {
        "instance": "nomic",
        "provider_kind": "llamacpp",
        "model": "gemma-4-E4B-it-Q4_K_M.gguf",
        "mode": "default",
        "rag_top_k": 15,
        "agent_max_turns": 1,
        "reasoning_budget": 2048,
        "passes": 1,
        "is_local_gemma": True,
        "cost_cap_usd": 0.0,
        "timeout_s": 1200.0,
    },
    "D3": {
        "instance": "nomic",
        "provider_kind": "llamacpp",
        "model": "gemma-4-E2B-it-Q4_K_M.gguf",
        "mode": "default",
        "rag_top_k": 15,
        "agent_max_turns": 1,
        "reasoning_budget": 2048,
        "passes": 1,
        "is_local_gemma": True,
        "cost_cap_usd": 0.0,
        "timeout_s": 1200.0,
    },
    "D4": {
        "instance": "gemini",
        "provider_kind": "vertex",
        "model": "gemini-4-hydrogen",
        "mode": "default",
        "rag_top_k": 15,
        "agent_max_turns": 1,
        "reasoning_budget": 8192,
        "passes": 2,
        "is_local_gemma": False,
        "cost_cap_usd": 5.0,
        "timeout_s": 1200.0,
    },
    "D5": {
        "instance": "gemini",
        "provider_kind": "vertex",
        "model": "gemini-3.8-flash",
        "mode": "default",
        "rag_top_k": 15,
        "agent_max_turns": 1,
        "reasoning_budget": 8192,
        "passes": 2,
        "is_local_gemma": False,
        "cost_cap_usd": 5.0,
        "timeout_s": 1200.0,
    },
    "G1": {
        "instance": "gemini",
        "provider_kind": "vertex",
        "model": "gemini-4-hydrogen",
        "mode": "agent",
        "rag_top_k": 15,
        "agent_max_turns": 20,
        "reasoning_budget": 8192,
        "passes": 2,
        "is_local_gemma": False,
        "cost_cap_usd": 5.0,
        "timeout_s": 1200.0,
    },
    "G2": {
        "instance": "gemini",
        "provider_kind": "vertex",
        "model": "gemini-3.8-flash",
        "mode": "agent",
        "rag_top_k": 15,
        "agent_max_turns": 20,
        "reasoning_budget": 8192,
        "passes": 2,
        "is_local_gemma": False,
        "cost_cap_usd": 5.0,
        "timeout_s": 1200.0,
    },
    "G3": {
        "instance": "gemini",
        "provider_kind": "vertex",
        "model": "gemini-4-neon",
        "mode": "agent",
        "rag_top_k": 15,
        "agent_max_turns": 20,
        "reasoning_budget": 8192,  # HIGH, not XHIGH
        "passes": 1,
        "is_local_gemma": False,
        "cost_cap_usd": 8.0,
        "timeout_s": 1200.0,
    },
    "G4": {
        "instance": "gemini",
        "provider_kind": "vertex",
        "model": "gemini-3.5-flash",
        "mode": "agent",
        "rag_top_k": 15,
        "agent_max_turns": 20,
        "reasoning_budget": 8192,
        "passes": 1,
        "is_local_gemma": False,
        "cost_cap_usd": 5.0,
        "timeout_s": 1200.0,
    },
    "G5": {
        "instance": "nomic",
        "provider_kind": "vertex",
        "model": "gemini-4-hydrogen",
        "mode": "agent",
        "rag_top_k": 15,
        "agent_max_turns": 20,
        "reasoning_budget": 8192,
        "passes": 1,
        "is_local_gemma": False,
        "cost_cap_usd": 5.0,
        "timeout_s": 1200.0,
    },
    "G6": {
        "instance": "nomic",
        "provider_kind": "llamacpp",
        "model": "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf",
        "mode": "agent",
        "rag_top_k": 15,
        "agent_max_turns": 20,
        "reasoning_budget": 2048,
        "passes": 2,
        "is_local_gemma": True,
        "cost_cap_usd": 0.0,
        "timeout_s": 1200.0,
    },
    "G7": {
        "instance": "nomic",
        "provider_kind": "llamacpp",
        "model": "gemma-4-E4B-it-Q4_K_M.gguf",
        "mode": "agent",
        "rag_top_k": 15,
        "agent_max_turns": 20,
        "reasoning_budget": 2048,
        "passes": 1,
        "is_local_gemma": True,
        "cost_cap_usd": 0.0,
        "timeout_s": 1200.0,
    },
    "G8": {
        "instance": "nomic",
        "provider_kind": "llamacpp",
        "model": "gemma-4-E2B-it-Q4_K_M.gguf",
        "mode": "agent",
        "rag_top_k": 15,
        "agent_max_turns": 20,
        "reasoning_budget": 2048,
        "passes": 1,
        "is_local_gemma": True,
        "cost_cap_usd": 0.0,
        "timeout_s": 1200.0,
    },
    "G9": {
        "instance": "nomic",
        "provider_kind": "llamacpp",
        "model": "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf",
        "mode": "agent",
        "rag_top_k": 15,
        "agent_max_turns": 20,
        "reasoning_budget": 2048,
        "passes": 1,
        "is_local_gemma": True,
        "cost_cap_usd": 0.0,
        "timeout_s": 1200.0,
        "env_overrides": {"DK_LOCAL_CONTEXT_WINDOW": "131072"},
    },
    "L6": {
        "instance": "gemini",
        "provider_kind": "vertex",
        "model": "gemini-4-hydrogen",
        "mode": "agent",
        "rag_top_k": 15,
        "agent_max_turns": 6,
        "reasoning_budget": 8192,
        "passes": 1,
        "questions": LADDER_QIDS,
        "is_local_gemma": False,
        "cost_cap_usd": 5.0,
        "timeout_s": 1200.0,
    },
    "L40": {
        "instance": "gemini",
        "provider_kind": "vertex",
        "model": "gemini-4-hydrogen",
        "mode": "agent",
        "rag_top_k": 15,
        "agent_max_turns": 40,
        "reasoning_budget": 8192,
        "passes": 1,
        "questions": LADDER_QIDS,
        "is_local_gemma": False,
        "cost_cap_usd": 8.0,
        "timeout_s": 2100.0,  # 35 minutes
    },
}


def log_free_g(log_path: Path, event: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    raw = subprocess.run(["free", "-g"], capture_output=True, text=True, check=True).stdout.strip()
    mem_gib: dict[str, int] = {}
    swap_gib: dict[str, int] = {}
    for ln in raw.splitlines():
        parts = ln.split()
        if parts and parts[0] == "Mem:" and len(parts) >= 7:
            mem_gib = {
                "total": int(parts[1]),
                "used": int(parts[2]),
                "free": int(parts[3]),
                "shared": int(parts[4]),
                "buff_cache": int(parts[5]),
                "available": int(parts[6]),
            }
        elif parts and parts[0] == "Swap:" and len(parts) >= 4:
            swap_gib = {"total": int(parts[1]), "used": int(parts[2]), "free": int(parts[3])}
    rec = {
        "event": event,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "raw": raw,
        "mem_gib": mem_gib,
        "swap_gib": swap_gib,
        **(extra or {}),
    }
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def start_instance(ctx: V2Context, inst_name: str, env_overrides: dict[str, str] | None = None) -> None:
    inst = ctx.cfg["instances"][inst_name]
    subprocess.run(["bash", str(Path(inst["stop_script"]).expanduser())], check=False)
    env = dict(os.environ)
    env.pop("DK_LOCAL_CONTEXT_WINDOW", None)
    env.pop("DK_VERTEX_CONTEXT_WINDOW", None)
    env.pop("VERTEX_CONTEXT_WINDOW_TOKENS", None)
    if env_overrides:
        env.update(env_overrides)
    res = subprocess.run(
        ["bash", str(Path(inst["start_script"]).expanduser())],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    print(f"[step6] start {inst_name} env={env_overrides or {}}: {(res.stdout + res.stderr).strip()}", flush=True)
    if res.returncode != 0:
        raise RuntimeError(f"Failed starting {inst_name}: {res.stdout}\n{res.stderr}")


def stop_instance(ctx: V2Context, inst_name: str) -> None:
    inst = ctx.cfg["instances"][inst_name]
    res = subprocess.run(
        ["bash", str(Path(inst["stop_script"]).expanduser())],
        capture_output=True,
        text=True,
        check=False,
    )
    print(f"[step6] stop {inst_name}: {(res.stdout + res.stderr).strip()}", flush=True)


def detect_degenerate_loop(
    tool_trace: list[dict[str, Any]],
    thinking_text: str,
) -> tuple[bool, str | None]:
    """Step 6 exact definition:
    - same search issued >= 3 times in one run, OR
    - same thinking sentence (>= 25 chars) repeated >= 5 times in one run.
    """
    reasons: list[str] = []

    search_sigs: Counter[str] = Counter()
    for item in tool_trace:
        if not isinstance(item, dict) or item.get("kind") != "tool":
            continue
        name = str(item.get("name") or item.get("title") or "").lower()
        if "search" not in name:
            continue
        args = item.get("input") if "input" in item else item.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                pass
        if isinstance(args, dict):
            q_str = re.sub(r"\s+", " ", str(args.get("query") or "")).strip().lower()
            st = str(args.get("searchType") or args.get("search_type") or "").strip().lower()
            sig = f"{q_str}|{st}" if q_str else json.dumps(args, sort_keys=True)
        else:
            sig = re.sub(r"\s+", " ", str(args or name)).strip().lower()
        search_sigs[sig] += 1

    for sig, cnt in search_sigs.most_common(1):
        if cnt >= 3:
            reasons.append(f"repeated_search ({cnt}x): {sig[:120]!r}")

    # Split thinking text into sentences / lines
    if thinking_text:
        pieces = re.split(r"(?:\n+|(?<=[.!?])\s+)", thinking_text)
        norm_counts: Counter[str] = Counter()
        orig_sample: dict[str, str] = {}
        for p in pieces:
            s = re.sub(r"\s+", " ", p).strip()
            if len(s) >= 25:
                key = s.lower()
                norm_counts[key] += 1
                orig_sample.setdefault(key, s)
        for key, cnt in norm_counts.most_common(1):
            if cnt >= 5:
                reasons.append(f"repeated_thinking_sentence ({cnt}x): {orig_sample[key][:140]!r}")

    if reasons:
        return True, "; ".join(reasons)
    return False, None


def append_jsonl_locked(path: Path, obj: dict[str, Any]) -> None:
    line = json.dumps(obj, ensure_ascii=False) + "\n"
    with open(path, "a", encoding="utf-8") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            f.write(line)
            f.flush()
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def write_lane_status(run_dir: Path, lane: str, payload: dict[str, Any]) -> None:
    p = run_dir / f"status_{lane}.json"
    tmp = run_dir / f".status_{lane}.json.tmp"
    data = {
        "lane": lane,
        "pid": os.getpid(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        **payload,
    }
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(p)


def extract_sources_from_session(sess_json: Any) -> list[dict[str, Any]]:
    msgs = sess_json if isinstance(sess_json, list) else (sess_json.get("messages") or [] if isinstance(sess_json, dict) else [])
    asst = [m for m in msgs if isinstance(m, dict) and m.get("role") == "assistant"]
    if not asst:
        return []
    meta = asst[-1].get("metadata") or {}
    srcs: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for arr_key in ("outputs", "sources", "ragSources", "agentOutputs"):
        for item in meta.get(arr_key) or []:
            if not isinstance(item, dict):
                continue
            data = item.get("data") if isinstance(item.get("data"), dict) else item
            did = data.get("documentId") or item.get("documentId")
            cid = data.get("chunkId") or item.get("id") or ""
            if did:
                k = (str(did), str(cid))
                if k in seen:
                    continue
                seen.add(k)
                srcs.append(
                    {
                        "documentId": did,
                        "chunkId": cid,
                        "title": data.get("title") or item.get("title") or "",
                        "pageIndex": data.get("pageIndex"),
                        "chunkIndex": data.get("chunkIndex"),
                        "content": data.get("content") or "",
                    }
                )
    return srcs


def count_compactions_since(log_path: Path, offset: int) -> int:
    if not log_path.exists():
        return 0
    data = log_path.read_bytes()[offset:]
    cnt = 0
    for ln in data.decode("utf-8", errors="replace").splitlines():
        if "Compacted agent transcript" in ln:
            cnt += 1
    return cnt


def load_done_keys(responses_path: Path) -> set[tuple[str, int, str]]:
    done: set[tuple[str, int, str]] = set()
    if not responses_path.exists():
        return done
    with open(responses_path, encoding="utf-8") as f:
        for ln in f:
            s = ln.strip()
            if not s:
                continue
            r = json.loads(s)
            if r.get("status") in ("ok", "timeout", "cost_cap_aborted", "error"):
                done.add((r["arm"], int(r["pass_idx"]), r["qid"]))
    return done


async def stream_with_guards(
    ctx: V2Context,
    client: DKClient,
    base_url: str,
    session_id: str,
    payload: dict[str, Any],
    model_id: str,
    cost_cap_usd: float,
    is_local_gemma: bool,
    state: dict[str, Any],
) -> None:
    t0 = time.perf_counter()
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
            state["events"].append(ev)
            etype = ev.get("type")
            if etype == "text":
                delta = ev.get("delta", "")
                if delta and state["ttft_s"] is None:
                    state["ttft_s"] = round(now - t0, 4)
                state["text_parts"].append(delta)
            elif etype == "text-reset":
                state["text_parts"].clear()
                state["ttft_s"] = None
            elif etype == "agent":
                prog = ev.get("progress") or {}
                tr = prog.get("trace")
                if isinstance(tr, dict) and tr.get("kind") == "reasoning":
                    state["reasoning_by_id"][tr.get("id", "reasoning-1")] = tr.get("output", "")
                if (
                    prog.get("kind") == "model"
                    and prog.get("status") == "completed"
                    and isinstance(prog.get("usage"), dict)
                ):
                    tu = _normalize_usage(prog["usage"])
                    state["live_turns_usage"].append(tu)
                    if not is_local_gemma and cost_cap_usd > 0:
                        sum_in = sum(x["inputTokens"] or 0 for x in state["live_turns_usage"])
                        sum_out = sum(x["outputTokens"] or 0 for x in state["live_turns_usage"])
                        sum_th = sum(x["thinkingTokens"] or 0 for x in state["live_turns_usage"])
                        sum_c = sum(x["cachedTokens"] or 0 for x in state["live_turns_usage"])
                        est = ctx.estimate_costs(
                            model_id,
                            input_tokens=sum_in,
                            output_tokens=sum_out,
                            thinking_tokens=sum_th,
                            cached_tokens=sum_c,
                        )
                        if est["cost_with_cache_usd"] >= cost_cap_usd:
                            state["aborted_for_cost"] = True
                            state["abort_info"] = await _abort_session(client, base_url, session_id)
                            break
            elif etype == "complete":
                state["complete_ev"] = ev
                state["complete_s"] = round(now - t0, 4)
            elif etype == "error":
                state["stream_error"] = ev.get("message", "Unknown stream error")


async def run_one_task(
    ctx: V2Context,
    client: DKClient,
    doc_ids: list[str],
    arm: str,
    pass_idx: int,
    qid: str,
    responses_path: Path,
    write_lock: asyncio.Lock,
    spend_lock: asyncio.Lock,
    stop_event: asyncio.Event,
    rate_limit_event: asyncio.Event | None = None,
) -> dict[str, Any] | None:
    if stop_event.is_set():
        return None
    acfg = ARMS[arm]
    is_gemma = bool(acfg["is_local_gemma"])
    if not is_gemma and ctx.current_spend_usd(use_no_discount=False) >= STEP6_SPEND_CAP_USD:
        stop_event.set()
        print(f"[step6 STOP] Total spend cap ${STEP6_SPEND_CAP_USD:.2f} reached!", flush=True)
        return None

    inst_name = acfg["instance"]
    inst_cfg = ctx.cfg["instances"][inst_name]
    base_url = inst_cfg["base_url"]
    defaults = ctx.cfg["chat_defaults"]
    q = ctx.questions_by_id[qid]
    tools_enabled = acfg["mode"] == "agent"
    log_path = Path(inst_cfg["working_dir"]) / "logs" / "app.jsonl"

    # Non-guard failures retry once; guard hits (cost cap or timeout) never retry
    max_attempts = 2
    last_err: str | None = None

    for attempt in range(1, max_attempts + 1):
        log_offset = log_path.stat().st_size if (is_gemma and log_path.exists()) else 0
        t0 = time.perf_counter()
        session_id = ""
        state: dict[str, Any] = {
            "events": [],
            "text_parts": [],
            "reasoning_by_id": {},
            "live_turns_usage": [],
            "complete_ev": None,
            "complete_s": None,
            "ttft_s": None,
            "stream_error": None,
            "aborted_for_cost": False,
            "abort_info": None,
        }
        hit_timeout = False
        hit_cost_cap = False
        status = "ok"

        try:
            provider_id = await client.resolve_provider_id(inst_name, inst_cfg, acfg["provider_kind"])
            session_id = await client.create_session(base_url)
            payload = {
                "message": q["question"],
                "skill_id": None,
                "model_id": acfg["model"],
                "provider_id": provider_id,
                "max_tokens": int(defaults["max_tokens"]),
                "temperature": float(defaults["temperature"]),
                "top_k": int(defaults["top_k"]),
                "reasoning_budget": int(acfg["reasoning_budget"]),
                "agent_max_turns": int(acfg["agent_max_turns"]),
                "tools_enabled": tools_enabled,
                "enabled_tools": list(defaults["agent_enabled_tools"]) if tools_enabled else [],
                "conversational": False,
                "prompt_template_id": defaults.get("prompt_template_id"),
                "persona": defaults.get("persona", ""),
                "document_ids": doc_ids,
                "rag_top_k": int(acfg["rag_top_k"]),
                "search_enabled": True,
            }
            await asyncio.wait_for(
                stream_with_guards(
                    ctx=ctx,
                    client=client,
                    base_url=base_url,
                    session_id=session_id,
                    payload=payload,
                    model_id=acfg["model"],
                    cost_cap_usd=float(acfg["cost_cap_usd"]),
                    is_local_gemma=is_gemma,
                    state=state,
                ),
                timeout=float(acfg["timeout_s"]),
            )
            if state["aborted_for_cost"]:
                hit_cost_cap = True
                status = "cost_cap_aborted"
            elif state["stream_error"] and not state["complete_ev"]:
                raise RuntimeError(f"Stream error: {state['stream_error']}")
        except asyncio.TimeoutError:
            hit_timeout = True
            status = "timeout"
            if session_id:
                state["abort_info"] = await _abort_session(client, base_url, session_id)
                await asyncio.sleep(1.5)
        except Exception as exc:
            last_err = str(exc)
            if rate_limit_event is not None and any(
                tok in last_err.lower() for tok in ("429", "quota", "resource_exhausted", "rate limit")
            ):
                if not rate_limit_event.is_set():
                    rate_limit_event.set()
                    print(
                        f"[step6 RATE-LIMIT] Detected 429/quota on {arm}:p{pass_idx}:{qid}; dropping lane concurrency to 2 ({last_err[:120]})",
                        flush=True,
                    )
            if attempt < max_attempts:
                print(
                    f"[step6 RETRY {attempt}] {arm}:p{pass_idx}:{qid} err={last_err[:120]}",
                    flush=True,
                )
                await asyncio.sleep(5.0 if (rate_limit_event and rate_limit_event.is_set()) else 3.0)
                continue
            status = "error"

        wall_time_s = round(time.perf_counter() - t0, 4)
        compaction_events = count_compactions_since(log_path, log_offset) if is_gemma else 0

        # Fetch session metadata for cited sources & contextWindowTokens
        sources: list[dict[str, Any]] = []
        ctx_win_obs: int | None = None
        if session_id and status == "ok":
            try:
                sresp = await client._client.get(f"{base_url}/sessions/{session_id}", timeout=30.0)
                if sresp.status_code == 200:
                    sjson = sresp.json()
                    sources = extract_sources_from_session(sjson)
                    msgs = sjson if isinstance(sjson, list) else (sjson.get("messages") or [] if isinstance(sjson, dict) else [])
                    asst = [m for m in msgs if isinstance(m, dict) and m.get("role") == "assistant"]
                    if asst:
                        ctx_win_obs = (asst[-1].get("metadata") or {}).get("contextWindowTokens")
            except Exception:
                pass

        complete_ev = state.get("complete_ev") or {}
        trace = complete_ev.get("trace") or []
        usage_by_turn = [_normalize_usage(u) for u in (complete_ev.get("usageByTurn") or state["live_turns_usage"])]
        if complete_ev.get("usage"):
            agg_usage = _normalize_usage(complete_ev["usage"])
        else:
            sum_in = sum(u["inputTokens"] or 0 for u in usage_by_turn)
            sum_out = sum(u["outputTokens"] or 0 for u in usage_by_turn)
            sum_th = sum(u["thinkingTokens"] or 0 for u in usage_by_turn)
            sum_c = sum(u["cachedTokens"] or 0 for u in usage_by_turn)
            has_c = any(u["cachedTokens"] is not None for u in usage_by_turn)
            agg_usage = {
                "inputTokens": sum_in,
                "outputTokens": sum_out,
                "thinkingTokens": sum_th,
                "cachedTokens": sum_c if has_c else None,
                "totalTokens": sum_in + sum_out + sum_th,
            }

        costs = ctx.estimate_costs(
            acfg["model"],
            input_tokens=agg_usage["inputTokens"] or 0,
            output_tokens=agg_usage["outputTokens"] or 0,
            thinking_tokens=agg_usage["thinkingTokens"] or 0,
            cached_tokens=agg_usage["cachedTokens"] or 0,
        )
        in_tok = agg_usage["inputTokens"] or 0
        c_tok = agg_usage["cachedTokens"] or 0
        cache_frac = round(c_tok / in_tok, 4) if (in_tok > 0 and agg_usage["cachedTokens"] is not None) else 0.0

        model_turns = int(complete_ev.get("modelTurns") or len(usage_by_turn))
        tool_turns = int(complete_ev.get("toolTurns") or max(0, model_turns - (0 if (hit_timeout or hit_cost_cap) else 1)))
        if not tools_enabled:
            model_turns = max(1, model_turns) if status == "ok" else model_turns
            tool_turns = 0
        hit_turn_cap = bool(tools_enabled and tool_turns >= int(acfg["agent_max_turns"]))

        answer_text = "".join(state["text_parts"]) if status == "ok" else ""
        thinking_text = "\n".join(v for v in state["reasoning_by_id"].values() if v)
        tool_counts = _count_tool_calls(trace, state["events"])

        # Collect tool trace items even on timeout/abort from stream events
        eff_trace = trace
        if not eff_trace:
            eff_trace = [
                (ev.get("progress") or {}).get("trace")
                for ev in state["events"]
                if ev.get("type") == "agent"
                and (ev.get("progress") or {}).get("kind") == "tool"
                and (ev.get("progress") or {}).get("status") in ("completed", "failed")
            ]
        degen_loop, degen_excerpt = detect_degenerate_loop(eff_trace, thinking_text)

        rec = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "arm": arm,
            "pass_idx": pass_idx,
            "qid": qid,
            "category": q["category"],
            "question_type": q["type"],
            "expected_behavior": q.get("expected_behavior"),
            "rung": q.get("rung"),
            "instance": inst_name,
            "provider_kind": acfg["provider_kind"],
            "model": acfg["model"],
            "mode": acfg["mode"],
            "rag_top_k": acfg["rag_top_k"],
            "agent_max_turns": acfg["agent_max_turns"],
            "reasoning_budget": acfg["reasoning_budget"],
            "status": status,
            "error": last_err if status == "error" else None,
            "attempt": attempt,
            "session_id": session_id,
            "wall_time_s": wall_time_s,
            "ttft_s": state["ttft_s"],
            "model_turns": model_turns,
            "tool_turns": tool_turns,
            "tool_calls_by_name": {
                k: tool_counts[k] for k in ("search", "read_chunks", "corpus_details", "other")
            },
            "hit_turn_cap": hit_turn_cap,
            "hit_timeout": hit_timeout,
            "hit_cost_cap": hit_cost_cap,
            "context_window_tokens": ctx_win_obs or complete_ev.get("contextWindowTokens"),
            "compaction_events": compaction_events,
            "degenerate_loop": degen_loop,
            "degenerate_excerpt": degen_excerpt,
            "cache_hit_fraction": cache_frac,
            "usage": agg_usage,
            "usage_by_turn": usage_by_turn,
            "cost_no_discount_usd": costs["cost_no_discount_usd"],
            "cost_with_cache_usd": costs["cost_with_cache_usd"],
            "answer_text": answer_text,
            "thinking_text": thinking_text[:8000],  # cap huge thinking blobs while preserving excerpts
            "sources": sources,
        }

        if not is_gemma and (agg_usage["totalTokens"] or 0) > 0:
            async with spend_lock:
                sp = ctx.record_spend(
                    source=f"gen_{status}",
                    key=f"{arm}:p{pass_idx}:{qid}",
                    model_id=acfg["model"],
                    input_tokens=agg_usage["inputTokens"] or 0,
                    output_tokens=agg_usage["outputTokens"] or 0,
                    thinking_tokens=agg_usage["thinkingTokens"] or 0,
                    cached_tokens=agg_usage["cachedTokens"] or 0,
                )
                if sp["running_with_cache_usd"] >= STEP6_SPEND_CAP_USD:
                    stop_event.set()
                    print(f"[step6 STOP] Spend cap ${STEP6_SPEND_CAP_USD:.2f} reached!", flush=True)

        async with write_lock:
            append_jsonl_locked(responses_path, rec)
            run_c = ctx.current_spend_usd(use_no_discount=False)
            print(
                f"[step6 {status:16s}] {arm:3s} p{pass_idx} {qid} | wall={wall_time_s:6.1f}s "
                f"T={model_turns:2d}({tool_turns:2d}) cache={cache_frac*100:4.1f}% "
                f"cost=${costs['cost_with_cache_usd']:.4f} loop={degen_loop} | total_c=${run_c:.2f}",
                flush=True,
            )
        return rec
    return None


async def run_arm_pass(
    ctx: V2Context,
    arm: str,
    pass_idx: int,
    concurrency: int,
    responses_path: Path,
    qids_override: list[str] | None = None,
) -> None:
    acfg = ARMS[arm]
    qids = qids_override or acfg.get("questions") or [q["qid"] for q in ctx.questions]
    done = load_done_keys(responses_path)
    pending = [qid for qid in qids if (arm, pass_idx, qid) not in done]
    if not pending:
        print(f"[step6] {arm} pass {pass_idx}: all {len(qids)} already done; skipping.", flush=True)
        return

    inst_cfg = ctx.cfg["instances"][acfg["instance"]]
    base_url = inst_cfg["base_url"]
    client = DKClient(timeout_s=float(acfg["timeout_s"]) + 60.0)
    write_lock = asyncio.Lock()
    spend_lock = asyncio.Lock()
    stop_event = asyncio.Event()
    rate_limit_event = asyncio.Event()
    sem_high = asyncio.Semaphore(concurrency)
    sem_low = asyncio.Semaphore(min(2, concurrency))
    try:
        doc_ids = await _get_all_active_doc_ids(client, base_url)
        print(
            f"[step6] Starting {arm} pass {pass_idx} ({acfg['model']}, {acfg['mode']}, conc={concurrency}): "
            f"{len(pending)}/{len(qids)} pending on {acfg['instance']} ({len(doc_ids)} docs)",
            flush=True,
        )

        async def _worker(qid: str) -> None:
            if rate_limit_event.is_set():
                async with sem_low:
                    await run_one_task(
                        ctx, client, doc_ids, arm, pass_idx, qid, responses_path, write_lock, spend_lock, stop_event, rate_limit_event
                    )
            else:
                async with sem_high:
                    await run_one_task(
                        ctx, client, doc_ids, arm, pass_idx, qid, responses_path, write_lock, spend_lock, stop_event, rate_limit_event
                    )

        await asyncio.gather(*[asyncio.create_task(_worker(q)) for q in pending])
    finally:
        await client.close()


async def run_oracle_for_model(
    ctx: V2Context,
    model_key: str,
    model_file: str,
    model_label: str,
    oracle_resp_path: Path,
) -> None:
    """Run Round 2 Option 1 v1 oracle-passage test (q01..q37, 2 passes) on eval-nomic."""
    v1_ctx = load_v1_context(str(Path(os.environ.get("DK_EVAL_CONFIG", Path(__file__).resolve().parent / "config.yaml"))), run_dir_arg=str(ctx.run_dir))
    oracle_qs = [q for q in v1_ctx.questions if q.get("source_chunk_ids") and int(q["qid"][1:]) < 38]
    gold_chunks = {q["qid"]: load_ordered_gold_chunks(v1_ctx, "nomic", q["source_chunk_ids"]) for q in oracle_qs}

    done: set[tuple[str, int, str]] = set()
    if oracle_resp_path.exists():
        with open(oracle_resp_path, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    r = json.loads(ln)
                    if r.get("status") == "ok":
                        done.add((r["model_key"], int(r["pass_idx"]), r["qid"]))

    pending = [
        (p_idx, q["qid"])
        for p_idx in (1, 2)
        for q in oracle_qs
        if (model_key, p_idx, q["qid"]) not in done
    ]
    if not pending:
        print(f"[step6-oracle] {model_key}: all {len(oracle_qs)*2} already done; skipping.", flush=True)
        return

    inst_cfg = ctx.cfg["instances"]["nomic"]
    base_url = inst_cfg["base_url"]
    defaults = ctx.cfg["chat_defaults"]
    client = DKClient(timeout_s=300.0)
    tmpl_id: str | None = None
    try:
        tmpl_resp = await client._client.post(
            f"{base_url}/prompt-templates",
            json={
                "name": f"step6-oracle-{model_key}",
                "description": "Step 6 Option 1 exact tools_off oracle template",
                "systemPrompt": ORACLE_SYSTEM_PROMPT,
            },
        )
        tmpl_resp.raise_for_status()
        tmpl_id = tmpl_resp.json()["id"]
        provider_id = await client.resolve_provider_id("nomic", inst_cfg, "llamacpp")
        print(f"[step6-oracle] Running {len(pending)} oracle tasks for {model_label} (tmpl={tmpl_id})...", flush=True)

        for p_idx, qid in pending:
            q = v1_ctx.questions_by_id[qid]
            chunks = gold_chunks[qid]
            opt1_msg = f"{format_tools_off_context(chunks)}\n\nRequest: {q['question']}"
            session_id = await client.create_session(base_url)
            await client._client.patch(
                f"{base_url}/sessions/{session_id}",
                json={"title": f"oracle-{model_key}-p{p_idx}-{qid}"},
            )
            payload = {
                "message": opt1_msg,
                "skill_id": None,
                "model_id": model_file,
                "provider_id": provider_id,
                "max_tokens": int(defaults["max_tokens"]),
                "temperature": float(defaults["temperature"]),
                "top_k": int(defaults["top_k"]),
                "reasoning_budget": 2048,
                "agent_max_turns": 1,
                "tools_enabled": False,
                "enabled_tools": [],
                "conversational": False,
                "prompt_template_id": tmpl_id,
                "persona": "",
                "document_ids": [],
                "rag_top_k": 15,
                "search_enabled": False,
            }
            stream_res = await client.stream_message(base_url, session_id, payload)
            usage = (stream_res.get("complete_event") or {}).get("usage") or {}
            rec = {
                "status": "ok",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "model_key": model_key,
                "model_label": model_label,
                "model": model_file,
                "reasoning_budget": 2048,
                "pass_idx": p_idx,
                "qid": qid,
                "question_type": q["type"],
                "question_group": q["group"],
                "question": q["question"],
                "session_id": session_id,
                "ttft_s": stream_res["ttft_s"],
                "total_s": stream_res["total_s"],
                "usage": usage,
                "answer_text": stream_res["answer_text"],
                "gold_chunks_count": len(chunks),
            }
            with open(oracle_resp_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[step6-oracle] Finished {model_label} oracle ({len(pending)} runs).", flush=True)
    finally:
        if tmpl_id:
            try:
                await client._client.delete(f"{base_url}/prompt-templates/{tmpl_id}")
            except Exception:
                pass
        await client.close()


def compute_checkpoint(ctx: V2Context, responses_path: Path, checkpoint_path: Path) -> dict[str, Any]:
    """Block 1 checkpoint: measured cost/Q for D4, D5, G1, G2 and projection for rest of Step 6."""
    by_arm: dict[str, list[dict[str, Any]]] = {"D4": [], "D5": [], "G1": [], "G2": []}
    if responses_path.exists():
        with open(responses_path, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    r = json.loads(ln)
                    if r["arm"] in by_arm and int(r["pass_idx"]) == 1:
                        by_arm[r["arm"]].append(r)

    measured: dict[str, dict[str, Any]] = {}
    for arm, rows in by_arm.items():
        n = len(rows)
        c_sum = sum(float(r.get("cost_with_cache_usd", 0.0) or 0.0) for r in rows)
        nd_sum = sum(float(r.get("cost_no_discount_usd", 0.0) or 0.0) for r in rows)
        measured[arm] = {
            "n": n,
            "total_cached_usd": round(c_sum, 4),
            "total_no_disc_usd": round(nd_sum, 4),
            "per_q_cached_usd": round(c_sum / n, 4) if n else 0.0,
            "per_q_no_disc_usd": round(nd_sum / n, 4) if n else 0.0,
        }

    # Project remaining blocks from Block 1 measured costs:
    # Block 3 (pass 2): D4 + D5 + G1 + G2 ≈ same as Block 1
    b1_c = sum(m["total_cached_usd"] for m in measured.values())
    g1_c = measured["G1"]["total_cached_usd"]
    g1_pq = measured["G1"]["per_q_cached_usd"]

    # G3 (Neon HIGH 8192): ~2.6x G1 cached (2x input/output rate + some slow-turn cache misses)
    est_g3_33 = round(g1_c * 2.6, 2)
    est_g3_20 = round(est_g3_33 * (20 / 33), 2)
    # G4 (3.5-flash): ~1.2x G1 cached
    est_g4 = round(g1_c * 1.2, 2)
    # G5 (Hydrogen on eval-nomic): ~1.0x G1 cached
    est_g5 = round(g1_c * 1.0, 2)
    # L6 (7 ladder Qs, 6 turns): ~0.7x per-question G1 cost
    est_l6 = round(7 * g1_pq * 0.7, 2)
    # L40 (7 ladder Qs, 40 turns): ~7 * 3.5 * g1_pq
    est_l40 = round(7 * g1_pq * 3.5, 2)
    # Judging estimate (optional override via DK_EST_JUDGE_USD)
    est_judge = float(os.environ.get("DK_EST_JUDGE_USD", "0.0"))

    proj_full = round(b1_c + b1_c + est_g3_33 + est_g4 + est_g5 + est_l6 + est_l40 + est_judge, 2)

    dropped: list[str] = []
    g3_subset_20 = False
    proj = proj_full
    # Drop order: G9 -> L40 -> G4 -> G3@20
    if proj > STEP6_SPEND_CAP_USD:
        dropped.append("G9")  # local Gemma (saves wall time, $0 Vertex)
    if proj > STEP6_SPEND_CAP_USD:
        dropped.append("L40")
        proj = round(proj - est_l40, 2)
    if proj > STEP6_SPEND_CAP_USD:
        dropped.append("G4")
        proj = round(proj - est_g4, 2)
    if proj > STEP6_SPEND_CAP_USD:
        g3_subset_20 = True
        dropped.append("G3_reduced_to_20")
        proj = round(proj - (est_g3_33 - est_g3_20), 2)

    cp = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "measured_block1": measured,
        "block1_total_cached_usd": round(b1_c, 4),
        "projected_components_cached_usd": {
            "block1_actual": round(b1_c, 2),
            "block3_pass2_est": round(b1_c, 2),
            "G3_33q_est": est_g3_33,
            "G4_33q_est": est_g4,
            "G5_33q_est": est_g5,
            "L6_7q_est": est_l6,
            "L40_7q_est": est_l40,
            "judging_est": est_judge,
        },
        "projected_full_total_usd": proj_full,
        "projected_after_drops_usd": proj,
        "spend_cap_usd": STEP6_SPEND_CAP_USD,
        "dropped": dropped,
        "g3_subset_20": g3_subset_20,
    }
    checkpoint_path.write_text(json.dumps(cp, indent=2), encoding="utf-8")
    print("\n================ BLOCK 1 CHECKPOINT ================", flush=True)
    print(json.dumps(cp, indent=2), flush=True)
    return cp


async def grade_all_v2(ctx: V2Context, responses_path: Path, grades_path: Path, concurrency: int = 8) -> None:
    latest: dict[tuple[str, int, str], dict[str, Any]] = {}
    with open(responses_path, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                r = json.loads(ln)
                latest[(r["arm"], int(r["pass_idx"]), r["qid"])] = r

    existing: dict[tuple[str, int, str], dict[str, Any]] = {}
    if grades_path.exists():
        with open(grades_path, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    g = json.loads(ln)
                    existing[(g["arm"], int(g["pass_idx"]), g["qid"])] = g

    pending = [rec for k, rec in sorted(latest.items()) if k not in existing]
    print(f"[step6-grade] v2 responses={len(latest)}, graded={len(existing)}, pending={len(pending)}", flush=True)
    if not pending:
        return

    judge = VertexJudgeClient(ctx.cfg["judge"])
    matcher = CorpusMatcher(ctx.papers)
    sem = asyncio.Semaphore(concurrency)
    spend_lock = asyncio.Lock()
    write_lock = asyncio.Lock()
    stop_event = asyncio.Event()

    async def _one(rec: dict[str, Any]) -> None:
        if stop_event.is_set():
            return
        if ctx.current_spend_usd(use_no_discount=False) >= STEP6_SPEND_CAP_USD:
            stop_event.set()
            return
        q = ctx.questions_by_id[rec["qid"]]
        key_label = f"{rec['arm']}:p{rec['pass_idx']}:{rec['qid']}"
        async with sem:
            if stop_event.is_set():
                return
            res = await grade_single_answer(
                ctx=ctx,
                judge=judge,
                matcher=matcher,
                q=q,
                answer_text=rec.get("answer_text") or "",
                cited_sources=rec.get("sources") or [],
                key_label=key_label,
                spend_lock=spend_lock,
                record_spend_to_ledger=True,
            )
        grec = {
            "arm": rec["arm"],
            "pass_idx": int(rec["pass_idx"]),
            "qid": rec["qid"],
            "category": q["category"],
            "question_type": q["type"],
            "rung": q.get("rung"),
            "status": rec["status"],
            "wall_time_s": rec["wall_time_s"],
            "ttft_s": rec.get("ttft_s"),
            "model_turns": rec["model_turns"],
            "tool_turns": rec["tool_turns"],
            "tool_calls_by_name": rec["tool_calls_by_name"],
            "hit_turn_cap": rec["hit_turn_cap"],
            "hit_timeout": rec["hit_timeout"],
            "hit_cost_cap": rec["hit_cost_cap"],
            "compaction_events": rec.get("compaction_events", 0),
            "degenerate_loop": rec.get("degenerate_loop", False),
            "degenerate_excerpt": rec.get("degenerate_excerpt"),
            "cache_hit_fraction": rec.get("cache_hit_fraction", 0.0),
            "gen_usage": rec.get("usage"),
            "gen_cost_no_discount_usd": rec.get("cost_no_discount_usd", 0.0),
            "gen_cost_with_cache_usd": rec.get("cost_with_cache_usd", 0.0),
            **res,
        }
        async with write_lock:
            existing[(rec["arm"], int(rec["pass_idx"]), rec["qid"])] = grec
            with open(grades_path, "a", encoding="utf-8") as gf:
                gf.write(json.dumps(grec, ensure_ascii=False) + "\n")
            if len(existing) % 25 == 0 or len(existing) == len(latest):
                print(
                    f"[step6-grade] Progress {len(existing)}/{len(latest)} | running_c=${ctx.current_spend_usd(False):.2f}",
                    flush=True,
                )

    try:
        await asyncio.gather(*[asyncio.create_task(_one(r)) for r in pending])
    finally:
        await judge.close()

    with open(grades_path, "w", encoding="utf-8") as f:
        for k in sorted(existing):
            f.write(json.dumps(existing[k], ensure_ascii=False) + "\n")
    print(f"[step6-grade] Finalized {len(existing)} sorted v2 grades.", flush=True)


async def grade_all_oracle(ctx: V2Context, oracle_resp_path: Path, oracle_grades_path: Path) -> None:
    if not oracle_resp_path.exists():
        return
    v1_ctx = load_v1_context(str(Path(os.environ.get("DK_EVAL_CONFIG", Path(__file__).resolve().parent / "config.yaml"))), run_dir_arg=str(ctx.run_dir))
    oracle_qs = {q["qid"]: q for q in v1_ctx.questions}
    gold_chunks = {
        qid: load_ordered_gold_chunks(v1_ctx, "nomic", q["source_chunk_ids"])
        for qid, q in oracle_qs.items()
        if q.get("source_chunk_ids") and int(qid[1:]) < 38
    }

    resps: dict[tuple[str, int, str], dict[str, Any]] = {}
    with open(oracle_resp_path, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                r = json.loads(ln)
                resps[(r["model_key"], int(r["pass_idx"]), r["qid"])] = r

    existing: dict[tuple[str, int, str], dict[str, Any]] = {}
    if oracle_grades_path.exists():
        with open(oracle_grades_path, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    g = json.loads(ln)
                    existing[(g["model_key"], int(g["pass_idx"]), g["qid"])] = g

    pending = [rec for k, rec in sorted(resps.items()) if k not in existing]
    print(f"[step6-oracle-grade] total={len(resps)}, graded={len(existing)}, pending={len(pending)}", flush=True)
    if not pending:
        return

    judge = VertexJudgeClient(ctx.cfg["judge"])
    sem = asyncio.Semaphore(8)
    spend_lock = asyncio.Lock()
    write_lock = asyncio.Lock()

    def _validate_attr(n_kf: int):
        def _v(d: dict[str, Any]) -> dict[str, Any]:
            for arr in ("key_facts_in_context", "key_facts_covered"):
                if not isinstance(d.get(arr), list) or len(d[arr]) != n_kf:
                    raise ValueError(f"{arr} length mismatch")
            if d.get("verdict") not in ("correct", "partial", "incorrect"):
                raise ValueError(f"Bad verdict {d.get('verdict')}")
            return d
        return _v

    async def _one(rec: dict[str, Any]) -> None:
        q = oracle_qs[rec["qid"]]
        chunks = gold_chunks[rec["qid"]]
        kfs = q["key_facts"]
        kf_block = "\n".join(f"{i+1}. {k}" for i, k in enumerate(kfs))
        ev_block = "\n".join(f"- {e}" for e in (q.get("evidence_quotes") or []))
        prompt = (
            f"QUESTION ID: {q['qid']} (TYPE: {q['type']}, ANSWERABLE: {q.get('answerable', True)})\n"
            f"QUESTION: {q['question']}\n\n"
            f"REFERENCE ANSWER:\n{q['reference_answer']}\n\n"
            f"KEY FACTS ({len(kfs)}):\n{kf_block}\n\n"
            f"EVIDENCE QUOTES:\n{ev_block}\n\n"
            f"CHUNKS RECEIVED BY MODEL:\n{format_blind_chunks_received(chunks)}\n\n"
            f"CANDIDATE ANSWER:\n{rec.get('answer_text') or ''}\n"
        )
        async with sem:
            parsed, u = await judge.judge_json(ATTRIBUTION_JUDGE_SYSTEM, prompt, _validate_attr(len(kfs)))
        async with spend_lock:
            ctx.record_spend(
                source="judge_oracle",
                key=f"oracle:{rec['model_key']}:p{rec['pass_idx']}:{rec['qid']}",
                model_id=ctx.cfg["judge"]["model"],
                input_tokens=u["inputTokens"],
                output_tokens=u["outputTokens"],
                thinking_tokens=u["thinkingTokens"],
            )
        cov = [bool(x) for x in parsed["key_facts_covered"]]
        inc = [bool(x) for x in parsed["key_facts_in_context"]]
        kf_rec = sum(cov) / len(cov) if cov else 0.0
        in_ctx_cov = [c for c, ic in zip(cov, inc) if ic]
        rec_in_ctx = (sum(in_ctx_cov) / len(in_ctx_cov)) if in_ctx_cov else None
        grec = {
            "model_key": rec["model_key"],
            "model_label": rec["model_label"],
            "pass_idx": int(rec["pass_idx"]),
            "qid": rec["qid"],
            "question_type": q["type"],
            "question_group": q["group"],
            "verdict": parsed["verdict"],
            "key_facts_covered": cov,
            "key_facts_in_context": inc,
            "key_fact_recall": round(kf_rec, 6),
            "recall_of_in_context_facts": round(rec_in_ctx, 6) if rec_in_ctx is not None else None,
            "unsupported_claims": parsed.get("unsupported_claims", 0),
            "notes": parsed.get("notes", ""),
        }
        async with write_lock:
            existing[(rec["model_key"], int(rec["pass_idx"]), rec["qid"])] = grec
            with open(oracle_grades_path, "a", encoding="utf-8") as gf:
                gf.write(json.dumps(grec, ensure_ascii=False) + "\n")

    try:
        await asyncio.gather(*[asyncio.create_task(_one(r)) for r in pending])
    finally:
        await judge.close()

    with open(oracle_grades_path, "w", encoding="utf-8") as f:
        for k in sorted(existing):
            f.write(json.dumps(existing[k], ensure_ascii=False) + "\n")
    print(f"[step6-oracle-grade] Finalized {len(existing)} oracle grades.", flush=True)


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--lane",
        required=True,
        choices=[
            "vertex-block1",
            "vertex-block2",
            "vertex-block3",
            "vertex-blocks23",
            "gemma-all",
            "gemma-26b",
            "gemma-4b",
            "gemma-2b",
            "gemma-g9",
            "block5-g5",
            "grade-all",
        ],
    )
    ap.add_argument("--conc", type=int, default=4, help="Max per-lane concurrency for Vertex lanes")
    ap.add_argument("--no-restart-gemini", action="store_true", help="Do not restart/stop eval-gemini (for concurrent Block 2 + Block 3)")
    args = ap.parse_args()

    ctx = load_v2_context(str(Path(os.environ.get("DK_EVAL_CONFIG_V2", Path(__file__).resolve().parent / "config_v2.yaml"))), RUN_DIR_NAME, create_run_dir=True)
    responses_path = ctx.run_dir / "responses_v2.jsonl"
    grades_path = ctx.run_dir / "grades_v2.jsonl"
    oracle_resp_path = ctx.run_dir / "oracle_responses.jsonl"
    oracle_grades_path = ctx.run_dir / "oracle_grades.jsonl"
    memory_log_path = ctx.run_dir / "memory_log.jsonl"
    checkpoint_path = ctx.run_dir / "checkpoint_block1.json"

    def _st(block: str, state: str = "running", extra: dict[str, Any] | None = None) -> None:
        write_lane_status(ctx.run_dir, args.lane, {"block": block, "state": state, **(extra or {})})

    try:
        if args.lane == "vertex-block1":
            _st("Block 1: starting eval-gemini")
            start_instance(ctx, "gemini", {"DK_VERTEX_CONTEXT_WINDOW": "1000000"})
            for arm in ("D4", "D5", "G1", "G2"):
                _st(f"Block 1: {arm} p1")
                await run_arm_pass(ctx, arm, 1, 3, responses_path)
            _st("Block 1: checkpoint")
            compute_checkpoint(ctx, responses_path, checkpoint_path)
            _st("Block 1 complete", state="done")

        elif args.lane in ("vertex-block2", "vertex-blocks23"):
            cp = json.loads(checkpoint_path.read_text()) if checkpoint_path.exists() else {"dropped": [], "g3_subset_20": False}
            dropped = set(cp.get("dropped") or [])
            if not args.no_restart_gemini:
                _st("Block 2: starting eval-gemini")
                start_instance(ctx, "gemini", {"DK_VERTEX_CONTEXT_WINDOW": "1000000"})
            g3_qids = None
            if cp.get("g3_subset_20"):
                g3_qids = [
                    "v2_01", "v2_03", "v2_05", "v2_06", "v2_09", "v2_10", "v2_12", "v2_14",
                    "v2_15", "v2_17", "v2_18", "v2_20", "v2_21", "v2_23", "v2_25", "v2_26",
                    "v2_28", "v2_30", "v2_31", "v2_33",
                ]
            c = max(1, min(4, int(args.conc)))
            _st("Block 2: G3")
            await run_arm_pass(ctx, "G3", 1, c, responses_path, qids_override=g3_qids)
            if "G4" not in dropped:
                _st("Block 2: G4")
                await run_arm_pass(ctx, "G4", 1, c, responses_path)
            _st("Block 2: L6")
            await run_arm_pass(ctx, "L6", 1, c, responses_path)
            if "L40" not in dropped:
                _st("Block 2: L40")
                await run_arm_pass(ctx, "L40", 1, min(c, 3), responses_path)
            if args.lane == "vertex-blocks23":
                for arm in ("D4", "D5", "G1", "G2"):
                    _st(f"Block 3: {arm} p2")
                    await run_arm_pass(ctx, arm, 2, c, responses_path)
                if not args.no_restart_gemini:
                    stop_instance(ctx, "gemini")
                _st("Blocks 2+3 complete", state="done")
            else:
                _st("Block 2 complete", state="done")

        elif args.lane == "vertex-block3":
            if not args.no_restart_gemini:
                _st("Block 3: starting eval-gemini")
                start_instance(ctx, "gemini", {"DK_VERTEX_CONTEXT_WINDOW": "1000000"})
            c = max(1, min(4, int(args.conc)))
            for arm in ("D4", "D5", "G1", "G2"):
                _st(f"Block 3: {arm} p2")
                await run_arm_pass(ctx, arm, 2, c, responses_path)
            if not args.no_restart_gemini:
                stop_instance(ctx, "gemini")
            _st("Block 3 complete", state="done")

        elif args.lane in ("gemma-all", "gemma-26b", "gemma-4b", "gemma-2b", "gemma-g9"):
            if args.lane in ("gemma-all", "gemma-26b"):
                log_free_g(memory_log_path, "step6_before_gemma_26b", {"model": "26B-A4B"})
                start_instance(ctx, "nomic")
                for arm, p_idx in (("D1", 1), ("G6", 1), ("D1", 2), ("G6", 2)):
                    _st(f"Gemma 26B: {arm} p{p_idx}")
                    await run_arm_pass(ctx, arm, p_idx, 1, responses_path)
                log_free_g(memory_log_path, "step6_after_loaded_gemma_26b", {"model": "26B-A4B"})
                start_instance(ctx, "nomic")
                log_free_g(memory_log_path, "step6_after_restart_gemma_26b", {"model": "26B-A4B"})

            if args.lane in ("gemma-all", "gemma-4b"):
                log_free_g(memory_log_path, "step6_before_gemma_4b", {"model": "E4B"})
                start_instance(ctx, "nomic")
                _st("Gemma 4B: D2")
                await run_arm_pass(ctx, "D2", 1, 1, responses_path)
                _st("Gemma 4B: G7")
                await run_arm_pass(ctx, "G7", 1, 1, responses_path)
                _st("Gemma 4B: Oracle")
                await run_oracle_for_model(ctx, "gemma4b", "gemma-4-E4B-it-Q4_K_M.gguf", "Gemma 4 4B @ 2048", oracle_resp_path)
                log_free_g(memory_log_path, "step6_after_loaded_gemma_4b", {"model": "E4B"})
                start_instance(ctx, "nomic")
                log_free_g(memory_log_path, "step6_after_restart_gemma_4b", {"model": "E4B"})

            if args.lane in ("gemma-all", "gemma-2b"):
                log_free_g(memory_log_path, "step6_before_gemma_2b", {"model": "E2B"})
                start_instance(ctx, "nomic")
                _st("Gemma 2B: D3")
                await run_arm_pass(ctx, "D3", 1, 1, responses_path)
                _st("Gemma 2B: G8")
                await run_arm_pass(ctx, "G8", 1, 1, responses_path)
                _st("Gemma 2B: Oracle")
                await run_oracle_for_model(ctx, "gemma2b", "gemma-4-E2B-it-Q4_K_M.gguf", "Gemma 4 2B @ 2048", oracle_resp_path)
                log_free_g(memory_log_path, "step6_after_loaded_gemma_2b", {"model": "E2B"})
                start_instance(ctx, "nomic")
                log_free_g(memory_log_path, "step6_after_restart_gemma_2b", {"model": "E2B"})

            if args.lane in ("gemma-all", "gemma-g9"):
                cp = json.loads(checkpoint_path.read_text()) if checkpoint_path.exists() else {"dropped": []}
                if "G9" not in set(cp.get("dropped") or []):
                    log_free_g(memory_log_path, "step6_before_gemma_g9_131k", {"model": "26B-A4B-131k"})
                    start_instance(ctx, "nomic", {"DK_LOCAL_CONTEXT_WINDOW": "131072"})
                    _st("Gemma 26B 131k: G9")
                    await run_arm_pass(ctx, "G9", 1, 1, responses_path)
                    log_free_g(memory_log_path, "step6_after_loaded_gemma_g9_131k", {"model": "26B-A4B-131k"})
                    start_instance(ctx, "nomic")
                    log_free_g(memory_log_path, "step6_after_restart_gemma_g9_131k", {"model": "26B-A4B-131k"})
                else:
                    print("[step6] G9 dropped per Block 1 checkpoint.", flush=True)
            stop_instance(ctx, "nomic")
            log_free_g(memory_log_path, "step6_after_all_gemma_stopped", {"instance": "nomic"})
            _st(f"{args.lane} complete", state="done")

        elif args.lane == "block5-g5":
            _st("Block 5: G5 on eval-nomic")
            start_instance(ctx, "nomic", {"DK_VERTEX_CONTEXT_WINDOW": "1000000"})
            await run_arm_pass(ctx, "G5", 1, 3, responses_path)
            stop_instance(ctx, "nomic")
            _st("Block 5 complete", state="done")

        elif args.lane == "grade-all":
            _st("Grading v2 responses")
            await grade_all_v2(ctx, responses_path, grades_path, concurrency=8)
            _st("Grading oracle responses")
            await grade_all_oracle(ctx, oracle_resp_path, oracle_grades_path)
            _st("Grading complete", state="done")
    except Exception as exc:
        _st(f"ERROR: {exc}", state="error")
        raise


if __name__ == "__main__":
    asyncio.run(main())
