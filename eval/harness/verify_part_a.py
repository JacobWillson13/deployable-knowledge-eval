#!/usr/bin/env python3
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dkeval.dk_client import DKClient
from dkeval.v2_config import load_v2_context

INST_DIR = Path(os.environ.get("DK_EVAL_ROOT", ".")) / "instances/eval-gemini"
BASE_URL = "http://127.0.0.1:5192"
APP_LOG = INST_DIR / "logs/app.jsonl"
OUT_PATH = Path(os.environ.get("DK_EVAL_ROOT", ".")) / "runs/v2_pilot2/part_a_verification.json"


def restart_gemini(ctx_window: int) -> None:
    subprocess.run([str(INST_DIR / "stop.sh")], check=True)
    env = os.environ.copy()
    env["DK_VERTEX_CONTEXT_WINDOW"] = str(ctx_window)
    subprocess.run([str(INST_DIR / "start.sh")], env=env, check=True)


def tail_app_log_since(iso_since: str) -> list[dict[str, Any]]:
    rows = []
    if not APP_LOG.exists():
        return rows
    for ln in APP_LOG.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            r = json.loads(ln)
        except Exception:
            continue
        if (r.get("time") or "") >= iso_since:
            rows.append(r)
    return rows


async def main() -> None:
    ctx = load_v2_context(str(Path(os.environ.get("DK_EVAL_CONFIG_V2", Path(__file__).resolve().parent / "config_v2.yaml"))), run_dir_arg="v2_pilot2", create_run_dir=True)
    client = DKClient(timeout_s=300.0)
    results: dict[str, Any] = {}

    try:
        # 1. Start eval-gemini with 1,000,000 context window for caching + abort + 3.8-flash check
        print("=== Part A.1: Prompt Caching Verification (4-turn gemini-4-hydrogen) ===", flush=True)
        restart_gemini(1_000_000)
        await client.wait_embedding_ready(BASE_URL, timeout_s=90.0)

        # Verify gemini-3.8-flash is listed in provider models
        provider_id = await client.resolve_provider_id("gemini", {"base_url": BASE_URL}, "vertex")
        m_resp = await client._client.get(f"{BASE_URL}/providers/{provider_id}/models")
        models_list = m_resp.json() if m_resp.status_code == 200 else []
        results["gemini_3_8_flash_listed"] = any(
            (m.get("id") if isinstance(m, dict) else m) == "gemini-3.8-flash" for m in (models_list if isinstance(models_list, list) else [])
        )
        print("gemini-3.8-flash listed in provider models:", results["gemini_3_8_flash_listed"], flush=True)

        doc_ids = (await client._client.get(f"{BASE_URL}/documents/ids", params={"mode": "active"})).json()["ids"]
        q03 = ctx.questions_by_id["v2_03"]

        # 4-turn run: agent_max_turns=3 -> 3 tool turns + 1 final answer turn = 4 model turns
        sid_cache = await client.create_session(BASE_URL)
        payload_cache = {
            "message": q03["question"],
            "skill_id": None,
            "model_id": "gemini-4-hydrogen",
            "provider_id": provider_id,
            "max_tokens": 4096,
            "temperature": 0.2,
            "top_k": 8,
            "reasoning_budget": 8192,
            "agent_max_turns": 3,
            "tools_enabled": True,
            "enabled_tools": ["corpus_details", "get_datetime", "read_chunks", "search"],
            "conversational": False,
            "prompt_template_id": None,
            "persona": "",
            "document_ids": doc_ids,
            "rag_top_k": 15,
            "search_enabled": True,
        }
        sr = await client.stream_message(BASE_URL, sid_cache, payload_cache)
        ce = sr["complete_event"]
        ubt = ce.get("usageByTurn") or []
        usage = ce.get("usage") or {}
        turn_stats = []
        for idx, u in enumerate(ubt, 1):
            in_t = int(u.get("inputTokens") or 0)
            c_t = int(u.get("cachedTokens") or 0)
            frac = (c_t / in_t) if in_t > 0 else 0.0
            turn_stats.append({
                "turn": idx,
                "inputTokens": in_t,
                "cachedTokens": u.get("cachedTokens"),
                "cache_hit_fraction": round(frac, 4),
                "outputTokens": int(u.get("outputTokens") or 0),
                "thinkingTokens": int(u.get("thinkingTokens") or 0),
            })
        sess_msgs = await client.get_session_messages(BASE_URL, sid_cache)
        asst_meta = (next((m for m in sess_msgs if m.get("role") == "assistant"), {}) or {}).get("metadata") or {}
        spend_c = ctx.record_spend(
            "part_a_verify_cache",
            "gemini-4-hydrogen:v2_03:4turns",
            "gemini-4-hydrogen",
            int(usage.get("inputTokens") or 0),
            int(usage.get("outputTokens") or 0),
            int(usage.get("thinkingTokens") or 0),
            int(usage.get("cachedTokens") or 0),
        )
        # Also verify live usage events appeared in stream
        live_usage_events = [
            ev["progress"]
            for ev in sr["events"]
            if ev.get("type") == "agent"
            and (ev.get("progress") or {}).get("kind") == "model"
            and (ev.get("progress") or {}).get("status") == "completed"
            and (ev.get("progress") or {}).get("usage")
        ]
        results["caching_verification"] = {
            "session_id": sid_cache,
            "model": "gemini-4-hydrogen",
            "contextWindowTokens": (asst_meta.get("agent") or {}).get("contextWindowTokens"),
            "model_turns": ce.get("modelTurns"),
            "live_usage_events_seen": len(live_usage_events),
            "turns": turn_stats,
            "total_usage": usage,
            "cost_no_discount_usd": spend_c["cost_no_discount_usd"],
            "cost_with_cache_usd": spend_c["cost_with_cache_usd"],
            "turns_2_to_end_all_cached_gt_0": len(turn_stats) >= 2 and all((t["cachedTokens"] or 0) > 0 for t in turn_stats[1:]),
        }
        print("Caching result:", json.dumps(results["caching_verification"], indent=2), flush=True)

        # 2. Server-side abort verification
        print("\n=== Part A.2: Server-Side Abort Verification ===", flush=True)
        sid_abort = await client.create_session(BASE_URL)
        q05 = ctx.questions_by_id["v2_05"]
        payload_abort = dict(payload_cache, message=q05["question"], agent_max_turns=20)
        t_start_iso = datetime.now(timezone.utc).isoformat()
        abort_resp_json = None
        abort_time_iso = None
        first_turn_usage = None

        async with client._client.stream(
            "POST", f"{BASE_URL}/sessions/{sid_abort}/messages", json=payload_abort
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                s = line.strip()
                if not s:
                    continue
                ev = json.loads(s)
                if (
                    ev.get("type") == "agent"
                    and (ev.get("progress") or {}).get("kind") == "model"
                    and (ev.get("progress") or {}).get("status") == "completed"
                ):
                    first_turn_usage = (ev.get("progress") or {}).get("usage")
                    # Immediately call POST /sessions/{id}/abort
                    ab = await client._client.post(f"{BASE_URL}/sessions/{sid_abort}/abort")
                    abort_resp_json = ab.json()
                    abort_time_iso = datetime.now(timezone.utc).isoformat()
                    break

        # Wait 12 seconds and verify ZERO chat model turns occurred after abort_time_iso
        await asyncio.sleep(12.0)
        after_logs = tail_app_log_since(t_start_iso)
        chat_turns_before = [
            r for r in after_logs
            if (r.get("fields") or {}).get("purpose") == "chat"
            and (r.get("time") or "") <= (abort_time_iso or "")
        ]
        chat_turns_after = [
            r for r in after_logs
            if (r.get("fields") or {}).get("purpose") == "chat"
            and (r.get("time") or "") > (abort_time_iso or "")
        ]
        abort_log_msgs = [
            {"time": r.get("time"), "message": r.get("message"), "fields": r.get("fields")}
            for r in after_logs
            if "abort" in (r.get("message") or "").lower() or "cancel" in (r.get("message") or "").lower()
        ]
        if first_turn_usage:
            ctx.record_spend(
                "part_a_verify_abort",
                "gemini-4-hydrogen:v2_05:aborted_after_t1",
                "gemini-4-hydrogen",
                int(first_turn_usage.get("inputTokens") or 0),
                int(first_turn_usage.get("outputTokens") or 0),
                int(first_turn_usage.get("thinkingTokens") or 0),
                int(first_turn_usage.get("cachedTokens") or 0),
            )
        results["abort_verification"] = {
            "session_id": sid_abort,
            "abort_endpoint_response": abort_resp_json,
            "abort_time_utc": abort_time_iso,
            "first_turn_usage": first_turn_usage,
            "chat_turns_logged_before_abort": len(chat_turns_before),
            "chat_turns_logged_after_abort_12s_wait": len(chat_turns_after),
            "abort_log_messages": abort_log_msgs,
            "billing_stopped_cleanly": len(chat_turns_after) == 0,
        }
        print("Abort result:", json.dumps(results["abort_verification"], indent=2), flush=True)

        # 3. Context window = 200000 compaction verification
        print("\n=== Part A.3: 200k Context Window Compaction Verification ===", flush=True)
        restart_gemini(200_000)
        await client.wait_embedding_ready(BASE_URL, timeout_s=90.0)
        t_comp_iso = datetime.now(timezone.utc).isoformat()
        sid_comp = await client.create_session(BASE_URL)
        payload_comp = dict(payload_cache, message=q05["question"], agent_max_turns=12)
        sr_c = await client.stream_message(BASE_URL, sid_comp, payload_comp)
        ce_c = sr_c["complete_event"]
        ubt_c = ce_c.get("usageByTurn") or []
        usage_c = ce_c.get("usage") or {}
        sess_msgs_c = await client.get_session_messages(BASE_URL, sid_comp)
        asst_meta_c = (next((m for m in sess_msgs_c if m.get("role") == "assistant"), {}) or {}).get("metadata") or {}
        comp_logs = [
            {"time": r.get("time"), "message": r.get("message"), "fields": r.get("fields")}
            for r in tail_app_log_since(t_comp_iso)
            if "compact" in (r.get("message") or "").lower()
        ]
        spend_comp = ctx.record_spend(
            "part_a_verify_compaction",
            "gemini-4-hydrogen:v2_05:ctx200k",
            "gemini-4-hydrogen",
            int(usage_c.get("inputTokens") or 0),
            int(usage_c.get("outputTokens") or 0),
            int(usage_c.get("thinkingTokens") or 0),
            int(usage_c.get("cachedTokens") or 0),
        )
        per_turn_in = [int(u.get("inputTokens") or 0) for u in ubt_c]
        per_turn_cached = [u.get("cachedTokens") for u in ubt_c]
        results["compaction_verification"] = {
            "session_id": sid_comp,
            "model": "gemini-4-hydrogen",
            "env_DK_VERTEX_CONTEXT_WINDOW": 200000,
            "observed_contextWindowTokens": (asst_meta_c.get("agent") or {}).get("contextWindowTokens"),
            "model_turns": ce_c.get("modelTurns"),
            "per_turn_input_tokens": per_turn_in,
            "per_turn_cached_tokens": per_turn_cached,
            "max_turn_input_tokens": max(per_turn_in) if per_turn_in else 0,
            "stayed_under_200k": (max(per_turn_in) if per_turn_in else 0) < 200_000,
            "compaction_events_logged": len(comp_logs),
            "compaction_logs": comp_logs[:10],
            "cost_no_discount_usd": spend_comp["cost_no_discount_usd"],
            "cost_with_cache_usd": spend_comp["cost_with_cache_usd"],
        }
        print("Compaction result:", json.dumps(results["compaction_verification"], indent=2), flush=True)

        OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved Part A Vertex verification to {OUT_PATH}", flush=True)
        print(f"Running spend (no_disc / cached): ${ctx.current_spend_usd(True):.4f} / ${ctx.current_spend_usd(False):.4f}", flush=True)
    finally:
        await client.close()
        subprocess.run([str(INST_DIR / "stop.sh")], check=False)


if __name__ == "__main__":
    asyncio.run(main())
