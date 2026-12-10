from __future__ import annotations

import asyncio
import json
import subprocess
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx


class InstanceGate:
    """Reader-writer gate so an instance only restarts once in-flight HTTP calls finish."""

    def __init__(self) -> None:
        self._cond = asyncio.Condition()
        self._active = 0
        self._restarting = False

    @asynccontextmanager
    async def use_request(self):
        async with self._cond:
            await self._cond.wait_for(lambda: not self._restarting)
            self._active += 1
        try:
            yield
        finally:
            async with self._cond:
                self._active -= 1
                if self._active == 0:
                    self._cond.notify_all()

    @asynccontextmanager
    async def exclusive_restart(self):
        async with self._cond:
            await self._cond.wait_for(lambda: not self._restarting)
            self._restarting = True
            await self._cond.wait_for(lambda: self._active == 0)
        try:
            yield
        finally:
            async with self._cond:
                self._restarting = False
                self._cond.notify_all()


def capture_free_g() -> dict[str, Any]:
    raw = subprocess.check_output(["free", "-g"], text=True).strip()
    parsed: dict[str, dict[str, int]] = {}
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    for ln in lines[1:]:
        parts = ln.split()
        label = parts[0].rstrip(":").lower()
        nums = [int(x) for x in parts[1:] if x.lstrip("-").isdigit()]
        if label == "mem" and len(nums) >= 6:
            parsed["mem_gib"] = {
                "total": nums[0],
                "used": nums[1],
                "free": nums[2],
                "shared": nums[3],
                "buff_cache": nums[4],
                "available": nums[5],
            }
        elif label == "swap" and len(nums) >= 3:
            parsed["swap_gib"] = {
                "total": nums[0],
                "used": nums[1],
                "free": nums[2],
            }
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "raw": raw,
        **parsed,
    }


def log_memory_event(run_dir: Path, event: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    snap = capture_free_g()
    record = {"event": event, **(extra or {}), **snap}
    with open(run_dir / "memory_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return record


class DKClient:
    def __init__(self, timeout_s: float = 600.0) -> None:
        transport = httpx.AsyncHTTPTransport(local_address="0.0.0.0")
        self._client = httpx.AsyncClient(
            transport=transport,
            timeout=httpx.Timeout(timeout_s, connect=15.0),
        )
        self._provider_cache: dict[tuple[str, str], str] = {}
        self._tier_doc_ids_cache: dict[tuple[str, str], list[str]] = {}

    async def close(self) -> None:
        await self._client.aclose()

    async def wait_embedding_ready(self, base_url: str, timeout_s: float = 90.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_s
        last_err: Exception | None = None
        while time.monotonic() < deadline:
            try:
                resp = await self._client.get(f"{base_url}/embedding")
                resp.raise_for_status()
                data = resp.json()
                if data.get("ready") is True and data.get("pendingChunks", 1) == 0:
                    return data
            except Exception as exc:
                last_err = exc
            await asyncio.sleep(0.5)
        raise RuntimeError(f"Instance {base_url} did not report /embedding ready: {last_err}")

    async def ensure_instance_up(self, inst_cfg: dict[str, Any]) -> dict[str, Any]:
        base_url = inst_cfg["base_url"]
        try:
            return await self.wait_embedding_ready(base_url, timeout_s=4.0)
        except Exception:
            await asyncio.to_thread(subprocess.run, [inst_cfg["start_script"]], check=True)
            return await self.wait_embedding_ready(base_url, timeout_s=90.0)

    async def restart_instance(self, inst_cfg: dict[str, Any]) -> dict[str, Any]:
        await asyncio.to_thread(subprocess.run, [inst_cfg["stop_script"]], check=True)
        await asyncio.to_thread(subprocess.run, [inst_cfg["start_script"]], check=True)
        self._tier_doc_ids_cache.clear()
        return await self.wait_embedding_ready(inst_cfg["base_url"], timeout_s=90.0)

    async def resolve_provider_id(self, inst_name: str, inst_cfg: dict[str, Any], kind: str) -> str:
        if kind == "llamacpp":
            return "llamacpp"
        key = (inst_name, kind)
        if key in self._provider_cache:
            return self._provider_cache[key]
        resp = await self._client.get(f"{inst_cfg['base_url']}/providers")
        resp.raise_for_status()
        for p in resp.json():
            custom = p.get("custom") or {}
            if custom.get("type") == kind:
                self._provider_cache[key] = p["id"]
                return p["id"]
        raise RuntimeError(f"Provider kind '{kind}' not configured on instance '{inst_name}'")

    async def get_tier_doc_ids(self, inst_name: str, inst_cfg: dict[str, Any], tag: str) -> list[str]:
        key = (inst_name, tag)
        if key in self._tier_doc_ids_cache:
            return self._tier_doc_ids_cache[key]
        resp = await self._client.get(
            f"{inst_cfg['base_url']}/documents/ids",
            params={"mode": "active", "tag": tag},
        )
        resp.raise_for_status()
        ids = resp.json()["ids"]
        self._tier_doc_ids_cache[key] = ids
        return ids

    async def search(
        self,
        base_url: str,
        query: str,
        top_k: int,
        document_ids: list[str],
    ) -> dict[str, list[dict[str, Any]]]:
        params: list[tuple[str, str]] = [("query", query), ("topK", str(top_k))]
        for did in document_ids:
            params.append(("documentIds", did))
        resp = await self._client.get(f"{base_url}/search", params=params)
        if resp.status_code == 431 and document_ids:
            all_resp = await self._client.get(
                f"{base_url}/documents/ids", params={"mode": "active"}
            )
            all_resp.raise_for_status()
            if set(all_resp.json().get("ids", [])) == set(document_ids):
                resp = await self._client.get(
                    f"{base_url}/search",
                    params=[("query", query), ("topK", str(top_k))],
                )
        resp.raise_for_status()
        return resp.json()

    async def create_session(self, base_url: str) -> str:
        resp = await self._client.post(f"{base_url}/sessions")
        resp.raise_for_status()
        return resp.json()["id"]

    async def get_session_messages(self, base_url: str, session_id: str) -> list[dict[str, Any]]:
        resp = await self._client.get(f"{base_url}/sessions/{session_id}")
        resp.raise_for_status()
        return resp.json() or []

    async def stream_message(
        self,
        base_url: str,
        session_id: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        ttft_s: float | None = None
        complete_s: float | None = None
        events: list[dict[str, Any]] = []
        text_parts: list[str] = []
        reasoning_by_id: dict[str, str] = {}
        complete_ev: dict[str, Any] | None = None
        stream_error: str | None = None

        async with self._client.stream(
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
                elif etype == "complete":
                    complete_s = now - t0
                    complete_ev = ev
                elif etype == "error":
                    stream_error = ev.get("message", "Unknown stream error")

        stream_end_s = time.perf_counter() - t0
        if stream_error:
            raise RuntimeError(f"DK stream error: {stream_error}")
        if complete_ev is None:
            raise RuntimeError("DK stream ended without a 'complete' event")

        return {
            "ttft_s": round(ttft_s, 4) if ttft_s is not None else None,
            "total_s": round(complete_s if complete_s is not None else stream_end_s, 4),
            "stream_end_s": round(stream_end_s, 4),
            "answer_text": "".join(text_parts),
            "thinking_text": "\n".join(v for v in reasoning_by_id.values() if v),
            "complete_event": complete_ev,
            "events": events,
        }
