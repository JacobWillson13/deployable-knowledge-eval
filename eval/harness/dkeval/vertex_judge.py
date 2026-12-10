from __future__ import annotations

import asyncio
import json
import os
import warnings
from typing import Any, Callable

warnings.filterwarnings("ignore", message=".*without a quota project.*")

import google.auth
import google.auth.transport
import httpx

os.environ.setdefault("NO_GCE_CHECK", "true")


class _HttpxAuthResponse(google.auth.transport.Response):
    def __init__(self, resp: httpx.Response) -> None:
        self._resp = resp

    @property
    def status(self) -> int:
        return self._resp.status_code

    @property
    def headers(self) -> dict[str, str]:
        return dict(self._resp.headers)

    @property
    def data(self) -> bytes:
        return self._resp.content


class HttpxAuthRequest(google.auth.transport.Request):
    """Minimal google-auth transport backed by IPv4 httpx (no extra dependencies)."""

    def __init__(self) -> None:
        self._transport = httpx.HTTPTransport(local_address="0.0.0.0")

    def __call__(
        self,
        url: str,
        method: str = "GET",
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
        timeout: float | None = 30.0,
        **kwargs: Any,
    ) -> google.auth.transport.Response:
        with httpx.Client(transport=self._transport, timeout=timeout or 30.0) as client:
            resp = client.request(method=method, url=url, content=body, headers=headers)
            return _HttpxAuthResponse(resp)


class VertexJudgeClient:
    def __init__(self, judge_cfg: dict[str, Any]) -> None:
        self.model = judge_cfg["model"]
        self.base_url = os.path.expandvars(judge_cfg["vertex_base_url"]).rstrip("/")
        self.thinking_level = judge_cfg.get("thinking_level", "HIGH")
        self.response_mime_type = judge_cfg.get("response_mime_type", "application/json")
        self.max_output_tokens = int(judge_cfg.get("max_output_tokens", 8192))
        self.max_retries = int(judge_cfg.get("max_retries", 3))

        self._creds, _ = google.auth.default(
            scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
        self._auth_req = HttpxAuthRequest()
        self._token_lock = asyncio.Lock()

        transport = httpx.AsyncHTTPTransport(local_address="0.0.0.0")
        self._client = httpx.AsyncClient(
            transport=transport,
            timeout=httpx.Timeout(180.0, connect=15.0),
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def _bearer_token(self) -> str:
        async with self._token_lock:
            if not self._creds.valid or self._creds.expired or not self._creds.token:
                await asyncio.to_thread(self._creds.refresh, self._auth_req)
            assert self._creds.token
            return self._creds.token

    async def judge_json(
        self,
        system_prompt: str,
        user_prompt: str,
        validator: Callable[[dict[str, Any]], dict[str, Any]],
    ) -> tuple[dict[str, Any], dict[str, int]]:
        url = f"{self.base_url}/publishers/google/models/{self.model}:generateContent"
        total_usage = {"inputTokens": 0, "outputTokens": 0, "thinkingTokens": 0, "totalTokens": 0}
        last_err: Exception | None = None

        for attempt in range(max(4, self.max_retries)):
            try:
                token = await self._bearer_token()
                gen_cfg: dict[str, Any] = {
                    "responseMimeType": self.response_mime_type,
                    "maxOutputTokens": self.max_output_tokens,
                }
                if attempt == 0:
                    gen_cfg["thinkingConfig"] = {"thinkingLevel": self.thinking_level}
                elif attempt == 1:
                    gen_cfg["thinkingConfig"] = {"thinkingLevel": "LOW"}
                    gen_cfg["temperature"] = 0.2
                elif attempt >= 2:
                    # Omit thinkingConfig and use slight temperature to avoid RECITATION / empty-text blocks
                    gen_cfg["temperature"] = 0.3
                body = {
                    "systemInstruction": {"parts": [{"text": system_prompt}]},
                    "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                    "generationConfig": gen_cfg,
                }
                resp = await self._client.post(
                    url,
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Content-Type": "application/json",
                    },
                    json=body,
                )
                if resp.status_code in (429, 500, 502, 503, 504):
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                resp.raise_for_status()

                payload = resp.json()
                um = payload.get("usageMetadata") or {}
                total_usage["inputTokens"] += int(um.get("promptTokenCount", 0) or 0)
                total_usage["outputTokens"] += int(um.get("candidatesTokenCount", 0) or 0)
                total_usage["thinkingTokens"] += int(um.get("thoughtsTokenCount", 0) or 0)
                total_usage["totalTokens"] += int(um.get("totalTokenCount", 0) or 0)

                parts = (
                    ((payload.get("candidates") or [{}])[0].get("content") or {}).get("parts")
                    or []
                )
                raw_text = "".join(
                    p.get("text", "") for p in parts if not p.get("thought")
                ).strip()
                if raw_text.startswith("```"):
                    raw_text = raw_text.strip("`")
                    if raw_text.lower().startswith("json"):
                        raw_text = raw_text[4:].strip()
                parsed = json.loads(raw_text)
                if not isinstance(parsed, dict):
                    raise ValueError(f"Expected JSON object, got {type(parsed).__name__}")
                validated = validator(parsed)
                return validated, total_usage
            except Exception as exc:
                last_err = exc
                if attempt + 1 < self.max_retries:
                    await asyncio.sleep(1.5 * (2**attempt))

        raise RuntimeError(f"Judge failed after {self.max_retries} attempts: {last_err}")
