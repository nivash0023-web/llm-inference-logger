"""
llm_logger_sdk — lightweight wrapper around any LLM provider.

Usage:
    from llm_logger_sdk import LLMLogger

    logger = LLMLogger(
        ingestion_url="http://localhost:8000/api/ingest",
        provider="anthropic",
        model="claude-sonnet-4-20250514",
    )

    async with logger.session() as session:
        result = await session.chat("Hello, who are you?")
        print(result.content)
"""

import asyncio
import time
import uuid
import os
import re
import httpx
from datetime import datetime, timezone
from dataclasses import dataclass, field
from typing import Optional, Callable, Any


# ── PII scrubber (mirrors backend/pii.py — self-contained so SDK has no deps) ──

_PII_PATTERNS = [
    re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}"),
    re.compile(r"(\+?\d[\s\-.]?){9,13}\d"),
    re.compile(r"\b\d{3}[-\s]?\d{2}[-\s]?\d{4}\b"),
    re.compile(r"\b(?:\d[ \-]?){13,16}\b"),
]


def _redact(text: str):
    detected = False
    for p in _PII_PATTERNS:
        new, n = p.subn("[REDACTED]", text)
        if n:
            detected = True
            text = new
    return text, detected


# ── Pricing (minimal) ──────────────────────────────────────────────────────────

_PRICING = {
    "anthropic": {
        "claude-sonnet-4": (3.00, 15.00),
        "claude-haiku-4":  (0.80,  4.00),
        "claude-opus-4":  (15.00, 75.00),
    },
    "openai": {
        "gpt-4o":   (2.50, 10.00),
        "gpt-4.1":  (2.00,  8.00),
        "gpt-3.5":  (0.50,  1.50),
    },
}


def _cost(provider, model, inp, out):
    for k, (i, o) in _PRICING.get(provider, {}).items():
        if k in model:
            return round((inp * i + out * o) / 1_000_000, 8)
    return 0.0


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class LLMResult:
    content: str
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    model: str = ""
    provider: str = ""
    error: Optional[str] = None
    pii_detected: bool = False


# ── Session ───────────────────────────────────────────────────────────────────

class LLMSession:
    """
    Represents a single conversation session.
    Maintains message history and fires logs to ingestion endpoint.
    """

    def __init__(
        self,
        logger: "LLMLogger",
        conversation_id: str,
        system_prompt: Optional[str] = None,
    ):
        self._logger = logger
        self.conversation_id = conversation_id
        self._history: list[dict] = []
        if system_prompt:
            self._history.append({"role": "system", "content": system_prompt})

    async def chat(self, user_message: str) -> LLMResult:
        self._history.append({"role": "user", "content": user_message})
        result = await self._logger._call(self._history, self.conversation_id)
        if not result.error:
            self._history.append({"role": "assistant", "content": result.content})
        return result

    def reset(self):
        self._history = [m for m in self._history if m["role"] == "system"]


# ── Main Logger class ─────────────────────────────────────────────────────────

class LLMLogger:
    """
    Wraps an LLM provider (Anthropic / OpenAI / Google) and ships logs
    to the ingestion endpoint in the background — never blocks the caller.
    """

    ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
    OPENAI_URL = "https://api.openai.com/v1/chat/completions"
    GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(
        self,
        ingestion_url: str = "http://localhost:8000/api/ingest",
        provider: str = "anthropic",
        model: str = "claude-sonnet-4-20250514",
        api_key: Optional[str] = None,
        system_prompt: Optional[str] = None,
        enable_pii_redaction: bool = True,
        on_error: Optional[Callable[[Exception], Any]] = None,
    ):
        self.ingestion_url = ingestion_url
        self.provider = provider
        self.model = model
        self.api_key = api_key or self._auto_key()
        self.system_prompt = system_prompt
        self.enable_pii_redaction = enable_pii_redaction
        self.on_error = on_error or (lambda e: print(f"[LLMLogger] log error: {e}"))

    def _auto_key(self):
        keys = {
            "anthropic": "ANTHROPIC_API_KEY",
            "openai": "OPENAI_API_KEY",
            "google": "GOOGLE_API_KEY",
        }
        return os.getenv(keys.get(self.provider, ""), "")

    def new_session(self, system_prompt: Optional[str] = None) -> LLMSession:
        cid = str(uuid.uuid4())
        return LLMSession(self, cid, system_prompt or self.system_prompt)

    async def _call(self, messages: list[dict], conversation_id: str) -> LLMResult:
        request_ts = datetime.now(timezone.utc)
        t0 = time.perf_counter()

        try:
            if self.provider == "anthropic":
                result = await self._call_anthropic(messages)
            elif self.provider == "openai":
                result = await self._call_openai(messages)
            elif self.provider == "google":
                result = await self._call_gemini(messages)
            else:
                raise ValueError(f"Unsupported provider: {self.provider}")
        except Exception as exc:
            result = LLMResult(content="", error=str(exc))

        result.latency_ms = (time.perf_counter() - t0) * 1000
        result.model = self.model
        result.provider = self.provider

        # PII check
        if self.enable_pii_redaction:
            user_msg = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
            _, pii_in = _redact(user_msg)
            _, pii_out = _redact(result.content)
            result.pii_detected = pii_in or pii_out

        # Fire-and-forget log
        asyncio.ensure_future(
            self._ship_log(result, messages, conversation_id, request_ts)
        )

        return result

    async def _call_anthropic(self, messages: list[dict]) -> LLMResult:
        system = ""
        filtered = []
        for m in messages:
            if m["role"] == "system":
                system = m["content"]
            else:
                filtered.append(m)

        payload: dict = {"model": self.model, "max_tokens": 1024, "messages": filtered}
        if system:
            payload["system"] = system

        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(
                self.ANTHROPIC_URL,
                json=payload,
                headers={
                    "x-api-key": self.api_key,
                    "anthropic-version": "2023-06-01",
                },
            )
        if resp.status_code != 200:
            return LLMResult(content="", error=f"HTTP {resp.status_code}: {resp.text[:200]}")
        data = resp.json()
        usage = data.get("usage", {})
        in_tok, out_tok = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
        return LLMResult(
            content=data["content"][0]["text"],
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=in_tok + out_tok,
            cost_usd=_cost(self.provider, self.model, in_tok, out_tok),
        )

    async def _call_openai(self, messages: list[dict]) -> LLMResult:
        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(
                self.OPENAI_URL,
                json={"model": self.model, "messages": messages, "max_tokens": 1024},
                headers={"Authorization": f"Bearer {self.api_key}"},
            )
        if resp.status_code != 200:
            return LLMResult(content="", error=f"HTTP {resp.status_code}: {resp.text[:200]}")
        data = resp.json()
        usage = data.get("usage", {})
        in_tok = usage.get("prompt_tokens", 0)
        out_tok = usage.get("completion_tokens", 0)
        return LLMResult(
            content=data["choices"][0]["message"]["content"],
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=in_tok + out_tok,
            cost_usd=_cost(self.provider, self.model, in_tok, out_tok),
        )

    async def _call_gemini(self, messages: list[dict]) -> LLMResult:
        contents = [
            {"role": "user" if m["role"] == "user" else "model",
             "parts": [{"text": m["content"]}]}
            for m in messages if m["role"] != "system"
        ]
        url = self.GEMINI_URL.format(model=self.model) + f"?key={self.api_key}"
        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(url, json={"contents": contents})
        if resp.status_code != 200:
            return LLMResult(content="", error=f"HTTP {resp.status_code}: {resp.text[:200]}")
        data = resp.json()
        usage = data.get("usageMetadata", {})
        in_tok = usage.get("promptTokenCount", 0)
        out_tok = usage.get("candidatesTokenCount", 0)
        return LLMResult(
            content=data["candidates"][0]["content"]["parts"][0]["text"],
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=in_tok + out_tok,
            cost_usd=_cost(self.provider, self.model, in_tok, out_tok),
        )

    async def _ship_log(
        self,
        result: LLMResult,
        messages: list[dict],
        conversation_id: str,
        request_ts: datetime,
    ):
        user_msg = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        in_preview, _ = _redact(user_msg[:500])
        out_preview, _ = _redact((result.content or "")[:500])

        payload = {
            "conversation_id": conversation_id,
            "provider": self.provider,
            "model": self.model,
            "request_ts": request_ts.isoformat(),
            "response_ts": datetime.now(timezone.utc).isoformat(),
            "latency_ms": result.latency_ms,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "total_tokens": result.total_tokens,
            "cost_usd": result.cost_usd,
            "status": "error" if result.error else "success",
            "error_message": result.error,
            "is_streaming": False,
            "input_preview": in_preview,
            "output_preview": out_preview,
            "pii_detected": result.pii_detected,
        }

        try:
            async with httpx.AsyncClient(timeout=5) as client:
                await client.post(self.ingestion_url, json=payload)
        except Exception as exc:
            self.on_error(exc)
