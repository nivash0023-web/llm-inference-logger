"""
Provider abstraction — add new providers by implementing BaseLLMProvider.
Each provider returns a normalized ChatResult regardless of underlying API shape.
"""

import os
import time
import httpx
from datetime import datetime, timezone
from dataclasses import dataclass, field
from typing import Optional, AsyncIterator
from pricing import compute_cost


@dataclass
class ChatResult:
    content: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    model: str
    provider: str
    request_ts: datetime
    response_ts: datetime
    latency_ms: float
    cost_usd: float
    http_status: int = 200
    error: Optional[str] = None
    time_to_first_token_ms: Optional[float] = None


class BaseLLMProvider:
    name: str = "base"

    async def chat(
        self,
        messages: list[dict],
        model: str,
        stream: bool = False,
    ) -> ChatResult:
        raise NotImplementedError


# ── Anthropic ─────────────────────────────────────────────────────────────────

class AnthropicProvider(BaseLLMProvider):
    name = "anthropic"
    BASE_URL = "https://api.anthropic.com/v1/messages"

    def __init__(self):
        self.api_key = os.getenv("ANTHROPIC_API_KEY", "")

    async def chat(self, messages: list[dict], model: str, stream: bool = False) -> ChatResult:
        request_ts = datetime.now(timezone.utc)
        t0 = time.perf_counter()

        # Separate system messages
        system = ""
        filtered = []
        for m in messages:
            if m["role"] == "system":
                system = m["content"]
            else:
                filtered.append({"role": m["role"], "content": m["content"]})

        payload: dict = {
            "model": model,
            "max_tokens": 1024,
            "messages": filtered,
        }
        if system:
            payload["system"] = system

        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }

        try:
            async with httpx.AsyncClient(timeout=60) as client:
                resp = await client.post(self.BASE_URL, json=payload, headers=headers)
                response_ts = datetime.now(timezone.utc)
                latency_ms = (time.perf_counter() - t0) * 1000

                if resp.status_code != 200:
                    return ChatResult(
                        content="", input_tokens=0, output_tokens=0, total_tokens=0,
                        model=model, provider=self.name,
                        request_ts=request_ts, response_ts=response_ts,
                        latency_ms=latency_ms, cost_usd=0.0,
                        http_status=resp.status_code,
                        error=resp.text[:500],
                    )

                data = resp.json()
                content = data["content"][0]["text"]
                usage = data.get("usage", {})
                in_tok = usage.get("input_tokens", 0)
                out_tok = usage.get("output_tokens", 0)
                cost = compute_cost(self.name, model, in_tok, out_tok)

                return ChatResult(
                    content=content,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    total_tokens=in_tok + out_tok,
                    model=model,
                    provider=self.name,
                    request_ts=request_ts,
                    response_ts=response_ts,
                    latency_ms=latency_ms,
                    cost_usd=cost,
                    http_status=200,
                )
        except Exception as exc:
            response_ts = datetime.now(timezone.utc)
            return ChatResult(
                content="", input_tokens=0, output_tokens=0, total_tokens=0,
                model=model, provider=self.name,
                request_ts=request_ts, response_ts=response_ts,
                latency_ms=(time.perf_counter() - t0) * 1000,
                cost_usd=0.0, http_status=500, error=str(exc),
            )


# ── OpenAI ────────────────────────────────────────────────────────────────────

class OpenAIProvider(BaseLLMProvider):
    name = "openai"
    BASE_URL = "https://api.openai.com/v1/chat/completions"

    def __init__(self):
        self.api_key = os.getenv("OPENAI_API_KEY", "")

    async def chat(self, messages: list[dict], model: str, stream: bool = False) -> ChatResult:
        request_ts = datetime.now(timezone.utc)
        t0 = time.perf_counter()

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {"model": model, "messages": messages, "max_tokens": 1024}

        try:
            async with httpx.AsyncClient(timeout=60) as client:
                resp = await client.post(self.BASE_URL, json=payload, headers=headers)
                response_ts = datetime.now(timezone.utc)
                latency_ms = (time.perf_counter() - t0) * 1000

                if resp.status_code != 200:
                    return ChatResult(
                        content="", input_tokens=0, output_tokens=0, total_tokens=0,
                        model=model, provider=self.name,
                        request_ts=request_ts, response_ts=response_ts,
                        latency_ms=latency_ms, cost_usd=0.0,
                        http_status=resp.status_code, error=resp.text[:500],
                    )

                data = resp.json()
                content = data["choices"][0]["message"]["content"]
                usage = data.get("usage", {})
                in_tok = usage.get("prompt_tokens", 0)
                out_tok = usage.get("completion_tokens", 0)
                cost = compute_cost(self.name, model, in_tok, out_tok)

                return ChatResult(
                    content=content, input_tokens=in_tok, output_tokens=out_tok,
                    total_tokens=in_tok + out_tok, model=model, provider=self.name,
                    request_ts=request_ts, response_ts=response_ts,
                    latency_ms=latency_ms, cost_usd=cost, http_status=200,
                )
        except Exception as exc:
            response_ts = datetime.now(timezone.utc)
            return ChatResult(
                content="", input_tokens=0, output_tokens=0, total_tokens=0,
                model=model, provider=self.name,
                request_ts=request_ts, response_ts=response_ts,
                latency_ms=(time.perf_counter() - t0) * 1000,
                cost_usd=0.0, http_status=500, error=str(exc),
            )


# ── Google Gemini ─────────────────────────────────────────────────────────────

class GeminiProvider(BaseLLMProvider):
    name = "google"
    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(self):
        self.api_key = os.getenv("GOOGLE_API_KEY", "")

    async def chat(self, messages: list[dict], model: str, stream: bool = False) -> ChatResult:
        request_ts = datetime.now(timezone.utc)
        t0 = time.perf_counter()

        # Convert OpenAI-style messages to Gemini format
        contents = []
        for m in messages:
            if m["role"] == "system":
                continue  # Gemini handles system via systemInstruction
            role = "user" if m["role"] == "user" else "model"
            contents.append({"role": role, "parts": [{"text": m["content"]}]})

        payload = {"contents": contents, "generationConfig": {"maxOutputTokens": 1024}}
        url = self.BASE_URL.format(model=model) + f"?key={self.api_key}"

        try:
            async with httpx.AsyncClient(timeout=60) as client:
                resp = await client.post(url, json=payload)
                response_ts = datetime.now(timezone.utc)
                latency_ms = (time.perf_counter() - t0) * 1000

                if resp.status_code != 200:
                    return ChatResult(
                        content="", input_tokens=0, output_tokens=0, total_tokens=0,
                        model=model, provider=self.name,
                        request_ts=request_ts, response_ts=response_ts,
                        latency_ms=latency_ms, cost_usd=0.0,
                        http_status=resp.status_code, error=resp.text[:500],
                    )

                data = resp.json()
                content = data["candidates"][0]["content"]["parts"][0]["text"]
                usage = data.get("usageMetadata", {})
                in_tok = usage.get("promptTokenCount", 0)
                out_tok = usage.get("candidatesTokenCount", 0)
                cost = compute_cost(self.name, model, in_tok, out_tok)

                return ChatResult(
                    content=content, input_tokens=in_tok, output_tokens=out_tok,
                    total_tokens=in_tok + out_tok, model=model, provider=self.name,
                    request_ts=request_ts, response_ts=response_ts,
                    latency_ms=latency_ms, cost_usd=cost, http_status=200,
                )
        except Exception as exc:
            response_ts = datetime.now(timezone.utc)
            return ChatResult(
                content="", input_tokens=0, output_tokens=0, total_tokens=0,
                model=model, provider=self.name,
                request_ts=request_ts, response_ts=response_ts,
                latency_ms=(time.perf_counter() - t0) * 1000,
                cost_usd=0.0, http_status=500, error=str(exc),
            )


# ── Registry ──────────────────────────────────────────────────────────────────

_PROVIDERS = {
    "anthropic": AnthropicProvider(),
    "openai": OpenAIProvider(),
    "google": GeminiProvider(),
}


def get_provider(name: str) -> BaseLLMProvider:
    p = _PROVIDERS.get(name.lower())
    if not p:
        raise ValueError(f"Unknown provider: {name}. Available: {list(_PROVIDERS.keys())}")
    return p
