"""Provider-agnostic streaming LLM client.

A single `Message`/`stream_chat` interface lets the rest of the app stay ignorant of
which provider is configured. Groq and OpenAI expose the same Chat Completions API
shape, so they share one implementation that differs only in base URL, key, and model.
Anthropic uses a different request/stream format and gets its own client.

Switching providers is a one-line change in `.env` (LLM_PROVIDER).
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol

import httpx

from app.config import Settings, get_settings


@dataclass
class Message:
    role: str  # "system" | "user" | "assistant"
    content: str


class LLMClient(Protocol):
    async def stream_chat(self, messages: list[Message]) -> AsyncIterator[str]:
        """Yield response text deltas as they arrive."""
        ...


class MissingAPIKeyError(RuntimeError):
    """Raised when the configured provider has no API key set."""


class OpenAICompatibleClient:
    """Works with any OpenAI Chat Completions-compatible endpoint (OpenAI, Groq)."""

    def __init__(self, *, base_url: str, api_key: str, model: str):
        if not api_key:
            raise MissingAPIKeyError(
                "No API key configured for the selected LLM provider."
            )
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._model = model

    async def stream_chat(self, messages: list[Message]) -> AsyncIterator[str]:
        payload = {
            "model": self._model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": 0.2,
            "stream": True,
        }
        headers = {"Authorization": f"Bearer {self._api_key}"}
        async with httpx.AsyncClient(timeout=120) as client:
            async with client.stream(
                "POST",
                f"{self._base_url}/chat/completions",
                json=payload,
                headers=headers,
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data = line.removeprefix("data: ").strip()
                    if data == "[DONE]":
                        break
                    delta = (
                        json.loads(data)
                        .get("choices", [{}])[0]
                        .get("delta", {})
                        .get("content")
                    )
                    if delta:
                        yield delta


class AnthropicClient:
    """Streaming client for the Anthropic Messages API."""

    def __init__(self, *, api_key: str, model: str):
        if not api_key:
            raise MissingAPIKeyError(
                "No API key configured for the selected LLM provider."
            )
        self._api_key = api_key
        self._model = model

    async def stream_chat(self, messages: list[Message]) -> AsyncIterator[str]:
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        chat = [
            {"role": m.role, "content": m.content}
            for m in messages
            if m.role != "system"
        ]
        payload = {
            "model": self._model,
            "system": system,
            "messages": chat,
            "max_tokens": 1024,
            "temperature": 0.2,
            "stream": True,
        }
        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": "2023-06-01",
        }
        async with httpx.AsyncClient(timeout=120) as client:
            async with client.stream(
                "POST",
                "https://api.anthropic.com/v1/messages",
                json=payload,
                headers=headers,
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    event = json.loads(line.removeprefix("data: ").strip())
                    if event.get("type") == "content_block_delta":
                        text = event.get("delta", {}).get("text")
                        if text:
                            yield text


def get_llm_client(settings: Settings | None = None) -> LLMClient:
    """Factory: build the client for the configured provider."""
    settings = settings or get_settings()
    provider = settings.llm_provider

    if provider == "groq":
        return OpenAICompatibleClient(
            base_url="https://api.groq.com/openai/v1",
            api_key=settings.groq_api_key,
            model=settings.llm_model,
        )
    if provider == "openai":
        return OpenAICompatibleClient(
            base_url="https://api.openai.com/v1",
            api_key=settings.openai_api_key,
            model=settings.llm_model,
        )
    if provider == "anthropic":
        return AnthropicClient(
            api_key=settings.anthropic_api_key,
            model=settings.llm_model,
        )
    raise ValueError(f"Unknown LLM provider: {provider!r}")
