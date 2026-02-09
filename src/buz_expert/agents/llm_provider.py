"""LLM provider abstraction with Claude implementation."""

from __future__ import annotations

import json
import time
from typing import Any, Protocol, runtime_checkable

import anthropic
from pydantic import BaseModel


class LLMResponse(BaseModel):
    content: str
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""
    latency_ms: float = 0.0

    def parse_json(self) -> dict[str, Any]:
        """Extract and parse JSON from response content."""
        text = self.content.strip()
        # Handle markdown code blocks
        if text.startswith("```"):
            lines = text.split("\n")
            # Remove first line (```json or ```) and last line (```)
            lines = [l for l in lines[1:] if l.strip() != "```"]
            text = "\n".join(lines)
        return json.loads(text)


@runtime_checkable
class LLMProvider(Protocol):
    def chat(
        self,
        messages: list[dict[str, str]],
        system: str = "",
        response_format: str | None = None,
    ) -> LLMResponse: ...

    async def achat(
        self,
        messages: list[dict[str, str]],
        system: str = "",
        response_format: str | None = None,
    ) -> LLMResponse: ...

    @property
    def model_id(self) -> str: ...

    @property
    def cost_per_input_token(self) -> float: ...

    @property
    def cost_per_output_token(self) -> float: ...


# ── Pricing table ─────────────────────────────────────────────────

MODEL_PRICING: dict[str, tuple[float, float]] = {
    # (input_cost_per_token, output_cost_per_token)
    "claude-opus-4-6": (15.0 / 1_000_000, 75.0 / 1_000_000),
    "claude-sonnet-4-5-20250929": (3.0 / 1_000_000, 15.0 / 1_000_000),
    "claude-haiku-4-5-20251001": (0.80 / 1_000_000, 4.0 / 1_000_000),
}


class ClaudeProvider:
    """Claude LLM provider using the Anthropic SDK."""

    def __init__(self, api_key: str, model: str = "claude-opus-4-6") -> None:
        self._client = anthropic.Anthropic(api_key=api_key)
        self._async_client = anthropic.AsyncAnthropic(api_key=api_key)
        self._model = model
        pricing = MODEL_PRICING.get(model, (15.0 / 1_000_000, 75.0 / 1_000_000))
        self._input_cost = pricing[0]
        self._output_cost = pricing[1]

    @property
    def model_id(self) -> str:
        return self._model

    @property
    def cost_per_input_token(self) -> float:
        return self._input_cost

    @property
    def cost_per_output_token(self) -> float:
        return self._output_cost

    def chat(
        self,
        messages: list[dict[str, str]],
        system: str = "",
        response_format: str | None = None,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self._model,
            "max_tokens": 4096,
            "messages": messages,
        }
        if system:
            kwargs["system"] = system
        start = time.monotonic()
        response = self._client.messages.create(**kwargs)
        elapsed = (time.monotonic() - start) * 1000
        return LLMResponse(
            content=response.content[0].text,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            model=self._model,
            latency_ms=elapsed,
        )

    async def achat(
        self,
        messages: list[dict[str, str]],
        system: str = "",
        response_format: str | None = None,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self._model,
            "max_tokens": 4096,
            "messages": messages,
        }
        if system:
            kwargs["system"] = system
        start = time.monotonic()
        response = await self._async_client.messages.create(**kwargs)
        elapsed = (time.monotonic() - start) * 1000
        return LLMResponse(
            content=response.content[0].text,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            model=self._model,
            latency_ms=elapsed,
        )
