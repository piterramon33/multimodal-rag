"""One place for Claude calls: request shape, error messages, token accounting and prices."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any

from .models import Usage

try:  # Optional dependency: only the Claude-backed components need it.
    import anthropic
except ImportError:  # pragma: no cover - exercised only without the 'llm' extra
    anthropic = None  # type: ignore[assignment]

DEFAULT_MODEL = "claude-opus-5-5"

# USD per million tokens (input, output). Claude: first-party list prices as of 2026-11-03.
# Check https://platform.claude.com/docs/en/about-claude/pricing before quoting costs.
PRICES: dict[str, tuple[float, float]] = {
    "claude-fable-5-2": (8.00, 40.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    # Gemini paid tier, read 2026-12-19 (https://ai.google.dev/gemini-api/docs/pricing). Output
    # includes thinking tokens. The free tier costs nothing, so there these are what-if prices.
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.8-flash": (1.50, 7.50),  # from 2027-01-01; half of this until then
}


class LLMError(RuntimeError):
    """A Claude call could not be made or did not return a usable answer."""


def cost_usd(usage: Usage, model: str) -> float | None:
    """Price ``usage`` at list rates, or None for a model missing from the price table."""
    if model not in PRICES:
        return None
    price_in, price_out = PRICES[model]
    return (usage.input_tokens * price_in + usage.output_tokens * price_out) / 1_000_000


def credentials_present() -> bool:
    """Whether the SDK is installed and has something to authenticate with."""
    if anthropic is None:
        return False
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    # `ant auth login` stores a profile the SDK picks up without any environment variable.
    return (Path.home() / ".config" / "anthropic").is_dir()


def image_block(png: bytes) -> dict[str, Any]:
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/png",
            "data": base64.standard_b64encode(png).decode("ascii"),
        },
    }


def _describe_api_error(exc: Exception) -> str:
    if isinstance(exc, anthropic.AuthenticationError):
        return "Claude API credentials were rejected. Check ANTHROPIC_API_KEY."
    if isinstance(exc, anthropic.PermissionDeniedError):
        return "The Claude API key lacks permission for this request."
    if isinstance(exc, anthropic.NotFoundError):
        return "Claude API returned 404. Check the configured model id (MMRAG_MODEL)."
    if isinstance(exc, anthropic.RateLimitError):
        return "Claude API rate limit reached. Retry shortly."
    if isinstance(exc, anthropic.APIStatusError):
        return f"Claude API error (HTTP {exc.status_code})."
    if isinstance(exc, anthropic.APIConnectionError):
        return "Could not reach the Claude API. Check the network connection."
    return f"Claude API error: {type(exc).__name__}."


class ClaudeClient:
    """Thin wrapper over ``messages.create`` that records token usage for cost reporting."""

    def __init__(
        self,
        client: Any | None = None,
        model: str | None = None,
        effort: str | None = None,
        use_fallbacks: bool | None = None,
    ) -> None:
        if client is None:
            if anthropic is None:
                raise LLMError("Claude support needs the 'llm' extra: pip install 'mmrag[llm]'")
            client = anthropic.Anthropic()
        self.client = client
        self.model = model or os.environ.get("MMRAG_MODEL", DEFAULT_MODEL)
        self.effort = effort or os.environ.get("MMRAG_EFFORT", "medium")
        if use_fallbacks is None:
            use_fallbacks = os.environ.get("MMRAG_FALLBACKS", "on").lower() != "off"
        self.use_fallbacks = use_fallbacks
        self.usage = Usage()

    def complete(
        self,
        system: str,
        content: list[dict[str, Any]],
        schema: dict[str, Any] | None = None,
        max_tokens: int = 16000,
    ) -> tuple[str, Usage]:
        """Send one user turn. Returns the reply text and what this call cost in tokens."""
        output_config: dict[str, Any] = {"effort": self.effort}
        if schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": schema}
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "output_config": output_config,
            "messages": [{"role": "user", "content": content}],
        }
        try:
            if self.use_fallbacks:
                # If a safety classifier declines the request, the API reruns it on the
                # model's default fallback inside the same call instead of failing.
                message = self.client.beta.messages.create(
                    **params, betas=["server-side-fallback-2026-07-01"], fallbacks="default"
                )
            else:
                message = self.client.messages.create(**params)
        except Exception as exc:
            if anthropic is not None and isinstance(exc, anthropic.APIError):
                raise LLMError(_describe_api_error(exc)) from exc
            raise

        used = Usage(
            calls=1,
            input_tokens=getattr(message.usage, "input_tokens", 0) or 0,
            output_tokens=getattr(message.usage, "output_tokens", 0) or 0,
        )
        self.usage.add(used)
        if message.stop_reason == "refusal":
            raise LLMError("The model declined this request.")
        text = "".join(b.text for b in message.content if getattr(b, "type", None) == "text")
        if message.stop_reason == "max_tokens":
            raise LLMError("The reply was cut off at the output limit.")
        return text, used

    def complete_json(
        self, system: str, content: list[dict[str, Any]], schema: dict[str, Any]
    ) -> tuple[dict[str, Any], Usage]:
        text, used = self.complete(system, content, schema=schema)
        try:
            return json.loads(text), used
        except json.JSONDecodeError as exc:
            raise LLMError("The model reply was not valid JSON.") from exc
