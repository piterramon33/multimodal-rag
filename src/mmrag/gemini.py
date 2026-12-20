"""Gemini as the vision and answer model, through Google's OpenAI-compatible endpoint.

``GeminiClient`` offers the same ``complete`` / ``complete_json`` methods as
``llm.ClaudeClient``, so the describer, the answerer and the OCR engine work with either.
Content arrives in the Anthropic block shape used across the project and is translated here.
"""

from __future__ import annotations

import json
import os
from typing import Any

from .llm import LLMError
from .models import Usage

try:  # Optional dependency: only the Gemini-backed components need it.
    import openai
except ImportError:  # pragma: no cover - exercised only without the 'gemini' extra
    openai = None  # type: ignore[assignment]

BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


def gemini_credentials_present() -> bool:
    return openai is not None and bool(os.environ.get("GEMINI_API_KEY"))


def to_openai_content(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Translate Anthropic-style text and base64 image blocks to chat-completions parts."""
    parts: list[dict[str, Any]] = []
    for block in blocks:
        if block["type"] == "image":
            source = block["source"]
            url = f"data:{source['media_type']};base64,{source['data']}"
            parts.append({"type": "image_url", "image_url": {"url": url}})
        else:
            parts.append({"type": "text", "text": block["text"]})
    return parts


def _describe_api_error(exc: Exception) -> str:
    # Google answers an invalid key with HTTP 400 ("Please pass a valid API key"), not 401, and
    # wraps the error in a list, so the SDK keeps the text in ``body`` but not in the message.
    bad_key = isinstance(exc, openai.BadRequestError) and "api key" in f"{exc} {exc.body}".lower()
    if bad_key or isinstance(exc, (openai.AuthenticationError, openai.PermissionDeniedError)):
        return "Gemini API credentials were rejected. Check GEMINI_API_KEY."
    if isinstance(exc, openai.NotFoundError):
        return "Gemini API returned 404. Check the configured model id (MMRAG_MODEL)."
    if isinstance(exc, openai.RateLimitError):
        return "Gemini API rate limit or free-tier quota reached. Retry later."
    if isinstance(exc, openai.APIStatusError):
        return f"Gemini API error (HTTP {exc.status_code})."
    if isinstance(exc, openai.APIConnectionError):
        return "Could not reach the Gemini API. Check the network connection."
    return f"Gemini API error: {type(exc).__name__}."


class GeminiClient:
    """Chat completions against Gemini, recording token usage for cost reporting."""

    def __init__(self, client: Any | None = None, model: str | None = None) -> None:
        if client is None:
            if openai is None:
                raise LLMError("Gemini support needs the 'gemini' extra: pip install 'mmrag[gemini]'")
            key = os.environ.get("GEMINI_API_KEY")
            if not key:
                # Without an explicit key the SDK would fall back to OPENAI_API_KEY and send
                # that key to Google.
                raise LLMError("Set GEMINI_API_KEY to use Gemini.")
            # Free-tier keys have a low per-minute limit; the SDK waits and retries on 429.
            client = openai.OpenAI(api_key=key, base_url=BASE_URL, max_retries=8)
        self.client = client
        self.model = model or os.environ.get("MMRAG_MODEL") or DEFAULT_GEMINI_MODEL
        self.usage = Usage()

    def complete(
        self,
        system: str,
        content: list[dict[str, Any]],
        schema: dict[str, Any] | None = None,
        max_tokens: int = 16000,
    ) -> tuple[str, Usage]:
        """Send one user turn. Returns the reply text and what this call cost in tokens."""
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": to_openai_content(content)},
            ],
        }
        if schema is not None:
            params["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "reply", "schema": schema, "strict": True},
            }
        try:
            reply = self.client.chat.completions.create(**params)
        except Exception as exc:
            if openai is not None and isinstance(exc, openai.APIError):
                raise LLMError(_describe_api_error(exc)) from exc
            raise

        used = Usage(calls=1)
        if reply.usage is not None:
            used.input_tokens = reply.usage.prompt_tokens or 0
            # Thinking tokens are billed as output but may be missing from completion_tokens.
            # They are always part of the total, so take whichever count is larger.
            used.output_tokens = max(
                reply.usage.completion_tokens or 0,
                (reply.usage.total_tokens or 0) - used.input_tokens,
            )
        self.usage.add(used)

        if not reply.choices:
            raise LLMError("The model returned no answer.")
        choice = reply.choices[0]
        if choice.finish_reason == "length":
            raise LLMError("The reply was cut off at the output limit.")
        if choice.finish_reason == "content_filter" or not choice.message.content:
            raise LLMError("The model declined this request or returned an empty answer.")
        return choice.message.content, used

    def complete_json(
        self, system: str, content: list[dict[str, Any]], schema: dict[str, Any]
    ) -> tuple[dict[str, Any], Usage]:
        text, used = self.complete(system, content, schema=schema)
        try:
            return json.loads(text), used
        except json.JSONDecodeError as exc:
            raise LLMError("The model reply was not valid JSON.") from exc
