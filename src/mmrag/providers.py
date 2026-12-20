"""Choose the model provider in one place: Claude, Gemini, or none (offline)."""

from __future__ import annotations

import os

from .gemini import GeminiClient, gemini_credentials_present
from .llm import ClaudeClient, credentials_present

CLAUDE, GEMINI, OFFLINE = "claude", "gemini", "offline"
LLM = ClaudeClient | GeminiClient


def resolve_provider(mode: str | None = None) -> str:
    """Turn ``MMRAG_LLM`` into a provider. ``auto`` takes the first one with credentials."""
    mode = (mode or os.environ.get("MMRAG_LLM") or "auto").lower()
    if mode in (CLAUDE, GEMINI, OFFLINE):
        return mode
    if mode != "auto":
        raise ValueError(f"MMRAG_LLM must be auto, claude, gemini or offline, not '{mode}'")
    if credentials_present():
        return CLAUDE
    return GEMINI if gemini_credentials_present() else OFFLINE


def make_llm(provider: str | None = None) -> LLM:
    provider = provider or resolve_provider()
    return GeminiClient() if provider == GEMINI else ClaudeClient()
