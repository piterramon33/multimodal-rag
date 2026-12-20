"""OCR back ends for scanned pages.

Two shapes of engine are supported:

* a *box* engine (``read``) returns positioned text, from which ``layout`` rebuilds tables;
* a *transcribing* engine (``transcribe``) returns the page as Markdown with tables already
  laid out, which is what a vision model does best.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any, Protocol

from .llm import image_block
from .models import Usage
from .providers import CLAUDE, GEMINI, LLM, OFFLINE, make_llm, resolve_provider


@dataclass
class OcrBox:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    confidence: float = 1.0


class BoxOcr(Protocol):
    name: str

    def read(self, png: bytes) -> list[OcrBox]: ...


class RapidOcrEngine:
    """Local OCR via RapidOCR (PaddleOCR models on ONNX Runtime). Nothing leaves the machine."""

    name = "rapidocr"

    def __init__(self) -> None:
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError as exc:
            raise RuntimeError("Local OCR needs the 'ocr' extra: pip install 'mmrag[ocr]'") from exc
        self._engine = RapidOCR()

    def read(self, png: bytes) -> list[OcrBox]:
        result, _ = self._engine(png)
        boxes: list[OcrBox] = []
        for points, text, score in result or []:
            xs, ys = [p[0] for p in points], [p[1] for p in points]
            if text.strip():
                boxes.append(OcrBox(min(xs), min(ys), max(xs), max(ys), text.strip(), float(score)))
        return boxes


TRANSCRIBE_SYSTEM = """\
You transcribe scanned document pages for a search index. Your transcription replaces the \
page's missing text layer, and people will later check numbers in it against the scan, so \
fidelity matters more than polish."""

TRANSCRIBE_PROMPT = """\
Transcribe this scanned page to Markdown, in reading order.

Render every table as a Markdown table: header row first, one line per table row, and the \
table's caption on the line directly above it. Copy numbers, units and punctuation exactly \
as printed. Where something is unreadable write [illegible] instead of guessing. For a chart \
or picture, add one bracketed line saying what it shows.

Return only the transcription."""


class VisionOcrEngine:
    """Transcribe a scanned page with a vision model."""

    def __init__(self, llm: LLM | None = None) -> None:
        self.llm = llm or make_llm()
        self.name = f"{self.llm.model} (vision)"
        self.usage = Usage()

    def transcribe(self, png: bytes) -> str:
        text, used = self.llm.complete(
            TRANSCRIBE_SYSTEM, [image_block(png), {"type": "text", "text": TRANSCRIBE_PROMPT}]
        )
        self.usage.add(used)
        return text.strip()


_TABLE_LINE = re.compile(r"^\s*\|.*\|\s*$")
_RULE_LINE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


def split_markdown(markdown: str) -> list[tuple[str, Any]]:
    """Split a transcription into ("text", str) and ("table", rows) blocks, in order."""
    blocks: list[tuple[str, Any]] = []
    text: list[str] = []
    rows: list[list[str]] = []

    def flush_text() -> None:
        joined = "\n".join(text).strip()
        if joined:
            blocks.append(("text", joined))
        text.clear()

    def flush_rows() -> None:
        if rows:
            blocks.append(("table", [list(row) for row in rows]))
        rows.clear()

    for line in markdown.splitlines():
        if _TABLE_LINE.match(line):
            flush_text()
            if not _RULE_LINE.match(line):
                cells = re.split(r"(?<!\\)\|", line.strip().strip("|"))
                rows.append([cell.strip().replace("\\|", "|") for cell in cells])
        else:
            flush_rows()
            text.append(line)
    flush_rows()
    flush_text()
    return blocks


def get_ocr(name: str | None = None) -> Any | None:
    """Pick an OCR engine: local RapidOCR first, then a vision model, else none."""
    name = (name or os.environ.get("MMRAG_OCR", "auto")).lower()
    if name == "none":
        return None
    if name in ("auto", "rapidocr"):
        try:
            return RapidOcrEngine()
        except RuntimeError:
            if name == "rapidocr":
                raise
    provider = name if name in (CLAUDE, GEMINI) else resolve_provider()
    return None if provider == OFFLINE else VisionOcrEngine(make_llm(provider))
