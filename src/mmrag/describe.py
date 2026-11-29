"""Write the short description of each figure that gets embedded for search.

``ClaudeDescriber`` looks at the image. ``OfflineDescriber`` cannot: it assembles the
caption, any text printed on the figure and the surrounding prose. That is enough to *find*
a figure but it does not read a bar height, so chart values stay out of reach offline.
"""

from __future__ import annotations

import os
from typing import Any, Protocol

from .llm import ClaudeClient, credentials_present, image_block
from .models import Element, Usage

DESCRIBE_SYSTEM = """\
You write search descriptions for figures extracted from business reports and technical \
manuals. Each description is embedded in a vector index and shown beside the original \
image, so someone looking for a number that appears only in this figure should be able to \
find it through your text."""

DESCRIBE_PROMPT = """\
Caption: {caption}
Text near the figure: {context}

Describe this figure in at most 150 words: what kind of figure it is, what its axes or \
categories and series are (with units), and the values it shows. List each data point you \
can read. Copy values printed on the figure exactly; prefix values you estimate from a bar \
height or a line position with "~". For a photo or diagram rather than a chart, say what it \
depicts and name its labelled parts. Write plain sentences with no preamble."""


class Describer(Protocol):
    name: str
    usage: Usage

    def describe(self, png: bytes, element: Element, context: str) -> str: ...


class ClaudeDescriber:
    """Describe a figure with a vision model."""

    def __init__(self, llm: ClaudeClient | None = None) -> None:
        self.llm = llm or ClaudeClient()
        self.name = self.llm.model
        self.usage = Usage()

    def describe(self, png: bytes, element: Element, context: str) -> str:
        prompt = DESCRIBE_PROMPT.format(
            caption=element.caption or "(none)", context=context.strip()[:800] or "(none)"
        )
        text, used = self.llm.complete(
            DESCRIBE_SYSTEM, [image_block(png), {"type": "text", "text": prompt}]
        )
        self.usage.add(used)
        return text.strip()


class OfflineDescriber:
    """Caption + printed text + nearby prose. No model call, no cost, no value reading."""

    name = "offline (caption and printed text, image not read)"

    def __init__(self, ocr: Any | None = None) -> None:
        # A box OCR engine lets us pick up labels printed on raster charts ("Engineering 38%").
        self.ocr = ocr if hasattr(ocr, "read") else None
        self.usage = Usage()

    def describe(self, png: bytes, element: Element, context: str) -> str:
        printed = element.content.removeprefix(element.caption).strip()
        if not printed and self.ocr is not None:
            boxes = sorted(self.ocr.read(png), key=lambda b: (round(b.y0 / 12), b.x0))
            printed = "; ".join(b.text for b in boxes if b.confidence >= 0.5)
        parts = [element.caption or "Figure without a caption."]
        if printed:
            parts.append(f"Text printed on the figure: {printed}.")
        if context.strip():
            parts.append(f"Nearby text: {context.strip()[:400]}")
        return " ".join(parts)


def get_describer(mode: str | None = None, ocr: Any | None = None) -> Describer:
    mode = (mode or os.environ.get("MMRAG_LLM", "auto")).lower()
    if mode == "claude" or (mode == "auto" and credentials_present()):
        return ClaudeDescriber()
    return OfflineDescriber(ocr)
