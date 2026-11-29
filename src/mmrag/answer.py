"""Answer a question from retrieved evidence.

The evidence handed to the model is the *original*, not the text that was embedded: a table
arrives whole as Markdown, a figure arrives as its image. ``ClaudeAnswerer`` reads both.
``OfflineAnswerer`` is a model-free fallback that looks a cell up in the retrieved tables or
picks the number nearest the question's words in a passage; it cannot read an image.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any, Protocol

import pandas as pd

from .llm import ClaudeClient, cost_usd, credentials_present, image_block
from .models import FIGURE, Answer, Element, Hit
from .text import numbers_in, tokenize


@dataclass
class Evidence:
    """One retrieved element with its originals loaded, labelled S1, S2, ... for citation."""

    label: str
    element: Element
    frame: pd.DataFrame | None = None
    image: bytes | None = None


ANSWER_SYSTEM = """\
You answer questions about PDF documents such as annual reports and equipment manuals, \
using the sources supplied with each question. The sources were retrieved for the question \
and are the originals from the document: tables in full as Markdown, figures as images with \
a short machine-written description, and text passages. Each one starts with a header such \
as [S2] that gives its file, page and type.

Use only these sources. Readers check your numbers against the document, so copy table \
values exactly as printed and carry over the unit or scale stated in the caption or column \
header, for example "USD millions". For a chart, read the value from the image itself rather \
than relying on the description. If the value is not printed on the chart, estimate it from \
the axis and gridlines and say that it is approximate. When the question needs arithmetic, \
do it and show the operands. A table transcribed from a scan may contain OCR errors; where \
its image is supplied, trust the image over the transcription. If the sources do not contain \
the answer, say so rather than guessing.

Reply with these fields. answer: one or two sentences for the reader. value: only the figure \
or short phrase that answers the question, written as printed with its unit and no other \
words, for example "164 USD millions", "10.0 bar" or "Asia-Pacific". sources: the labels of \
the sources that support the answer, the most important first. insufficient: true when the \
sources do not contain the answer."""

ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "value": {"type": "string"},
        "sources": {"type": "array", "items": {"type": "string"}},
        "insufficient": {"type": "boolean"},
    },
    "required": ["answer", "value", "sources", "insufficient"],
    "additionalProperties": False,
}


class Answerer(Protocol):
    name: str

    def answer(self, question: str, evidence: list[Evidence]) -> Answer: ...


def _header(item: Evidence) -> str:
    element = item.element
    kind = element.kind + (" (transcribed from a scan)" if element.from_ocr else "")
    part = f", part {element.part} of {element.parts}" if element.parts > 1 else ""
    return f"[{item.label}] {element.source}, page {element.page}, {kind}{part}"


def _hits(evidence: list[Evidence]) -> list[Hit]:
    return [Hit(item.element, 0.0) for item in evidence]


class ClaudeAnswerer:
    """Answer with Claude, passing original tables as Markdown and figures as images."""

    def __init__(self, llm: ClaudeClient | None = None) -> None:
        self.llm = llm or ClaudeClient()
        self.name = self.llm.model

    def build_content(self, question: str, evidence: list[Evidence]) -> list[dict[str, Any]]:
        content: list[dict[str, Any]] = []
        for item in evidence:
            element = item.element
            if element.kind == FIGURE:
                body = f"{element.caption}\nDescription: {element.summary}".strip()
            else:
                body = element.content
            content.append({"type": "text", "text": f"{_header(item)}\n{body}"})
            if item.image is not None:
                content.append(image_block(item.image))
        content.append({"type": "text", "text": f"Question: {question}"})
        return content

    def answer(self, question: str, evidence: list[Evidence]) -> Answer:
        data, used = self.llm.complete_json(
            ANSWER_SYSTEM, self.build_content(question, evidence), ANSWER_SCHEMA
        )
        by_label = {item.label.upper(): item.element.element_id for item in evidence}
        cited = [str(label).strip("[] ").upper() for label in data.get("sources", [])]
        return Answer(
            question=question,
            text=str(data.get("answer", "")).strip(),
            value=str(data.get("value", "")).strip(),
            source_ids=[by_label[label] for label in cited if label in by_label],
            hits=_hits(evidence),
            insufficient=bool(data.get("insufficient", False)),
            answerer=self.name,
            usage=used,
            cost_usd=cost_usd(used, self.llm.model),
        )


class OfflineAnswerer:
    """Model-free answers: cell lookup in retrieved tables, else the nearest number in text."""

    name = "offline (table lookup, no model)"

    @staticmethod
    def _share(label: str, terms: set[str]) -> tuple[float, int]:
        tokens = set(tokenize(label))
        matched = len(tokens & terms)
        return (matched / len(tokens) if tokens else 0.0, matched)

    def _lookup(self, frame: pd.DataFrame, terms: set[str]) -> tuple[float, str, str] | None:
        """Best (score, value, explanation) for a row label and column header in the question."""
        rows = [self._share(str(label), terms) for label in frame.iloc[:, 0]]
        row = max(range(len(rows)), key=rows.__getitem__, default=None)
        if row is None or rows[row][1] == 0:
            return None
        columns = [self._share(str(name), terms) for name in frame.columns[1:]]
        column = max(range(len(columns)), key=columns.__getitem__, default=None)
        label = str(frame.iloc[row, 0])
        if column is None or columns[column][1] == 0:
            if frame.shape[1] == 2:
                return rows[row][0], str(frame.iloc[row, 1]), f"row '{label}'"
            whole_row = " | ".join(str(cell) for cell in frame.iloc[row])
            return rows[row][0], whole_row, f"row '{label}' (no column matched the question)"
        name = str(frame.columns[column + 1])
        return rows[row][0] + columns[column][0], str(frame.iloc[row, column + 1]), f"row '{label}', column '{name}'"

    @staticmethod
    def _nearest_number(text: str, question: str, terms: set[str]) -> tuple[float, str, str] | None:
        """The number sitting closest to the question's words, with a snippet around it."""
        # Numbers the question itself mentions ("FY2025", "40 m3/h") are not the answer.
        asked = set(numbers_in(question)) | {float(t) for t in terms if t.isdigit()}
        words = re.findall(r"\S+", text)
        positions: dict[str, list[int]] = {}
        for index, word in enumerate(words):
            for token in tokenize(word):
                if token in terms:
                    positions.setdefault(token, []).append(index)
        if not positions:
            return None
        best: tuple[float, int] | None = None
        for index, word in enumerate(words):
            found = numbers_in(word)
            if not found or found[0] in asked:
                continue
            score = sum(1 / (1 + min(abs(index - p) for p in spots)) for spots in positions.values())
            if best is None or score > best[0]:
                best = (score, index)
        coverage = len(positions) / len(terms)
        if best is None:
            anchor = min(p for spots in positions.values() for p in spots)
            return coverage * 0.5, "", " ".join(words[max(0, anchor - 8) : anchor + 16])
        snippet = " ".join(words[max(0, best[1] - 10) : best[1] + 8])
        return coverage, words[best[1]].strip(".,;:()"), snippet

    def answer(self, question: str, evidence: list[Evidence]) -> Answer:
        terms = set(tokenize(question))
        result = Answer(question=question, text="", hits=_hits(evidence), answerer=self.name)
        if not terms or not evidence:
            result.text, result.insufficient = "No evidence was retrieved for this question.", True
            return result

        table: tuple[float, str, str, Evidence] | None = None
        passage: tuple[float, str, str, Evidence] | None = None
        for rank, item in enumerate(evidence):
            bonus = 0.05 * (len(evidence) - rank) / len(evidence)  # prefer better-ranked sources
            if item.frame is not None:
                found = self._lookup(item.frame, terms)
                # A caption that shares the question's subject breaks ties between tables
                # that both happen to have a matching row (every table has a "Total").
                bonus += 0.5 * len(terms & set(tokenize(item.element.caption))) / len(terms)
                if found and (table is None or found[0] + bonus > table[0]):
                    table = (found[0] + bonus, found[1], found[2], item)
            else:
                text = item.element.summary if item.element.kind == FIGURE else item.element.content
                found = self._nearest_number(text, question, terms)
                if found and (passage is None or found[0] + bonus > passage[0]):
                    passage = (found[0] + bonus, found[1], found[2], item)

        if table and (table[0] >= 1.2 or passage is None or passage[0] < 0.5):
            _, value, where, item = table
            result.value = value
            result.text = f"{value} ({where} of {item.element.caption or 'the table'}, page {item.element.page})."
            result.source_ids = [item.element.element_id]
        elif passage and passage[0] >= 0.3:
            _, value, snippet, item = passage
            result.value = value or snippet
            result.text = f"{value + ': ' if value else ''}“…{snippet}…” (page {item.element.page})"
            result.source_ids = [item.element.element_id]
            if item.element.kind == FIGURE and not item.element.described_by.startswith("claude"):
                result.warnings.append(
                    "This comes from text near or printed on a figure. Offline mode cannot read "
                    "values off the image itself."
                )
        else:
            result.text, result.insufficient = "The retrieved sources do not appear to contain the answer.", True
        if any(item.element.kind == FIGURE for item in evidence[:2]) and not result.warnings:
            result.warnings.append("A figure was retrieved but offline mode cannot read images.")
        return result


def get_answerer(mode: str | None = None) -> Answerer:
    mode = (mode or os.environ.get("MMRAG_LLM", "auto")).lower()
    if mode == "claude" or (mode == "auto" and credentials_present()):
        return ClaudeAnswerer()
    return OfflineAnswerer()
