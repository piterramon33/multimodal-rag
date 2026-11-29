"""Data shapes passed between the parser, the index and the answerer."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

TEXT, TABLE, FIGURE = "text", "table", "figure"


@dataclass
class Element:
    """One retrievable unit of a PDF page: a text passage, a whole table, or a figure.

    ``summary`` is what gets embedded. ``content`` is the original as text (the passage, the
    table as Markdown, or a figure's caption plus any text printed on it). ``csv`` and
    ``image`` point at the original files kept beside the index, relative to its root.
    """

    element_id: str
    doc_id: str
    source: str
    page: int
    kind: str
    bbox: tuple[float, float, float, float]
    content: str
    caption: str = ""
    summary: str = ""
    csv: str = ""
    image: str = ""
    from_ocr: bool = False
    part: int = 1
    parts: int = 1
    described_by: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Element":
        data = dict(data)
        data["bbox"] = tuple(data["bbox"])
        return cls(**data)

    @property
    def label(self) -> str:
        name = self.caption or {TEXT: "Text passage", TABLE: "Table", FIGURE: "Figure"}[self.kind]
        return f"{self.source}, page {self.page}: {name}"


@dataclass
class Usage:
    """Token spend for a set of model calls, priced by ``llm.cost_usd``."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, other: "Usage") -> None:
        self.calls += other.calls
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens


@dataclass
class ParsedDocument:
    doc_id: str
    source: str
    pages: int
    elements: list[Element] = field(default_factory=list)
    # element_id -> PNG bytes (figures, scanned regions) or a pandas DataFrame (tables)
    images: dict[str, bytes] = field(default_factory=dict)
    frames: dict[str, Any] = field(default_factory=dict)
    page_seconds: list[float] = field(default_factory=list)
    scanned_pages: list[int] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)

    @property
    def parse_seconds(self) -> float:
        return sum(self.page_seconds)


@dataclass
class Hit:
    element: Element
    score: float


@dataclass
class Answer:
    question: str
    text: str
    value: str = ""
    source_ids: list[str] = field(default_factory=list)
    hits: list[Hit] = field(default_factory=list)
    insufficient: bool = False
    answerer: str = ""
    mode: str = "multimodal"
    usage: Usage = field(default_factory=Usage)
    cost_usd: float | None = None
    seconds: float = 0.0
    warnings: list[str] = field(default_factory=list)

    @property
    def sources(self) -> list[Element]:
        by_id = {hit.element.element_id: hit.element for hit in self.hits}
        return [by_id[i] for i in self.source_ids if i in by_id]
