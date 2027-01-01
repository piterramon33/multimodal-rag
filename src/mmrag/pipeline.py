"""Ingest PDFs and answer questions, in multimodal mode or as a plain text-only baseline."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .answer import Answerer, Evidence, OfflineAnswerer, get_answerer
from .describe import Describer, OfflineDescriber, get_describer
from .embed import Embedder, HashingEmbedder, get_embedder
from .llm import LLMError, cost_usd
from .models import FIGURE, TABLE, TEXT, Answer, Element, Hit, Usage
from .ocr import get_ocr
from .parse import page_text_blob, parse_pdf
from .store import BASELINE, ELEMENTS, Index
from .tables import join_soft_hyphens
from .text import slugify

MULTIMODAL, TEXT_ONLY = "multimodal", "text_only"


@dataclass
class IngestReport:
    doc_id: str
    source: str
    pages: int
    texts: int
    tables: int
    figures: int
    scanned_pages: list[int]
    parse_seconds: float
    describe_seconds: float
    index_seconds: float
    baseline_seconds: float
    describer: str
    ocr: str
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = 0.0
    fallback_descriptions: int = 0  # figures the configured describer failed on
    warnings: list[str] = field(default_factory=list)

    @property
    def parse_seconds_per_page(self) -> float:
        return self.parse_seconds / max(self.pages, 1)

    @property
    def cost_per_page(self) -> float | None:
        return None if self.cost_usd is None else self.cost_usd / max(self.pages, 1)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "parse_seconds_per_page": self.parse_seconds_per_page,
                "cost_per_page": self.cost_per_page}


def baseline_chunks(pdf_path: str | Path, size: int = 900, overlap: int = 150) -> list[Element]:
    """Plain text-only RAG chunks: each page's text blob cut into fixed-size windows.

    No table or figure awareness, no OCR. A window boundary can fall in the middle of a
    table row, and a scanned page contributes nothing. This is the comparison point.
    """
    path = Path(pdf_path)
    doc_id = slugify(path.stem)
    chunks: list[Element] = []
    for page, text in enumerate(page_text_blob(path), start=1):
        text = join_soft_hyphens(text).strip()
        start, number = 0, 1
        while start < len(text):
            piece = text[start : start + size].strip()
            if piece:
                chunks.append(Element(
                    element_id=f"{doc_id}-p{page:03d}-chunk{number}", doc_id=doc_id, source=path.name,
                    page=page, kind=TEXT, bbox=(0.0, 0.0, 0.0, 0.0), content=piece, summary=piece,
                ))
                number += 1
            start += size - overlap
    return chunks


def _embedder_for(root: Path) -> Embedder:
    """In ``auto`` mode, keep using the embedder an existing index was built with.

    ``auto`` picks MiniLM when its model can be downloaded and hashing otherwise, so without
    this an index built offline would stop opening the first time the download succeeds.
    """
    configured = os.environ.get("MMRAG_EMBEDDER", "auto").lower()
    meta = root / "index.json"
    if configured == "auto" and meta.exists():
        built_with = json.loads(meta.read_text(encoding="utf-8")).get("embedder", "")
        if built_with.startswith("hashing-"):
            return HashingEmbedder(int(built_with.split("-")[1]))
        if built_with:
            return get_embedder("minilm")
    return get_embedder(configured)


class Pipeline:
    def __init__(
        self,
        index_dir: str | Path | None = None,
        embedder: Embedder | None = None,
        describer: Describer | None = None,
        answerer: Answerer | None = None,
        ocr: Any | None = "auto",
    ) -> None:
        self.ocr = get_ocr() if ocr == "auto" else ocr
        self.describer = describer or get_describer(ocr=self.ocr)
        self.answerer = answerer or get_answerer()
        root = Path(index_dir or os.environ.get("MMRAG_INDEX", ".mmrag"))
        self.index = Index(root, embedder or _embedder_for(root))

    # ------------------------------------------------------------------ ingest
    def _describe_figures(self, parsed: Any, warnings: list[str]) -> int:
        """Describe every figure. Returns how many fell back to the offline description."""
        fallbacks = 0
        passages: dict[int, str] = {}
        for element in parsed.elements:
            if element.kind == TEXT:
                passages[element.page] = f"{passages.get(element.page, '')} {element.content}".strip()
        fallback = OfflineDescriber(self.ocr)
        for element in parsed.elements:
            if element.kind != FIGURE:
                continue
            png = parsed.images[element.element_id]
            context = passages.get(element.page, "")
            try:
                element.summary = self.describer.describe(png, element, context)
                element.described_by = self.describer.name
            except LLMError as exc:
                warnings.append(f"{element.element_id}: {exc} Used the offline description instead.")
                element.summary = fallback.describe(png, element, context)
                element.described_by = fallback.name
                fallbacks += 1
        return fallbacks

    def ingest(self, pdf_path: str | Path) -> IngestReport:
        pdf_path = Path(pdf_path)
        before = Usage(**vars(self.describer.usage))
        parsed = parse_pdf(pdf_path, ocr=self.ocr)
        warnings = list(parsed.warnings)

        started = time.perf_counter()
        fallback_descriptions = self._describe_figures(parsed, warnings)
        describe_seconds = time.perf_counter() - started

        usage = Usage(**vars(parsed.usage))
        usage.add(Usage(
            calls=self.describer.usage.calls - before.calls,
            input_tokens=self.describer.usage.input_tokens - before.input_tokens,
            output_tokens=self.describer.usage.output_tokens - before.output_tokens,
        ))
        model = getattr(getattr(self.describer, "llm", None), "model", None) or getattr(
            getattr(self.ocr, "llm", None), "model", None
        )
        cost = 0.0 if usage.calls == 0 else (cost_usd(usage, model) if model else None)

        kinds = [e.kind for e in parsed.elements]
        report = IngestReport(
            doc_id=parsed.doc_id, source=parsed.source, pages=parsed.pages,
            texts=kinds.count(TEXT), tables=kinds.count(TABLE), figures=kinds.count(FIGURE),
            scanned_pages=parsed.scanned_pages, parse_seconds=parsed.parse_seconds,
            describe_seconds=describe_seconds, index_seconds=0.0, baseline_seconds=0.0,
            describer=self.describer.name, ocr=getattr(self.ocr, "name", "none"),
            llm_calls=usage.calls, input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
            cost_usd=cost, fallback_descriptions=fallback_descriptions, warnings=warnings,
        )
        started = time.perf_counter()
        self.index.add_document(parsed, pdf_path)
        report.index_seconds = time.perf_counter() - started

        started = time.perf_counter()
        self.index.add_baseline(baseline_chunks(pdf_path))
        report.baseline_seconds = time.perf_counter() - started
        self.index.set_stats(parsed.doc_id, report.to_dict())
        return report

    # ------------------------------------------------------------------ ask
    def retrieve(self, question: str, k: int = 6, mode: str = MULTIMODAL) -> list[Hit]:
        collection = ELEMENTS if mode == MULTIMODAL else BASELINE
        return [Hit(element, score) for element, score in self.index.search(question, k, collection)]

    def ask(self, question: str, k: int = 6, mode: str = MULTIMODAL, fallback: bool = True) -> Answer:
        """Retrieve, then answer from the originals of what was retrieved.

        If the model call fails, the offline answerer steps in and the answer says so. Pass
        ``fallback=False`` to get the error instead; the evaluation does, so that a run can
        never report offline answers under a model's name.
        """
        started = time.perf_counter()
        hits = self.retrieve(question, k, mode)
        evidence = [
            Evidence(f"S{rank}", hit.element, self.index.load_frame(hit.element), self.index.load_image(hit.element))
            for rank, hit in enumerate(hits, start=1)
        ]
        try:
            answer = self.answerer.answer(question, evidence)
        except LLMError as exc:
            if not fallback:
                raise
            answer = OfflineAnswerer().answer(question, evidence)
            answer.warnings.insert(0, f"{exc} Answered with the offline fallback instead.")
        answer.hits, answer.mode = hits, mode
        answer.seconds = time.perf_counter() - started
        return answer
