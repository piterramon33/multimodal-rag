"""Shared fixtures. Everything here runs offline: no model download, no API call."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from mmrag import samples
from mmrag.answer import OfflineAnswerer
from mmrag.describe import OfflineDescriber
from mmrag.embed import HashingEmbedder
from mmrag.ocr import OcrBox
from mmrag.pipeline import Pipeline


class FakeBoxOcr:
    """Stands in for a real OCR engine on the scanned capex page: one box per printed line,
    two boxes per table row, at roughly the pixel positions a 200 dpi render would give."""

    name = "fake-ocr"

    def read(self, png: bytes) -> list[OcrBox]:
        boxes = [
            OcrBox(155, 150, 700, 190, "Capital expenditure"),
            OcrBox(155, 235, 1450, 262, "Capital expenditure was directed mainly at production capacity for the Energy"),
            OcrBox(155, 270, 1380, 297, "Systems segment. The table was filed on paper and is reproduced here as scanned."),
            OcrBox(155, 335, 1150, 362, "Table 4: Capital expenditure by category, FY2025 (USD millions)"),
        ]
        y = 385
        rows = [("Category", "FY2025")] + [(name, samples._fmt(value)) for name, value in samples.CAPEX.items()]
        for label, value in rows:
            boxes.append(OcrBox(170, y, 170 + 15 * len(label), y + 28, label))
            boxes.append(OcrBox(1040 - 16 * len(value), y, 1040, y + 28, value))
            y += 55
        return boxes


class FakeAnthropic:
    """Records requests and replies with canned text, shaped like the SDK's Message."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.requests: list[dict] = []
        self.messages = SimpleNamespace(create=self._create)
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **params):
        self.requests.append(params)
        return SimpleNamespace(
            content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=self.reply)],
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=2000, output_tokens=100),
        )


@pytest.fixture(scope="session")
def corpus(tmp_path_factory):
    folder = tmp_path_factory.mktemp("samples")
    truth = samples.build_samples(folder)
    return folder, truth


@pytest.fixture(scope="session")
def pipeline(corpus, tmp_path_factory):
    folder, truth = corpus
    ocr = FakeBoxOcr()
    built = Pipeline(
        index_dir=tmp_path_factory.mktemp("index"),
        embedder=HashingEmbedder(),
        describer=OfflineDescriber(),
        answerer=OfflineAnswerer(),
        ocr=ocr,
    )
    built.reports = {name: built.ingest(folder / name) for name in truth["files"]}
    return built


@pytest.fixture
def fake_anthropic():
    def make(payload) -> FakeAnthropic:
        return FakeAnthropic(payload if isinstance(payload, str) else json.dumps(payload))

    return make
