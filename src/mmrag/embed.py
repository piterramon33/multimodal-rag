"""Text embedders. Everything that is searched is text: passages, table summaries and
figure descriptions all go through the same embedder into the same vector space."""

from __future__ import annotations

import math
import os
import zlib
from collections.abc import Sequence
from typing import Protocol

from .text import tokenize


class Embedder(Protocol):
    name: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class MiniLMEmbedder:
    """all-MiniLM-L6-v2 on ONNX Runtime, as shipped with Chroma.

    Runs locally. The model (about 80 MB) is downloaded once on first use.
    """

    name = "all-MiniLM-L6-v2"

    def __init__(self) -> None:
        from chromadb.utils import embedding_functions

        self._fn = embedding_functions.DefaultEmbeddingFunction()
        self._fn(["warm up"])  # fail here, not mid-ingest, if the model cannot be fetched

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [[float(x) for x in vector] for vector in self._fn(list(texts))]


class HashingEmbedder:
    """Deterministic bag-of-words embedder with no model and no download.

    Words and character trigrams are hashed into a fixed number of buckets. It captures
    shared vocabulary, not meaning, so it is a fallback for offline use and for tests.
    """

    def __init__(self, dimensions: int = 512) -> None:
        self.dimensions = dimensions
        self.name = f"hashing-{dimensions}"

    def _features(self, text: str) -> list[str]:
        tokens = tokenize(text)
        grams = [f"#{t[i:i + 3]}" for t in tokens if len(t) > 3 for i in range(len(t) - 2)]
        return tokens + grams

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vector = [0.0] * self.dimensions
            for feature in self._features(text):
                digest = zlib.crc32(feature.encode("utf-8"))
                sign = 1.0 if digest & 1 else -1.0
                vector[(digest >> 1) % self.dimensions] += sign * (0.5 if feature[0] == "#" else 1.0)
            norm = math.sqrt(sum(v * v for v in vector)) or 1.0
            vectors.append([v / norm for v in vector])
        return vectors


def get_embedder(name: str | None = None) -> Embedder:
    name = (name or os.environ.get("MMRAG_EMBEDDER", "auto")).lower()
    if name == "hashing":
        return HashingEmbedder()
    if name == "minilm":
        return MiniLMEmbedder()
    try:
        return MiniLMEmbedder()
    except Exception:  # no network for the one-time download, or onnxruntime missing
        return HashingEmbedder()
