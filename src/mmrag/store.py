"""The index: vectors in Chroma, originals on disk, and the link between them.

What is embedded is short text (a passage, a table summary, a figure description). What
answers the question is the original: the whole table as CSV/Markdown, or the figure image.
Each vector carries the element id that leads back to that original.

Layout under the index root::

    chroma/                 Chroma persistent store (collections: elements, baseline)
    docs/<file>.pdf         copy of each ingested PDF, for rendering source pages
    originals/<doc_id>/     <element_id>.csv, .md and .png
    elements.json           every element, with paths to its originals
    baseline.json           chunks of the text-only baseline
    index.json              embedder name and per-document statistics
"""

from __future__ import annotations

import json
import math
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import chromadb
import pandas as pd

from .embed import Embedder
from .models import TEXT, Element, ParsedDocument
from .text import tokenize

ELEMENTS, BASELINE = "elements", "baseline"

# How many of each ranking's top items always make the final list (see fuse_rankings).
PROTECT_LEXICAL, PROTECT_DENSE = 2, 1


def fuse_rankings(
    dense: list[str], lexical: list[str], k: int, c: int = 60
) -> tuple[list[str], dict[str, float]]:
    """Combine a dense and a lexical ranking into the top ``k``.

    Reciprocal-rank fusion alone ranks an item that is mediocre in both lists above one that is
    first in one list and absent from the other. On a statistical report the dense model often
    misses the table or sentence the lexical ranking puts first, and plain fusion pushed those
    answers out of the top six. So the lexical top two and the dense top one are kept first,
    and the remaining slots go by fusion score. Returns the ranked ids and every fused score.
    """
    fused: dict[str, float] = {}
    for ranking in (dense, lexical):
        for rank, item_id in enumerate(ranking):
            fused[item_id] = fused.get(item_id, 0.0) + 1.0 / (c + rank)
    by_score = sorted(fused, key=fused.__getitem__, reverse=True)
    ranked: list[str] = []
    for item_id in lexical[:PROTECT_LEXICAL] + dense[:PROTECT_DENSE] + by_score:
        if len(ranked) == k:
            break
        if item_id not in ranked:
            ranked.append(item_id)
    return ranked, fused


class IndexMismatch(RuntimeError):
    """The index was built with a different embedder than the one now configured."""


class Index:
    def __init__(self, root: str | Path, embedder: Embedder) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        meta = self._read("index.json", {})
        built_with = meta.get("embedder")
        if built_with and built_with != embedder.name:
            raise IndexMismatch(
                f"Index at {self.root} was built with embedder '{built_with}' but '{embedder.name}' "
                "is configured. Use the same embedder or rebuild the index."
            )
        self.documents: dict[str, dict[str, Any]] = meta.get("documents", {})
        self.elements: dict[str, Element] = {
            e["element_id"]: Element.from_dict(e) for e in self._read("elements.json", [])
        }
        self.chunks: dict[str, Element] = {
            e["element_id"]: Element.from_dict(e) for e in self._read("baseline.json", [])
        }
        self._client = chromadb.PersistentClient(path=str(self.root / "chroma"))
        self._collections = {
            name: self._client.get_or_create_collection(
                name, metadata={"hnsw:space": "cosine"}, embedding_function=None
            )
            for name in (ELEMENTS, BASELINE)
        }
        self._lexical_cache: dict[str, Any] = {}

    # ------------------------------------------------------------------ persistence
    def _read(self, name: str, default: Any) -> Any:
        path = self.root / name
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default

    def _write(self, name: str, data: Any) -> None:
        (self.root / name).write_text(json.dumps(data, indent=1), encoding="utf-8")

    def _save(self) -> None:
        self._write("index.json", {"embedder": self.embedder.name, "documents": self.documents})
        self._write("elements.json", [e.to_dict() for e in self.elements.values()])
        self._write("baseline.json", [e.to_dict() for e in self.chunks.values()])
        self._lexical_cache.clear()

    def _items(self, collection: str) -> dict[str, Element]:
        return self.elements if collection == ELEMENTS else self.chunks

    # ------------------------------------------------------------------ writing
    def remove_document(self, doc_id: str) -> None:
        for collection in (ELEMENTS, BASELINE):
            items = self._items(collection)
            stale = [i for i, e in items.items() if e.doc_id == doc_id]
            if stale:
                self._collections[collection].delete(ids=stale)
                for element_id in stale:
                    del items[element_id]
        shutil.rmtree(self.root / "originals" / doc_id, ignore_errors=True)
        self.documents.pop(doc_id, None)
        self._save()

    def _upsert(self, collection: str, elements: list[Element]) -> None:
        if not elements:
            return
        self._collections[collection].upsert(
            ids=[e.element_id for e in elements],
            embeddings=self.embedder.embed([e.summary or e.content for e in elements]),
            documents=[e.summary or e.content for e in elements],
            metadatas=[
                {"doc_id": e.doc_id, "source": e.source, "page": e.page, "kind": e.kind}
                for e in elements
            ],
        )
        self._items(collection).update({e.element_id: e for e in elements})

    def add_document(self, parsed: ParsedDocument, pdf_path: str | Path) -> None:
        """Store a parsed document: originals to disk, summaries to the vector store.

        The document is not listed in ``documents`` until ``set_stats``, which the pipeline
        calls last, so a run that stops halfway leaves it unlisted rather than half-indexed.
        """
        self.remove_document(parsed.doc_id)
        docs = self.root / "docs"
        docs.mkdir(exist_ok=True)
        if Path(pdf_path).resolve() != (docs / parsed.source).resolve():
            shutil.copyfile(pdf_path, docs / parsed.source)

        originals = self.root / "originals" / parsed.doc_id
        originals.mkdir(parents=True, exist_ok=True)
        for element in parsed.elements:
            frame = parsed.frames.get(element.element_id)
            if frame is not None:
                element.csv = f"originals/{parsed.doc_id}/{element.element_id}.csv"
                frame.to_csv(self.root / element.csv, index=False)
                (originals / f"{element.element_id}.md").write_text(element.content, encoding="utf-8")
            png = parsed.images.get(element.element_id)
            if png is not None:
                element.image = f"originals/{parsed.doc_id}/{element.element_id}.png"
                (self.root / element.image).write_bytes(png)
        self._upsert(ELEMENTS, parsed.elements)
        self._save()

    def add_baseline(self, chunks: list[Element]) -> None:
        self._upsert(BASELINE, chunks)
        self._save()

    def set_stats(self, doc_id: str, stats: dict[str, Any]) -> None:
        self.documents[doc_id] = stats
        self._save()

    # ------------------------------------------------------------------ reading
    def load_frame(self, element: Element) -> pd.DataFrame | None:
        if not element.csv:
            return None
        return pd.read_csv(self.root / element.csv, dtype=str, keep_default_na=False)

    def load_image(self, element: Element) -> bytes | None:
        return (self.root / element.image).read_bytes() if element.image else None

    def pdf_path(self, element: Element) -> Path:
        return self.root / "docs" / element.source

    # ------------------------------------------------------------------ search
    def _lexical(self, collection: str, question: str, limit: int) -> list[str]:
        """Rank items by IDF-weighted overlap with the question's terms.

        Dense vectors blur exact labels ("HX-250", "FY2024", "E07"); questions about a
        table cell are mostly made of such labels, so a lexical ranking is fused in.
        """
        if collection not in self._lexical_cache:
            bags = {
                i: Counter(tokenize(f"{e.summary}\n{e.content}"))
                for i, e in self._items(collection).items()
            }
            frequency = Counter(term for bag in bags.values() for term in bag)
            self._lexical_cache[collection] = (bags, frequency)
        bags, frequency = self._lexical_cache[collection]
        terms = set(tokenize(question))
        scores: dict[str, float] = {}
        for item_id, bag in bags.items():
            score = sum(
                math.log(1 + len(bags) / frequency[t]) * bag[t] / (bag[t] + 1.2) for t in terms if t in bag
            )
            if score > 0:
                scores[item_id] = score
        return sorted(scores, key=scores.__getitem__, reverse=True)[:limit]

    def search(self, question: str, k: int = 6, collection: str = ELEMENTS) -> list[tuple[Element, float]]:
        """Top-k items from the dense and lexical rankings, combined by ``fuse_rankings``."""
        items = self._items(collection)
        if not items:
            return []
        pool = min(len(items), max(4 * k, 20))
        result = self._collections[collection].query(
            query_embeddings=self.embedder.embed([question]), n_results=pool, include=["distances"]
        )
        dense = [i for i in result["ids"][0] if i in items]
        lexical = [i for i in self._lexical(collection, question, pool) if i in items]
        ranked, fused = fuse_rankings(dense, lexical, k)
        return [(items[i], round(fused[i], 4)) for i in ranked]

    def counts(self) -> dict[str, int]:
        kinds = Counter(e.kind for e in self.elements.values())
        return {"documents": len(self.documents), **{k: kinds.get(k, 0) for k in (TEXT, "table", "figure")}}
