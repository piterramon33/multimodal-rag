"""Parse each PDF page into text passages, whole tables and figures.

A page is never flattened into one text blob. For a digital page:

1. ruled tables come from PyMuPDF's ``find_tables`` (grid lines);
2. figures are raster images plus clusters of vector drawings (charts drawn as paths have
   no image object, so ``get_images`` alone misses them);
3. borderless tables are rebuilt from word positions (``layout``);
4. whatever text is left, minus anything inside a table or figure, becomes passages.

A scanned page has no text layer. It is rendered and sent through OCR, and the same layout
logic rebuilds its tables. With no OCR engine the page is kept as a single image so a vision
model can still read it at question time.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

import pymupdf

from . import layout, tables
from .models import FIGURE, TABLE, TEXT, Element, ParsedDocument
from .ocr import split_markdown
from .text import is_numeric_cell, slugify

# "Table 3", "Figure 2", and appendix numbering such as "Table A-2" or "Table B4".
CAPTION = re.compile(r"^\s*(table|figure|fig\.?|chart|exhibit|graph)\s*(?:[A-Z]-?)?\d+", re.IGNORECASE)
# A label with no title of its own ("Table A-2."), whose title is the block below it.
BARE_CAPTION = re.compile(CAPTION.pattern + r"[a-z]?[.:]?\s*$", re.IGNORECASE)
Box = tuple[float, float, float, float]


def _area(box: Box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _overlap(a: Box, b: Box) -> float:
    return _area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def _inside(inner: Box, outer: Box, share: float = 0.5) -> bool:
    """True when at least ``share`` of ``inner`` lies within ``outer``."""
    area = _area(inner)
    return area > 0 and _overlap(inner, outer) / area >= share


def _union(boxes: list[Box]) -> Box:
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


class _Builder:
    """Accumulates the elements of one document and names them."""

    def __init__(self, parsed: ParsedDocument, max_table_chars: int, text_chunk_chars: int, dpi: int) -> None:
        self.parsed = parsed
        self.max_table_chars = max_table_chars
        self.text_chunk_chars = text_chunk_chars
        self.dpi = dpi
        self._counts: dict[tuple[int, str], int] = {}
        # Last group of each table header seen, with its page, so the next page of the same
        # table can name the group its first rows continue (tables.label_groups).
        self._groups: dict[tuple[str, ...], tuple[int, str]] = {}

    def _next_id(self, page: int, kind: str) -> str:
        self._counts[(page, kind)] = self._counts.get((page, kind), 0) + 1
        return f"{self.parsed.doc_id}-p{page:03d}-{kind}{self._counts[(page, kind)]}"

    def _element(self, element_id: str, page: int, kind: str, bbox: Box, content: str, **extra: Any) -> Element:
        element = Element(
            element_id=element_id,
            doc_id=self.parsed.doc_id,
            source=self.parsed.source,
            page=page,
            kind=kind,
            bbox=tuple(round(v, 1) for v in bbox),  # type: ignore[arg-type]
            content=content,
            **extra,
        )
        self.parsed.elements.append(element)
        return element

    def add_text(self, page: int, bbox: Box, text: str, from_ocr: bool = False) -> None:
        self._element(self._next_id(page, TEXT), page, TEXT, bbox, text, summary=text, from_ocr=from_ocr)

    def add_table(
        self,
        page: int,
        bbox: Box,
        rows: list[list[str]],
        caption: str = "",
        from_ocr: bool = False,
        image: bytes | None = None,
    ) -> None:
        """One element per table. An oversized table is split between rows, header repeated."""
        frame = tables.to_frame(rows)
        header = tuple(str(c) for c in frame.columns)
        last_page, carry = self._groups.get(header, (-1, ""))
        frame, last_group = tables.label_groups(frame, carry if last_page == page - 1 else "")
        if last_group:
            self._groups[header] = (page, last_group)
        parts = tables.split_rows(frame, self.max_table_chars)
        base = self._next_id(page, TABLE)
        for number, part in enumerate(parts, start=1):
            element_id = base if len(parts) == 1 else f"{base}-part{number}"
            markdown = tables.to_markdown(part)
            element = self._element(
                element_id,
                page,
                TABLE,
                bbox,
                f"{caption}\n\n{markdown}" if caption else markdown,
                caption=caption,
                summary=tables.summarize(part, caption),
                from_ocr=from_ocr,
                part=number,
                parts=len(parts),
            )
            self.parsed.frames[element.element_id] = part
            if image:
                self.parsed.images[element.element_id] = image

    def add_figure(self, page: int, bbox: Box, png: bytes, caption: str = "", text: str = "") -> None:
        content = "\n".join(part for part in (caption, text) if part)
        element = self._element(self._next_id(page, FIGURE), page, FIGURE, bbox, content, caption=caption)
        self.parsed.images[element.element_id] = png

    def add_passages(self, page: int, blocks: list[tuple[Box, str]], from_ocr: bool = False) -> None:
        """Pack consecutive text blocks into passages, breaking only between blocks."""
        current: list[tuple[Box, str]] = []
        size = 0
        for box, text in blocks:
            if current and size + len(text) > self.text_chunk_chars:
                self.add_text(page, _union([b for b, _ in current]), "\n".join(t for _, t in current), from_ocr)
                current, size = [], 0
            current.append((box, text))
            size += len(text)
        if current:
            self.add_text(page, _union([b for b, _ in current]), "\n".join(t for _, t in current), from_ocr)


def _is_scanned(page: pymupdf.Page) -> bool:
    """A page with almost no text layer that is mostly covered by one image."""
    if len(page.get_text("words")) >= 15:
        return False
    page_box = tuple(page.rect)
    cover = max((_overlap(tuple(info["bbox"]), page_box) for info in page.get_image_info()), default=0.0)
    return cover / _area(page_box) > 0.5


def _take_caption(blocks: list[tuple[Box, str]], used: set[int], box: Box, prefer: str, reach: float = 48) -> str:
    """Claim the nearest caption-like block just above or below ``box``."""
    best: tuple[float, int] | None = None
    for index, (block, text) in enumerate(blocks):
        if index in used or not CAPTION.match(text) or len(text) > 240:
            continue
        if min(block[2], box[2]) - max(block[0], box[0]) <= 0:
            continue
        above, below = box[1] - block[3], block[1] - box[3]
        if -4 <= above <= reach:
            distance = above + (0 if prefer == "above" else 6)
        elif -4 <= below <= reach:
            distance = below + (0 if prefer == "below" else 6)
        else:
            continue
        if best is None or distance < best[0]:
            best = (distance, index)
    if best is None:
        return ""
    used.add(best[1])
    caption = " ".join(blocks[best[1]][1].split())
    if BARE_CAPTION.match(caption):
        # A bare label ("Table A-2.") whose title is the next block down: take the title too.
        label_box = blocks[best[1]][0]
        for index, (block, text) in enumerate(blocks):
            gap = block[1] - label_box[3]
            if (index not in used and -2 <= gap <= 14 and len(text) <= 240 and not CAPTION.match(text)
                    and min(block[2], label_box[2]) - max(block[0], label_box[0]) > 0):
                used.add(index)
                caption = f"{caption} {' '.join(text.split())}"
                break
    return caption


_LEADER = re.compile(r"(?:\s*\.){2,}\s*$")  # dot leaders after a row label: "All households . . . ."


_SUPERSCRIPT = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def _table_words(page: pymupdf.Page, clip: Box) -> list[layout.Cell]:
    """Words inside ``clip``, with footnote markers taken off numbers.

    Superscript footnote markers are set smaller than the body and touch the word they mark,
    so plain word extraction turns "2024" with footnote 2 into "20242". A character set well
    below the size of the word it touches is not part of that word: after a digit it is
    dropped (a footnote marker on a number), after a letter a digit becomes a superscript
    ("m" + small "2" is "m²"; "alone" + marker "3" is "alone³", which still tokenizes as
    "alone"). Only touching characters are compared, so a whole column set in smaller type
    is kept.
    """
    # Tables come back in the page's visual (rotated) coordinates, text in unrotated ones: on a
    # landscape table printed on a rotated page every character would otherwise be its own line.
    rotated = page.rotation % 360 != 0
    region = pymupdf.Rect(clip) * page.derotation_matrix if rotated else pymupdf.Rect(clip)
    chars: list[tuple[Box, str, float]] = []
    for block in page.get_text("rawdict", clip=region)["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                for ch in span["chars"]:
                    box = pymupdf.Rect(ch["bbox"])
                    if rotated:
                        box = box * page.rotation_matrix
                    chars.append((tuple(box), ch["c"], span["size"]))
    # Words of one size each, in content-stream order (a marker may be drawn anywhere in it).
    words: list[tuple[layout.Cell, float]] = []
    current: layout.Cell | None = None
    current_size = 0.0
    for box, char, size in chars:
        if not char.strip():
            current = None
            continue
        if (
            current is not None
            and 0.8 * current_size <= size <= current_size / 0.8
            and abs(box[1] - current.y0) < 2
            and box[0] - current.x1 < 0.3 * (box[3] - box[1])
        ):
            current.text += char
            current.x1, current.y1 = max(current.x1, box[2]), max(current.y1, box[3])
            continue
        current, current_size = layout.Cell(box[0], box[1], box[2], box[3], char), size
        words.append((current, size))

    # A small word touching the right edge of a larger one is a marker on that word.
    kept: list[layout.Cell] = []
    for word, size in words:
        anchor = next(
            (
                other
                for other, other_size in words
                if size < 0.8 * other_size
                and -0.5 <= word.x0 - other.x1 < 0.3 * (other.y1 - other.y0)
                and word.y0 < other.y1
                and word.y1 > other.y0
            ),
            None,
        )
        if anchor is None:
            kept.append(word)
        elif word.text.isdigit() and anchor.text[-1:].isalpha():
            anchor.text += word.text.translate(_SUPERSCRIPT)
    return kept


def _numeric_column(cell: Any) -> bool:
    """A stacked cell that is a column of values: most of its printed lines are numbers."""
    lines = [line.strip() for line in str(cell or "").splitlines() if line.strip()]
    return len(lines) >= 3 and sum(is_numeric_cell(line) for line in lines) >= 0.8 * len(lines)


def _unpack_rows(page: pymupdf.Page, table: Any, raw: list[list[Any]]) -> list[list[Any]]:
    """Split rows that hold many table rows at once.

    Tables ruled only by column lines (no line between data rows, as in many statistical
    reports) come out of ``find_tables`` with the whole body in one row, every cell a column
    of values separated by newlines. Such a row is rebuilt from word positions: one output
    row per printed line, each word placed in the column whose ruling contains it. A row
    counts as packed only when at least two of its cells are columns of numbers, so a ruled
    row whose cells merely wrap onto several lines of text stays one row.
    """
    out: list[list[Any]] = []
    for index, row in enumerate(raw):
        stacked = sum(1 for cell in row if _numeric_column(cell))
        cells = table.rows[index].cells if index < len(table.rows) else []
        spans = [(c[0], c[2]) for c in cells if c is not None]
        if stacked < 2 or len(spans) != len(row):
            out.append(row)
            continue
        lines = layout.group_lines(_table_words(page, tuple(table.rows[index].bbox)))
        for line in lines:
            rebuilt = [""] * len(spans)
            for word in line:
                centre = (word.x0 + word.x1) / 2
                column = min(
                    range(len(spans)),
                    key=lambda i: 0 if spans[i][0] <= centre <= spans[i][1]
                    else min(abs(centre - spans[i][0]), abs(centre - spans[i][1])),
                )
                rebuilt[column] = f"{rebuilt[column]} {word.text}".strip()
            rebuilt = [_LEADER.sub("", cell).strip() for cell in rebuilt]
            if any(rebuilt):
                out.append(rebuilt)
    return out


def table_rows(page: pymupdf.Page, table: Any) -> list[list[str]]:
    """Clean rows of one detected table: packed rows rebuilt, spanning headers merged."""
    return tables.merge_header_rows(tables.clean_rows(_unpack_rows(page, table, table.extract())))


def _ruled_tables(page: pymupdf.Page) -> list[tuple[Box, list[list[str]]]]:
    found: list[tuple[Box, list[list[str]]]] = []
    for table in page.find_tables().tables:
        rows = table_rows(page, table)
        if len(rows) >= 2 and len(rows[0]) >= 2:
            found.append((tuple(table.bbox), rows))
    return found


def _figure_boxes(page: pymupdf.Page, table_boxes: list[Box]) -> list[Box]:
    """Raster images and vector-drawing clusters big enough to be a figure."""
    page_box = tuple(page.rect)
    candidates: list[Box] = []
    for info in page.get_image_info():
        box = tuple(pymupdf.Rect(_visual(page, info["bbox"])) & page.rect)
        if box[2] - box[0] >= 60 and box[3] - box[1] >= 60:
            candidates.append(box)
    try:
        clusters = page.cluster_drawings()
    except Exception:  # malformed vector content should not sink the page
        clusters = []
    for rect in clusters:
        box = tuple(pymupdf.Rect(_visual(page, rect)) & page.rect)
        if box[2] - box[0] < 80 or box[3] - box[1] < 60:
            continue  # rules, underlines, bullets
        if any(_inside(box, table, 0.5) or _inside(table, box, 0.8) for table in table_boxes):
            continue  # the grid of a ruled table
        candidates.append(box)

    merged: list[Box] = []
    for box in sorted(candidates, key=_area, reverse=True):
        if _area(box) > 0.9 * _area(page_box):
            continue  # page background
        if any(_inside(box, kept, 0.6) for kept in merged):
            continue
        merged.append(box)
    return sorted(merged, key=lambda b: (b[1], b[0]))


def _borderless_tables(words: list[tuple], taken: list[Box]) -> list[tuple[Box, list[list[str]]]]:
    """Tables with no rulings, rebuilt from the positions of words outside ``taken``."""
    cells = [
        layout.Cell(w[0], w[1], w[2], w[3], w[4])
        for w in words
        if not any(_inside(tuple(w[:4]), box, 0.5) for box in taken)
    ]
    lines = [layout.merge_segments(line) for line in layout.group_lines(cells)]
    found: list[tuple[Box, list[list[str]]]] = []
    for start, end in layout.table_runs(lines):
        rows, bbox = layout.run_to_rows(lines[start:end])
        rows = tables.clean_rows(rows)
        if tables.looks_tabular(rows):
            found.append((bbox, rows))
    return found


def _visual(page: pymupdf.Page, box: Any) -> Box:
    """A box from text, image or drawing extraction in the page's visual coordinates.

    PyMuPDF reports those in the unrotated page, while ``page.rect``, ``find_tables`` and
    rendering use the page as displayed. On a rotated page the two never overlap, so a table's
    own text would also come back as passages, read in the wrong order.
    """
    rect = pymupdf.Rect(box)
    return tuple(rect * page.rotation_matrix if page.rotation % 360 else rect)


def _page_blocks(page: pymupdf.Page) -> list[tuple[Box, str]]:
    blocks = [
        (_visual(page, b[:4]), tables.join_soft_hyphens(b[4]).strip())
        for b in page.get_text("blocks", sort=True)
        if b[6] == 0 and b[4].strip()
    ]
    if page.rotation % 360:
        blocks.sort(key=lambda item: (round(item[0][1]), item[0][0]))
    return blocks


def _page_words(page: pymupdf.Page) -> list[tuple]:
    return [(*_visual(page, w[:4]), *w[4:]) for w in page.get_text("words")]


def _parse_digital(builder: _Builder, page: pymupdf.Page, number: int) -> None:
    blocks = _page_blocks(page)
    found = _ruled_tables(page)
    figures = _figure_boxes(page, [box for box, _ in found])
    found += _borderless_tables(_page_words(page), [box for box, _ in found] + figures)

    used: set[int] = set()
    for box, rows in sorted(found, key=lambda item: item[0][1]):
        builder.add_table(number, box, rows, _take_caption(blocks, used, box, "above"))
    for box in figures:
        caption = _take_caption(blocks, used, box, "below")
        clip = pymupdf.Rect(box) + (-4, -4, 4, 4)
        png = page.get_pixmap(clip=clip & page.rect, dpi=builder.dpi).tobytes("png")
        region = pymupdf.Rect(box) * page.derotation_matrix if page.rotation % 360 else pymupdf.Rect(box)
        printed = " ".join(page.get_text("text", clip=region).split())
        builder.add_figure(number, box, png, caption, printed)

    occupied = [box for box, _ in found] + figures
    passages = [
        (box, text)
        for index, (box, text) in enumerate(blocks)
        if index not in used and not any(_inside(box, taken, 0.5) for taken in occupied)
    ]
    builder.add_passages(number, passages)


def _parse_scanned(builder: _Builder, page: pymupdf.Page, number: int, ocr: Any | None, ocr_dpi: int) -> None:
    page_box: Box = tuple(page.rect)
    png = page.get_pixmap(dpi=ocr_dpi).tobytes("png")
    if ocr is None:
        builder.parsed.warnings.append(
            f"Page {number} is scanned and no OCR engine is available; kept as an image only."
        )
        builder.add_figure(number, page_box, png, "Scanned page (not transcribed)")
        return

    if hasattr(ocr, "transcribe"):
        caption = ""
        for kind, payload in split_markdown(ocr.transcribe(png)):
            if kind == "table":
                rows = tables.clean_rows(payload)
                if len(rows) >= 2:
                    builder.add_table(number, page_box, rows, caption, from_ocr=True, image=png)
                caption = ""
            else:
                last_line = payload.strip().splitlines()[-1].lstrip("#* ").rstrip("* ")
                caption = last_line if CAPTION.match(last_line) else ""
                builder.add_passages(number, [(page_box, payload)], from_ocr=True)
        return

    scale = 72 / ocr_dpi
    cells = [
        layout.Cell(b.x0 * scale, b.y0 * scale, b.x1 * scale, b.y1 * scale, b.text)
        for b in ocr.read(png)
        if b.confidence >= 0.5
    ]
    lines = [layout.merge_segments(line, gap_factor=1.0) for line in layout.group_lines(cells)]
    in_table: set[int] = set()
    captions: set[int] = set()
    for start, end in layout.table_runs(lines):
        rows, bbox = layout.run_to_rows(lines[start:end])
        rows = tables.clean_rows(rows)
        if not tables.looks_tabular(rows, min_cols=2):
            continue
        caption = ""
        if start > 0 and len(lines[start - 1]) == 1 and CAPTION.match(lines[start - 1][0].text):
            caption = lines[start - 1][0].text
            captions.add(start - 1)
        clip = pymupdf.Rect(bbox) + (-10, -10, 10, 10)
        crop = page.get_pixmap(clip=clip & page.rect, dpi=builder.dpi).tobytes("png")
        builder.add_table(number, bbox, rows, caption, from_ocr=True, image=crop)
        in_table.update(range(start, end))

    passages: list[tuple[Box, str]] = []
    for index, line in enumerate(lines):
        if index in in_table or index in captions:
            continue
        box = _union([(c.x0, c.y0, c.x1, c.y1) for c in line])
        passages.append((box, "  ".join(c.text for c in line)))
    # OCR returns one box per printed line; join them so a paragraph is one passage.
    if passages:
        builder.add_passages(number, [(_union([b for b, _ in passages]), " ".join(t for _, t in passages))], True)


def parse_pdf(
    path: str | Path,
    ocr: Any | None = None,
    dpi: int = 150,
    ocr_dpi: int = 200,
    max_table_chars: int = 6000,
    text_chunk_chars: int = 1200,
) -> ParsedDocument:
    """Parse a PDF into elements. ``ocr`` is used only for pages without a text layer."""
    path = Path(path)
    with pymupdf.open(path) as doc:
        parsed = ParsedDocument(doc_id=slugify(path.stem), source=path.name, pages=doc.page_count)
        builder = _Builder(parsed, max_table_chars, text_chunk_chars, dpi)
        for index, page in enumerate(doc):
            started = time.perf_counter()
            if _is_scanned(page):
                parsed.scanned_pages.append(index + 1)
                _parse_scanned(builder, page, index + 1, ocr, ocr_dpi)
            else:
                _parse_digital(builder, page, index + 1)
            parsed.page_seconds.append(time.perf_counter() - started)
    usage = getattr(ocr, "usage", None)
    if usage is not None:
        parsed.usage.add(usage)
    return parsed


def page_text_blob(path: str | Path) -> list[str]:
    """Plain ``get_text()`` per page: what a text-only pipeline sees. Used by the baseline."""
    with pymupdf.open(path) as doc:
        return [page.get_text() for page in doc]


def render_page(path: str | Path, page: int, highlight: Box | None = None, dpi: int = 110) -> bytes:
    """Render a page (1-based) as PNG, outlining ``highlight`` so a reader can find the source."""
    with pymupdf.open(path) as doc:
        target = doc[page - 1]
        if highlight is not None and _area(highlight) < 0.95 * _area(tuple(target.rect)):
            rect = pymupdf.Rect(highlight) + (-3, -3, 3, 3)
            target.draw_rect(rect, color=(0.85, 0.2, 0.1), width=1.6)
        return target.get_pixmap(dpi=dpi).tobytes("png")
