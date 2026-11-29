"""Rebuild rows and columns from positioned text.

Used twice: for borderless tables on digital pages (words from the PDF text layer) and for
tables on scanned pages (boxes from OCR). Both arrive as text fragments with coordinates
and no rulings, so the structure has to come from whitespace: fragments on one baseline
form a row, and x-ranges that stay occupied down consecutive rows form the columns.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median


@dataclass
class Cell:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def height(self) -> float:
        return self.y1 - self.y0


def group_lines(cells: list[Cell]) -> list[list[Cell]]:
    """Group fragments into lines, top to bottom, each line left to right."""
    lines: list[list[Cell]] = []
    for cell in sorted(cells, key=lambda c: (c.cy, c.x0)):
        if lines:
            current = lines[-1]
            centre = sum(c.cy for c in current) / len(current)
            height = min(cell.height, median(c.height for c in current))
            if abs(cell.cy - centre) <= 0.5 * height:
                current.append(cell)
                continue
        lines.append([cell])
    return [sorted(line, key=lambda c: c.x0) for line in lines]


def merge_segments(line: list[Cell], gap_factor: float = 0.9) -> list[Cell]:
    """Join neighbouring fragments separated by less than a column gap into one cell.

    Words of one cell sit a space apart; cells of different columns sit further apart than
    the text is tall.
    """
    if not line:
        return []
    gap = gap_factor * median(c.height for c in line)
    merged = [Cell(**vars(line[0]))]
    for cell in line[1:]:
        last = merged[-1]
        if cell.x0 - last.x1 < gap:
            last.text = f"{last.text} {cell.text}"
            last.x1, last.y0, last.y1 = max(last.x1, cell.x1), min(last.y0, cell.y0), max(last.y1, cell.y1)
        else:
            merged.append(Cell(**vars(cell)))
    return merged


def table_runs(lines: list[list[Cell]], min_rows: int = 3, min_cells: int = 2) -> list[tuple[int, int]]:
    """Index ranges [start, end) of consecutive multi-cell lines with even vertical spacing."""
    if not lines:
        return []
    heights = median(max(c.height for c in line) for line in lines)
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for i, line in enumerate(lines):
        tabular = len(line) >= min_cells
        if tabular and start is not None:
            previous = lines[i - 1]
            if min(c.y0 for c in line) - max(c.y1 for c in previous) > 2.5 * heights:
                if i - start >= min_rows:
                    runs.append((start, i))
                start = i
        elif tabular:
            start = i
        elif start is not None:
            if i - start >= min_rows:
                runs.append((start, i))
            start = None
    if start is not None and len(lines) - start >= min_rows:
        runs.append((start, len(lines)))
    return runs


def run_to_rows(lines: list[list[Cell]]) -> tuple[list[list[str]], tuple[float, float, float, float]]:
    """Turn a run of lines into rows of equal width, plus the run's bounding box.

    Columns are the maximal x-ranges covered by overlapping cells. A cell is placed in the
    column it overlaps most, so a missing cell leaves a blank instead of shifting the row.
    """
    cells = [cell for line in lines for cell in line]
    bands: list[list[float]] = []
    for cell in sorted(cells, key=lambda c: c.x0):
        if bands and cell.x0 <= bands[-1][1]:
            bands[-1][1] = max(bands[-1][1], cell.x1)
        else:
            bands.append([cell.x0, cell.x1])

    rows: list[list[str]] = []
    for line in lines:
        row = [""] * len(bands)
        for cell in line:
            overlaps = [min(cell.x1, hi) - max(cell.x0, lo) for lo, hi in bands]
            column = max(range(len(bands)), key=overlaps.__getitem__)
            row[column] = f"{row[column]} {cell.text}".strip()
        rows.append(row)
    bbox = (
        min(c.x0 for c in cells),
        min(c.y0 for c in cells),
        max(c.x1 for c in cells),
        max(c.y1 for c in cells),
    )
    return rows, bbox
