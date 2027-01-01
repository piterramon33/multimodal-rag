"""Tables stay whole: cleaning, Markdown/CSV rendering, row-safe splitting, and summaries.

A table is the unit of retrieval. It is embedded through a short summary of its caption,
columns and row labels, and handed to the model in full. Only a table too large for one
passage is split, and then only between rows, with the header repeated on every part.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import pandas as pd

from .text import is_numeric_cell


_SOFT_HYPHEN = re.compile("\u00ad\\s*")


def join_soft_hyphens(text: str) -> str:
    """Rejoin words split at a soft hyphen: "thou\u00ad sands" -> "thousands".

    A soft hyphen marks where a typesetter may break a word, so it never belongs in the text;
    left in, it splits the word and a question using the word no longer matches it.
    """
    return _SOFT_HYPHEN.sub("", text)


def clean_rows(rows: Sequence[Sequence[object]]) -> list[list[str]]:
    """Normalise extracted cells and drop rows and columns that are entirely empty."""
    cleaned = [
        [" ".join(join_soft_hyphens(str(cell)).split()) if cell is not None else "" for cell in row]
        for row in rows
    ]
    cleaned = [row for row in cleaned if any(row)]
    if not cleaned:
        return []
    width = max(len(row) for row in cleaned)
    cleaned = [row + [""] * (width - len(row)) for row in cleaned]
    keep = [i for i in range(width) if any(row[i] for row in cleaned)]
    return [[row[i] for i in keep] for row in cleaned]


_YEAR = re.compile(r"(?:19|20)\d{2}")


def _header_line(cells: Sequence[str]) -> bool:
    """Cells that can continue a header: some text, or nothing but years.

    A row of plain values under the header, such as an unlabelled total, is data.
    """
    filled = [cell for cell in cells if cell]
    if not filled:
        return False
    return any(any(ch.isalpha() for ch in cell) for cell in filled) or all(
        _YEAR.fullmatch(cell) for cell in filled
    )


def merge_header_rows(rows: list[list[str]]) -> list[list[str]]:
    """Fold a header that spans several rows into one name per column.

    Statistical tables group columns under spanning headings::

        | Characteristic | 2024               |                    |
        |                | Median income      |                    |
        |                | Estimate           | Margin of error    |

    The header is the first row plus the rows after it whose first cell is empty. A blank
    cell under a spanning heading inherits the heading to its left, unless a row above starts
    a new group in that column. The result here is "2024 Median income Estimate" and
    "2024 Median income Margin of error".
    """
    if len(rows) < 3:
        return rows
    depth = 1
    while depth < len(rows) - 1 and not rows[depth][0] and _header_line(rows[depth][1:]):
        depth += 1
    if depth == 1:
        return rows
    header = rows[:depth]
    filled: list[list[str]] = []
    for level, row in enumerate(header):
        line: list[str] = []
        for column, cell in enumerate(row):
            starts_group = any(header[upper][column] for upper in range(level))
            line.append(cell or ("" if column == 0 or starts_group else line[column - 1]))
        filled.append(line)
    names: list[str] = []
    for column in range(len(header[0])):
        parts: list[str] = []
        for line in filled:
            if line[column] and line[column] not in parts:
                parts.append(line[column])
        names.append(" ".join(parts))
    return [names, *rows[depth:]]


def to_frame(rows: Sequence[Sequence[str]]) -> pd.DataFrame:
    """First row is the header. Blank or repeated header names are made unique."""
    header, body = list(rows[0]), [list(row) for row in rows[1:]]
    seen: dict[str, int] = {}
    names: list[str] = []
    for position, name in enumerate(header):
        name = name or f"col_{position + 1}"
        seen[name] = seen.get(name, 0) + 1
        names.append(name if seen[name] == 1 else f"{name}_{seen[name]}")
    return pd.DataFrame(body, columns=names, dtype=str)


def looks_tabular(rows: Sequence[Sequence[str]], min_rows: int = 3, min_cols: int = 3) -> bool:
    """Guard for whitespace-detected tables: aligned prose is not a table.

    A real data table is mostly filled and a fair share of its body cells are numbers.
    """
    if len(rows) < min_rows or len(rows[0]) < min_cols:
        return False
    body = [cell for row in rows[1:] for cell in row[1:]]
    if not body:
        return False
    filled = [cell for cell in body if cell]
    if len(filled) / len(body) < 0.6:
        return False
    return sum(is_numeric_cell(cell) for cell in filled) / len(filled) >= 0.35


def _escape(cell: str) -> str:
    return cell.replace("|", "\\|")


def to_markdown(frame: pd.DataFrame) -> str:
    lines = [
        "| " + " | ".join(_escape(str(c)) for c in frame.columns) + " |",
        "|" + "|".join(" --- " for _ in frame.columns) + "|",
    ]
    for row in frame.itertuples(index=False):
        lines.append("| " + " | ".join(_escape(str(cell)) for cell in row) + " |")
    return "\n".join(lines)


def split_rows(frame: pd.DataFrame, max_chars: int = 6000) -> list[pd.DataFrame]:
    """Split an oversized table between rows. Every part keeps the header; no row is cut."""
    if len(to_markdown(frame)) <= max_chars or len(frame) <= 1:
        return [frame]
    header_chars = len(to_markdown(frame.iloc[:0]))
    parts: list[pd.DataFrame] = []
    start, used = 0, header_chars
    for position in range(len(frame)):
        row_chars = len(to_markdown(frame.iloc[position : position + 1])) - header_chars
        if position > start and used + row_chars > max_chars:
            parts.append(frame.iloc[start:position].reset_index(drop=True))
            start, used = position, header_chars
        used += row_chars
    parts.append(frame.iloc[start:].reset_index(drop=True))
    return parts


def summarize(frame: pd.DataFrame, caption: str = "", max_labels: int = 40) -> str:
    """Deterministic retrieval summary: what the table is about and which rows/columns it has.

    Row and column labels are what a question about a cell mentions ("HX-250", "net income",
    "FY2025"), so they carry retrieval better than the numbers themselves.
    """
    columns = [str(c) for c in frame.columns]
    labels = [str(v) for v in frame.iloc[:, 0].tolist() if str(v)][:max_labels]
    parts = [caption.rstrip(".") + "." if caption else "Table."]
    parts.append(f"Columns: {', '.join(columns)}.")
    if labels:
        parts.append(f"Rows ({len(frame)}): {', '.join(labels)}.")
    return " ".join(parts)
