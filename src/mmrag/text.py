"""Small text helpers shared by retrieval, the offline answerer and the evaluation."""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    """a an and are as at be by did do does for from had has have how in is it its many much of on
    or per that the their there this to was were what when where which who will with according
    show shown give tell me value number amount report document""".split()
)

_TOKEN = re.compile(r"[a-z0-9]+")
# A number that is not glued to a word: matches 1,412 / 3.28 / -4.5, skips the 2025 in "FY2025".
_NUMBER = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")


def tokenize(text: str, keep_stopwords: bool = False) -> list[str]:
    """Lowercase alphanumeric tokens. "FY2025" also yields "2025" so a year matches its column."""
    tokens: list[str] = []
    for token in _TOKEN.findall(text.lower()):
        if not keep_stopwords and token in STOPWORDS:
            continue
        tokens.append(token)
        if token.isalnum() and not token.isdigit() and not token.isalpha():
            tokens.extend(part for part in re.findall(r"\d+|[a-z]+", token) if len(part) > 1)
    return tokens


def numbers_in(text: str) -> list[float]:
    """Every standalone number in ``text``, thousands separators removed."""
    found: list[float] = []
    for match in _NUMBER.findall(text.replace("−", "-")):
        try:
            found.append(float(match.replace(",", "")))
        except ValueError:
            continue
    return found


def parse_number(text: str) -> float | None:
    numbers = numbers_in(text)
    return numbers[0] if numbers else None


def is_numeric_cell(text: str) -> bool:
    """True for cells such as "1,412", "15.8%", "(42)", "USD 3.28" and "-"."""
    stripped = re.sub(r"[\s$€£%(),+\-–—]|usd|eur", "", text.lower())
    return bool(stripped) and stripped.replace(".", "", 1).isdigit()


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "doc"
