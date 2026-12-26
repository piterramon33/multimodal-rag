"""The parser must recover every table whole and find every figure in the synthetic corpus."""

import pytest

from mmrag import samples, tables
from mmrag.models import FIGURE, TABLE, TEXT
from mmrag.parse import parse_pdf, render_page

from conftest import FakeBoxOcr


@pytest.fixture(scope="module")
def report(corpus):
    folder, _ = corpus
    return parse_pdf(folder / samples.REPORT_FILE, ocr=FakeBoxOcr())


@pytest.fixture(scope="module")
def manual(corpus):
    folder, _ = corpus
    return parse_pdf(folder / samples.MANUAL_FILE)


def _tables(parsed, page):
    return [e for e in parsed.elements if e.kind == TABLE and e.page == page]


def _rows(parsed, element):
    frame = parsed.frames[element.element_id]
    return [list(frame.columns), *frame.values.tolist()]


@pytest.mark.parametrize("which", ["report", "manual"])
def test_every_table_is_extracted_cell_for_cell(which, corpus, request):
    parsed = request.getfixturevalue(which)
    _, truth = corpus
    expected = [t for t in truth["tables"] if t["doc"] == parsed.source]
    assert expected
    for table in expected:
        found = _tables(parsed, table["page"])
        assert len(found) == 1, f"{table['caption']}: expected one table on page {table['page']}"
        want = tables.clean_rows([table["header"], *table["rows"]])
        assert _rows(parsed, found[0]) == want, table["caption"]
        assert found[0].caption == table["caption"]


def test_table_text_is_not_duplicated_in_passages(report, manual):
    for parsed in (report, manual):
        passages = " ".join(e.content for e in parsed.elements if e.kind == TEXT)
        assert "Impeller lock nut" not in passages
        assert "Cost of sales" not in passages
        assert "Replace mechanical seal" not in passages  # borderless table rows too


def test_raster_and_vector_figures_are_found_with_captions(report, manual):
    figures = {(e.page, e.caption.split(":")[0]) for e in report.elements if e.kind == FIGURE}
    assert figures == {(4, "Figure 1"), (4, "Figure 2"), (5, "Figure 3")}
    assert [(e.page, e.caption.split(":")[0]) for e in manual.elements if e.kind == FIGURE] == [(3, "Figure 1")]
    for parsed in (report, manual):
        for element in parsed.elements:
            if element.kind == FIGURE:
                assert parsed.images[element.element_id][:8] == b"\x89PNG\r\n\x1a\n"


def test_vector_chart_is_cropped_not_mistaken_for_a_table(report):
    # Page 5 holds a vector chart and a borderless table: exactly one of each.
    kinds = [e.kind for e in report.elements if e.page == 5 and e.kind != TEXT]
    assert sorted(kinds) == [FIGURE, TABLE]


def test_scanned_page_is_detected_and_its_table_rebuilt_from_ocr(report):
    assert report.scanned_pages == [6]
    (table,) = _tables(report, 6)
    assert table.from_ocr
    assert _rows(report, table)[-1] == ["Total", "153.0"]
    assert table.caption.startswith("Table 4")
    assert table.element_id in report.images  # crop kept so a vision model can check the OCR


def test_scanned_page_without_ocr_is_kept_as_an_image(corpus):
    folder, _ = corpus
    parsed = parse_pdf(folder / samples.REPORT_FILE, ocr=None)
    page6 = [e for e in parsed.elements if e.page == 6]
    assert [e.kind for e in page6] == [FIGURE]
    assert any("no OCR engine" in warning for warning in parsed.warnings)


def test_long_table_is_split_between_rows_when_over_the_limit(corpus):
    folder, _ = corpus
    parsed = parse_pdf(folder / samples.MANUAL_FILE, max_table_chars=700)
    parts = sorted(_tables(parsed, 2), key=lambda e: e.part)
    assert len(parts) > 1 and all(e.parts == len(parts) for e in parts)
    body = [row for e in parts for row in parsed.frames[e.element_id].values.tolist()]
    assert body == samples.TORQUE
    for element in parts:
        assert element.content.splitlines()[2] == "| Fastener | Thread | Torque (Nm) | Tightening sequence |"


def test_parse_times_are_recorded_per_page(report):
    assert len(report.page_seconds) == report.pages == 6
    assert all(seconds > 0 for seconds in report.page_seconds)


def test_render_page_returns_a_png(corpus):
    folder, _ = corpus
    png = render_page(folder / samples.MANUAL_FILE, 1, (56, 200, 500, 330))
    assert png[:8] == b"\x89PNG\r\n\x1a\n"


def test_real_ocr_reads_the_scanned_table(corpus):
    pytest.importorskip("rapidocr_onnxruntime")
    from mmrag.ocr import RapidOcrEngine

    folder, _ = corpus
    parsed = parse_pdf(folder / samples.REPORT_FILE, ocr=RapidOcrEngine())
    found = _tables(parsed, 6)
    assert found, "no table rebuilt from the scanned page"
    cells = " ".join(" ".join(row) for row in _rows(parsed, found[0]))
    assert "84.5" in cells and "153.0" in cells


def _statistical_table_page():
    """A table ruled like many statistical reports: column lines only, no line between data
    rows, a heading spanning two columns, and a footnote marker set small after a year."""
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=420, height=260)
    xs, top, mid, head, bottom = [50, 150, 250, 350], 100, 115, 130, 190
    for x in xs:
        page.draw_line((x, mid if x == 250 else top), (x, bottom))
    page.draw_line((50, top), (350, top))
    page.draw_line((150, mid), (350, mid))
    page.draw_line((50, head), (350, head))
    page.draw_line((50, bottom), (350, bottom))
    page.insert_text((55, 112), "Year", fontsize=9)
    page.insert_text((180, 112), "2024 dollars", fontsize=9)
    page.insert_text((155, 127), "Estimate", fontsize=9)
    page.insert_text((255, 127), "Margin of error", fontsize=9)
    for i, (year, value, margin) in enumerate([("2022", "10,500", "410"), ("2023", "20,250", "520"), ("2024", "30,125", "630")]):
        y = 145 + 16 * i
        page.insert_text((55, y), f"{year} . . . . .", fontsize=9)
        page.insert_text((200, y), value, fontsize=9)
        page.insert_text((300, y), margin, fontsize=9)
    page.insert_text((76.5, 141 + 32), "3", fontsize=5)  # footnote marker glued to 2024
    return doc, page


def test_rows_packed_into_one_cell_are_rebuilt_and_spanning_headers_merged():
    from mmrag.parse import table_rows

    doc, page = _statistical_table_page()
    # PyMuPDF's layout gate skips a table this small; real report tables pass it.
    (table,) = page.find_tables(use_layout=False).tables
    rows = table_rows(page, table)
    doc.close()
    assert rows == [
        ["Year", "2024 dollars Estimate", "2024 dollars Margin of error"],
        ["2022", "10,500", "410"],
        ["2023", "20,250", "520"],
        ["2024", "30,125", "630"],
    ]
