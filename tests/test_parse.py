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


def _wrapped_text_table_page():
    """A fully ruled troubleshooting table whose text cells wrap onto several lines."""
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=460, height=260)
    xs, ys = [40, 170, 300, 420], [60, 80, 150]
    for x in xs:
        page.draw_line((x, ys[0]), (x, ys[-1]))
    for y in ys:
        page.draw_line((xs[0], y), (xs[-1], y))
    for x, text in zip(xs, ["Symptom", "Cause", "Code"]):
        page.insert_text((x + 4, 74), text, fontsize=9)
    cells = [
        ["Pump hums but", "does not start", "after a restart"],
        ["Seal worn or", "impeller blocked", "by debris"],
        ["E-17"],
    ]
    for x, lines in zip(xs, cells):
        for i, line in enumerate(lines):
            page.insert_text((x + 4, 94 + 14 * i), line, fontsize=9)
    return doc, page


def test_ruled_row_with_wrapped_text_stays_one_row():
    from mmrag.parse import table_rows

    doc, page = _wrapped_text_table_page()
    (table,) = page.find_tables(use_layout=False).tables
    rows = table_rows(page, table)
    doc.close()
    assert rows == [
        ["Symptom", "Cause", "Code"],
        ["Pump hums but does not start after a restart", "Seal worn or impeller blocked by debris", "E-17"],
    ]


def _small_type_column_page():
    """A packed statistical table whose margin column is set smaller than the estimates, with
    a unit exponent set as a small raised "2" in the first row label."""
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=420, height=260)
    xs, top, head, bottom = [50, 150, 250, 350], 100, 115, 175
    for x in xs:
        page.draw_line((x, top), (x, bottom))
    for y in (top, head, bottom):
        page.draw_line((50, y), (350, y))
    for x, text in zip(xs, ["Measure", "Estimate", "Margin"]):
        page.insert_text((x + 5, 111), text, fontsize=9)
    rows = [("Floor area, m", "10,500", "410"), ("Rooms", "20,250", "520"), ("Floors", "30,125", "630")]
    for i, (label, value, margin) in enumerate(rows):
        y = 130 + 16 * i
        page.insert_text((55, y), label, fontsize=9)
        page.insert_text((200, y), value, fontsize=9)
        page.insert_text((300, y), margin, fontsize=7)
    page.insert_text((55 + pymupdf.get_text_length("Floor area, m", fontsize=9) + 0.3, 126), "2", fontsize=5)
    return doc, page


def test_small_type_column_is_kept_and_unit_exponent_becomes_superscript():
    from mmrag.parse import table_rows

    doc, page = _small_type_column_page()
    (table,) = page.find_tables(use_layout=False).tables
    rows = table_rows(page, table)
    doc.close()
    assert rows == [
        ["Measure", "Estimate", "Margin"],
        ["Floor area, m²", "10,500", "410"],
        ["Rooms", "20,250", "520"],
        ["Floors", "30,125", "630"],
    ]


def _rotated_statistical_table_page():
    """A landscape table on a page rotated 90 degrees, as in many report appendices: the
    text is stored running upwards and only reads left to right once the page is turned."""
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=260, height=420)
    page.set_rotation(90)
    to_storage = page.derotation_matrix
    xs, top, head, bottom = [50, 150, 250, 350], 100, 115, 175
    for x in xs:
        page.draw_line(pymupdf.Point(x, top) * to_storage, pymupdf.Point(x, bottom) * to_storage)
    for y in (top, head, bottom):
        page.draw_line(pymupdf.Point(50, y) * to_storage, pymupdf.Point(350, y) * to_storage)
    cells = [((55, 111), "Year"), ((155, 111), "Estimate"), ((255, 111), "Margin")]
    for i, (year, value, margin) in enumerate([("2022", "10,500", "410"), ("2023", "20,250", "520"), ("2024", "30,125", "630")]):
        y = 130 + 16 * i
        cells += [((55, y), year), ((200, y), value), ((300, y), margin)]
    for position, text in cells:
        page.insert_text(pymupdf.Point(position) * to_storage, text, fontsize=9, rotate=90)
    return doc, page


def test_packed_rows_on_a_rotated_page_are_rebuilt_in_reading_order():
    from mmrag.parse import table_rows

    doc, page = _rotated_statistical_table_page()
    (table,) = page.find_tables(use_layout=False).tables
    rows = table_rows(page, table)
    doc.close()
    assert rows == [
        ["Year", "Estimate", "Margin"],
        ["2022", "10,500", "410"],
        ["2023", "20,250", "520"],
        ["2024", "30,125", "630"],
    ]


def test_rotated_page_text_and_images_are_placed_where_they_are_seen():
    """Text and images come back in unrotated coordinates; tables in visual ones. Mixing the
    two made a rotated table's own text reappear as passages and misplaced figures."""
    import pymupdf
    from mmrag.parse import _figure_boxes, _inside, _page_blocks

    doc, page = _rotated_statistical_table_page()
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 70, 70), 0)
    pixmap.clear_with(200)
    page.insert_image(pymupdf.Rect(300, 185, 380, 250) * page.derotation_matrix, pixmap=pixmap)
    (table,) = page.find_tables(use_layout=False).tables
    blocks = _page_blocks(page)
    figures = _figure_boxes(page, [tuple(table.bbox)])
    doc.close()
    assert blocks and all(_inside(box, tuple(table.bbox), 0.5) for box, _ in blocks)
    assert [text.split()[0] for _, text in blocks] == ["Year", "2022", "2023", "2024"]
    (figure,) = figures
    assert _inside(figure, (295, 180, 385, 255), 0.95)
