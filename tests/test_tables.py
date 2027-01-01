import pandas as pd

from mmrag import layout, tables
from mmrag.ocr import split_markdown
from mmrag.text import numbers_in, tokenize


def _frame(rows: int) -> pd.DataFrame:
    data = [[f"Item {i}", str(i * 10), f"note for row {i}"] for i in range(rows)]
    return pd.DataFrame(data, columns=["Name", "Value", "Note"], dtype=str)


def test_small_table_is_not_split():
    frame = _frame(5)
    assert len(tables.split_rows(frame, max_chars=6000)) == 1


def test_oversized_table_splits_only_between_rows_and_repeats_header():
    frame = _frame(60)
    parts = tables.split_rows(frame, max_chars=500)
    assert len(parts) > 1
    # Every row survives intact, exactly once, in order.
    assert pd.concat(parts, ignore_index=True).equals(frame)
    for part in parts:
        assert list(part.columns) == ["Name", "Value", "Note"]
        markdown = tables.to_markdown(part)
        assert markdown.splitlines()[0] == "| Name | Value | Note |"
        assert len(markdown) <= 500
        # Each body line is a complete row: three cells, never a fragment.
        assert all(line.count("|") == 4 for line in markdown.splitlines()[2:])


def test_markdown_escapes_pipes_and_keeps_every_cell():
    frame = tables.to_frame([["A", "B"], ["x|y", "1"]])
    assert "x\\|y" in tables.to_markdown(frame)


def test_to_frame_makes_blank_and_duplicate_headers_unique():
    frame = tables.to_frame([["", "2024", "2024"], ["Revenue", "1", "2"]])
    assert list(frame.columns) == ["col_1", "2024", "2024_2"]


def test_looks_tabular_rejects_aligned_prose():
    prose = [["The", "quick", "brown"], ["fox", "jumps", "over"], ["the", "lazy", "dog"]]
    data = [["Year", "Revenue", "EPS"], ["2023", "1,186", "2.36"], ["2024", "1,297", "2.78"]]
    assert not tables.looks_tabular(prose)
    assert tables.looks_tabular(data)


def test_summary_names_columns_and_row_labels():
    frame = tables.to_frame([["Parameter", "HX-200", "HX-250"], ["Weight (kg)", "86", "104"]])
    summary = tables.summarize(frame, "Table 1: Technical specifications")
    assert "HX-250" in summary and "Weight (kg)" in summary and summary.startswith("Table 1")


def test_layout_keeps_columns_when_a_cell_is_missing():
    cell = layout.Cell
    lines = [
        [cell(10, 0, 60, 10, "Item"), cell(200, 0, 240, 10, "2024"), cell(300, 0, 340, 10, "2025")],
        [cell(10, 20, 80, 30, "Revenue"), cell(205, 20, 240, 30, "100"), cell(305, 20, 340, 30, "120")],
        [cell(10, 40, 90, 50, "Dividend"), cell(310, 40, 340, 50, "3")],
    ]
    rows, bbox = layout.run_to_rows(lines)
    assert rows[2] == ["Dividend", "", "3"]
    assert bbox == (10, 0, 340, 50)


def test_layout_groups_words_into_lines_and_merges_words_of_one_cell():
    cell = layout.Cell
    words = [cell(10, 0, 40, 10, "Net"), cell(43, 0, 80, 10, "income"), cell(200, 1, 230, 11, "164")]
    lines = [layout.merge_segments(line) for line in layout.group_lines(words)]
    assert [[c.text for c in line] for line in lines] == [["Net income", "164"]]


def test_table_runs_need_three_consecutive_multi_cell_lines():
    cell = layout.Cell
    row = lambda y: [cell(10, y, 50, y + 10, "a"), cell(200, y, 240, y + 10, "1")]  # noqa: E731
    prose = lambda y: [cell(10, y, 400, y + 10, "a paragraph line")]  # noqa: E731
    lines = [prose(0), row(15), row(30), row(45), prose(60), row(75), row(90)]
    assert layout.table_runs(lines) == [(1, 4)]


def test_split_markdown_separates_tables_from_text():
    blocks = split_markdown("Intro line\n\nTable 4: Capex\n| Category | FY2025 |\n| --- | --- |\n| Vehicles | 6.4 |\n\nAfter.")
    assert [kind for kind, _ in blocks] == ["text", "table", "text"]
    assert blocks[1][1] == [["Category", "FY2025"], ["Vehicles", "6.4"]]


def test_numbers_ignore_digits_glued_to_words():
    assert numbers_in("FY2025 net income was 1,412.5 for HX-250") == [1412.5, 250.0]
    assert "2025" in tokenize("FY2025") and "hx" in tokenize("HX-250")


def test_merge_header_rows_folds_spanning_headings_into_column_names():
    rows = [
        ["Characteristic", "2023", "", "2024", ""],
        ["", "Median income", "", "Median income", ""],
        ["", "Estimate", "Margin of error", "Estimate", "Margin of error"],
        ["All households", "82,690", "651", "83,730", "1,050"],
    ]
    assert tables.merge_header_rows(rows)[0] == [
        "Characteristic",
        "2023 Median income Estimate", "2023 Median income Margin of error",
        "2024 Median income Estimate", "2024 Median income Margin of error",
    ]
    simple = [["Item", "Value"], ["Revenue", "100"], ["Cost", "60"]]
    assert tables.merge_header_rows(simple) == simple


def test_merge_header_rows_leaves_unlabelled_value_rows_in_the_body():
    total_first = [["Item", "Q1", "Q2"], ["", "120", "340"], ["Widgets", "5", "6"]]
    assert tables.merge_header_rows(total_first) == total_first
    by_year = [["Region", "Income", ""], ["", "2023", "2024"], ["North", "1", "2"]]
    assert tables.merge_header_rows(by_year) == [
        ["Region", "Income 2023", "Income 2024"],
        ["North", "1", "2"],
    ]


def test_soft_hyphen_and_the_break_after_it_are_removed():
    from mmrag.tables import clean_rows, join_soft_hyphens

    assert join_soft_hyphens("Number (thou\u00ad sands)") == "Number (thousands)"
    assert join_soft_hyphens("house\u00adholds") == "households"
    assert join_soft_hyphens("well-known 2023–24") == "well-known 2023–24"
    assert clean_rows([["Number (thou\u00ad\n sands)", "131,400"]]) == [["Number (thousands)", "131,400"]]


def test_label_groups_names_each_rows_group_and_carries_the_last_one():
    frame = tables.to_frame([
        ["Group and year", "Number", "Median"],
        ["1981", "82,370", "60,210"],          # continues the group that ended the last page
        ["1980", "81,000", "59,900"],
        ["BLACK ALONE OR IN", "", ""],         # a label broken over two rows
        ["COMBINATION", "", ""],
        ["2024", "19,740", "56,290"],
    ])
    out, last = tables.label_groups(frame, carry="ALL RACES")
    assert list(out.columns) == ["Group", "Group and year", "Number", "Median"]
    assert out["Group"].tolist() == ["ALL RACES", "ALL RACES", "BLACK ALONE OR IN COMBINATION"]
    assert out["Group and year"].tolist() == ["1981", "1980", "2024"]
    assert last == "BLACK ALONE OR IN COMBINATION"
    summary = tables.summarize(out, "Table A-2.")
    assert "Groups: ALL RACES, BLACK ALONE OR IN COMBINATION." in summary
    assert "Rows (3): 1981, 1980, 2024." in summary


def test_label_groups_leaves_ordinary_tables_alone():
    frame = tables.to_frame([
        ["Model", "Flow", "Head"],
        ["HX-250", "250", "18"],
        ["Mixed case label", "", ""],          # not upper case: not a group label
        ["HX-400", "400", "22"],
    ])
    out, last = tables.label_groups(frame)
    assert out.equals(frame) and last == ""


def test_appendix_table_numbers_are_captions():
    from mmrag.parse import CAPTION
    assert CAPTION.match("Table A-2.") and CAPTION.match("Table B4 Income") and CAPTION.match("Figure 3")
    assert not CAPTION.match("Tables are listed below")


def test_a_bare_caption_label_takes_the_title_below_it_and_a_full_caption_does_not():
    from mmrag.parse import _take_caption
    table = (50.0, 200.0, 550.0, 400.0)
    bare = [((50.0, 150.0, 120.0, 162.0), "Table A-2."),
            ((50.0, 164.0, 500.0, 176.0), "Households by Total Money Income: 1967 to 2024"),
            ((50.0, 178.0, 500.0, 190.0), "(Income in 2024 dollars)")]
    used: set[int] = set()
    assert _take_caption(bare, used, table, "above") == (
        "Table A-2. Households by Total Money Income: 1967 to 2024")
    full = [((50.0, 170.0, 200.0, 182.0), "Table 2: Costs"),
            ((50.0, 184.0, 500.0, 196.0), "Figures in USD millions")]
    assert _take_caption(full, set(), table, "above") == "Table 2: Costs"
