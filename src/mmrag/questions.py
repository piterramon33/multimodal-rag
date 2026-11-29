"""Twenty test questions over the synthetic corpus, with gold answers taken from the same
constants that generate the PDFs (``samples.py``), so answers and documents cannot drift.

Categories:
    table    answer is a cell (or two) of a ruled or borderless table
    chart    answer exists only in a figure
    scanned  answer is in a table on an image-only page
    text     answer is in running prose (control)
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import samples as s


@dataclass(frozen=True)
class Question:
    qid: str
    question: str
    category: str
    answer: float | str
    unit: str = ""
    tolerance: float = 0.0  # > 0 for values that must be estimated from a chart
    aliases: tuple[str, ...] = ()
    sources: tuple[tuple[str, int], ...] = field(default_factory=tuple)  # acceptable (file, page)
    kind: str = "table"  # element type that holds the answer
    note: str = ""

    @property
    def numeric(self) -> bool:
        return not isinstance(self.answer, str)


R, M = s.REPORT_FILE, s.MANUAL_FILE
_fy = s.YEARS.index
_five = {row[0]: row for row in s.FIVE_YEAR}
_torque = {row[0]: row for row in s.TORQUE}
_maint = {row[0]: row for row in s.MAINTENANCE}
_err = {row[0]: row for row in s.ERROR_CODES}
_num = lambda text: float(text.replace(",", ""))  # noqa: E731

QUESTIONS: list[Question] = [
    Question("T01", "What was Norvane's net income in FY2025?", "table",
             float(s.INCOME["Net income"][_fy("FY2025")]), "USD millions", sources=((R, 2), (R, 5))),
    Question("T02", "What was gross profit in FY2024?", "table",
             float(s.INCOME["Gross profit"][_fy("FY2024")]), "USD millions", sources=((R, 2),)),
    Question("T03", "How much revenue did the Industrial Automation segment generate in EMEA?", "table",
             float(s.SEGMENTS["Industrial Automation"][s.REGIONS.index("EMEA")]), "USD millions",
             sources=((R, 3),)),
    Question("T04", "In which region did Energy Systems have its highest revenue?", "table",
             "Asia-Pacific", aliases=("asia pacific", "apac"), sources=((R, 3),),
             note="Needs a comparison across a row, not a single cell."),
    Question("T05", "What were earnings per share in 2023?", "table",
             _num(_five["2023"][3]), "USD", sources=((R, 5),), note="Borderless table; header says EPS."),
    Question("T06", "What dividend per share was paid for 2025?", "table",
             _num(_five["2025"][4]), "USD", sources=((R, 5),), note="Borderless table."),
    Question("T07", "How many employees did Norvane have in 2021?", "table",
             _num(_five["2021"][5]), "", sources=((R, 5),), note="Borderless table."),
    Question("T08", "What is the maximum pressure of the HX-250 pump?", "table",
             _num(s.SPECS["Max pressure (bar)"][s.MODELS.index("HX-250")]), "bar", sources=((M, 1),)),
    Question("T09", "What torque should the impeller lock nut be tightened to?", "table",
             _num(_torque["Impeller lock nut"][2]), "Nm", sources=((M, 2),), note="28-row table."),
    Question("T10", "After how many operating hours should the mechanical seal be replaced?", "table",
             _num(_maint["Replace mechanical seal"][1]), "hours", sources=((M, 3),), note="Borderless table."),
    Question("T11", "By how much did operating income increase from FY2024 to FY2025?", "table",
             float(s.INCOME["Operating income"][2] - s.INCOME["Operating income"][1]), "USD millions",
             sources=((R, 2),), note="Needs two cells and a subtraction."),
    Question("T12", "What does controller error code E07 mean?", "table",
             _err["E07"][1], aliases=("motor over temperature", "motor overheating", "motor over-temperature"),
             sources=((M, 4),), note="Table of text cells."),
    Question("C01", "What was revenue in the third quarter of FY2025?", "chart",
             float(s.QUARTERLY_REVENUE["Q3"]), "USD millions", tolerance=12.0, sources=((R, 4),),
             kind="figure", note="Bar chart without data labels: must be read off the axis."),
    Question("C02", "Which quarter of FY2025 had the highest revenue?", "chart",
             "Q4", aliases=("fourth quarter", "quarter 4", "4th quarter"), sources=((R, 4),), kind="figure"),
    Question("C03", "What was the operating margin in 2021?", "chart",
             s.OPERATING_MARGIN[2021], "%", sources=((R, 5),), kind="figure",
             note="Vector line chart with printed data labels."),
    Question("C04", "What share of employees work in Engineering?", "chart",
             float(s.HEADCOUNT_SHARE["Engineering"]), "%", sources=((R, 4),), kind="figure",
             note="Pie chart with printed labels."),
    Question("C05", "What head does the HX-200 deliver at a flow of 40 m3/h?", "chart",
             s.pump_head("HX-200", 40), "m", tolerance=1.5, sources=((M, 3),), kind="figure",
             note="Performance curve: follow the right line to the axis."),
    Question("S01", "How much capital expenditure went to machinery and equipment in FY2025?", "scanned",
             s.CAPEX["Machinery & equipment"], "USD millions", sources=((R, 6),), note="Scanned page."),
    Question("S02", "What was total capital expenditure in FY2025?", "scanned",
             s.CAPEX["Total"], "USD millions", sources=((R, 6),), note="Scanned page."),
    Question("X01", "In how many countries does Norvane operate?", "text",
             float(s.COUNTRIES), "", sources=((R, 1),), kind="text", note="Control: plain prose."),
]

assert len(QUESTIONS) == 20
