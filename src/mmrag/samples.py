"""Synthetic test corpus whose ground truth is known by construction.

Two PDFs are generated from the constants below: an annual report for a fictional company
and a pump service manual. Between them they cover the cases the parser has to handle:
ruled tables, borderless tables, a long table, raster charts without data labels, a vector
chart, a chart with printed labels, and a scanned (image-only) page.

Nothing here describes a real company or product. Every page says so in its footer.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pymupdf  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402
from PIL import Image, ImageFilter  # noqa: E402

REPORT_FILE = "norvane_annual_report_2025.pdf"
MANUAL_FILE = "hx_series_pump_manual.pdf"
FOOTER = "Synthetic demo document generated for testing. Not a real company or product."

# ---------------------------------------------------------------- annual report data
YEARS = ["FY2023", "FY2024", "FY2025"]
INCOME = {  # USD millions
    "Revenue": [1186, 1297, 1412],
    "Cost of sales": [742, 801, 858],
    "Gross profit": [444, 496, 554],
    "Operating expenses": [281, 305, 331],
    "Operating income": [163, 191, 223],
    "Net income": [118, 139, 164],
}
REGIONS = ["Americas", "EMEA", "Asia-Pacific", "Total"]
SEGMENTS = {  # FY2025 revenue, USD millions
    "Industrial Automation": [212, 248, 131, 591],
    "Energy Systems": [96, 141, 178, 415],
    "Mobility Components": [118, 74, 62, 254],
    "Services": [61, 55, 36, 152],
    "Total": [487, 518, 407, 1412],
}
QUARTERLY_REVENUE = {"Q1": 318, "Q2": 342, "Q3": 365, "Q4": 387}  # sums to FY2025 revenue
HEADCOUNT_SHARE = {  # percent of 6,930 employees
    "Engineering": 38,
    "Manufacturing": 31,
    "Sales & Marketing": 14,
    "Services": 11,
    "Corporate": 6,
}
OPERATING_MARGIN = {2019: 11.2, 2020: 9.8, 2021: 12.1, 2022: 13.0, 2023: 13.7, 2024: 14.7, 2025: 15.8}
FIVE_YEAR_HEADER = [
    "Year",
    "Revenue (USD m)",
    "Net income (USD m)",
    "EPS (USD)",
    "Dividend per share (USD)",
    "Employees",
]
FIVE_YEAR = [
    ["2021", "1,038", "92", "1.84", "0.60", "5,420"],
    ["2022", "1,104", "104", "2.08", "0.68", "5,710"],
    ["2023", "1,186", "118", "2.36", "0.76", "6,050"],
    ["2024", "1,297", "139", "2.78", "0.88", "6,480"],
    ["2025", "1,412", "164", "3.28", "1.04", "6,930"],
]
CAPEX = {  # FY2025, USD millions (scanned page)
    "Machinery & equipment": 84.5,
    "Buildings & facilities": 37.2,
    "IT & software": 21.8,
    "Vehicles": 6.4,
    "Other": 3.1,
    "Total": 153.0,
}
COUNTRIES, SITES = 27, 14

# ---------------------------------------------------------------- pump manual data
MODELS = ["HX-200", "HX-250", "HX-300"]
SPECS = {
    "Rated flow (m3/h)": ["45", "68", "95"],
    "Max pressure (bar)": ["8.5", "10.0", "12.5"],
    "Motor power (kW)": ["5.5", "7.5", "11.0"],
    "Weight (kg)": ["86", "104", "137"],
    "Noise level (dB(A))": ["68", "71", "74"],
    "Inlet diameter (mm)": ["65", "80", "100"],
}
TORQUE_HEADER = ["Fastener", "Thread", "Torque (Nm)", "Tightening sequence"]
TORQUE = [
    ["Casing bolts", "M12", "78", "Cross pattern"],
    ["Impeller lock nut", "M20", "185", "Single pass"],
    ["Bearing housing bolts", "M10", "46", "Cross pattern"],
    ["Seal gland nuts", "M8", "22", "Alternate, 2 passes"],
    ["Motor mounting bolts", "M16", "160", "Diagonal"],
    ["Coupling guard screws", "M6", "9", "Any"],
    ["Drain plug", "G 1/2", "35", "Single pass"],
    ["Vent plug", "G 1/4", "18", "Single pass"],
    ["Suction flange bolts", "M16", "145", "Cross pattern"],
    ["Discharge flange bolts", "M16", "150", "Cross pattern"],
    ["Baseplate anchor bolts", "M20", "210", "Diagonal"],
    ["Coupling hub set screws", "M8", "20", "Single pass"],
    ["Bearing cover screws", "M6", "10", "Cross pattern"],
    ["Wear ring retaining screws", "M5", "6", "Alternate"],
    ["Terminal box cover screws", "M5", "4", "Any"],
    ["Fan cover screws", "M5", "5", "Any"],
    ["Lifting eye bolt", "M12", "60", "Single pass"],
    ["Stuffing box bolts", "M10", "44", "Alternate, 2 passes"],
    ["Shaft sleeve lock nut", "M24", "120", "Single pass"],
    ["Oil sight glass", "G 3/4", "25", "Single pass"],
    ["Oil filler cap", "G 1/2", "12", "Hand tight plus quarter turn"],
    ["Pressure gauge fitting", "G 1/4", "16", "Single pass"],
    ["Motor terminal nuts", "M6", "7", "Single pass"],
    ["Earth stud nut", "M8", "14", "Single pass"],
    ["Back plate bolts", "M12", "82", "Cross pattern"],
    ["Diffuser retaining bolts", "M8", "24", "Cross pattern"],
    ["Foot bracket bolts", "M12", "80", "Diagonal"],
    ["Sensor port plug", "M10x1", "15", "Single pass"],
]
MAINTENANCE_HEADER = ["Task", "Interval (operating hours)", "Duration (min)"]
MAINTENANCE = [
    ["Check oil level", "250", "5"],
    ["Clean inlet strainer", "500", "15"],
    ["Inspect coupling alignment", "1,000", "20"],
    ["Replace oil", "2,000", "30"],
    ["Replace mechanical seal", "8,000", "90"],
    ["Replace bearings", "16,000", "150"],
]
ERROR_HEADER = ["Code", "Meaning", "Action"]
ERROR_CODES = [
    ["E01", "Dry run detected", "Stop pump, prime the casing"],
    ["E03", "Phase loss", "Check supply and fuses"],
    ["E05", "Bearing vibration high", "Inspect bearings and alignment"],
    ["E07", "Motor overtemperature", "Let motor cool, clean fan cover"],
    ["E09", "Seal leakage sensor wet", "Replace mechanical seal"],
    ["E12", "Discharge pressure low", "Check impeller wear and valves"],
]
# Head (m) as a function of flow Q (m3/h): H = shutoff - k * Q^2
PUMP_CURVES = {"HX-200": (30.0, 0.0075), "HX-250": (38.0, 0.0050), "HX-300": (46.0, 0.0035)}


def pump_head(model: str, flow: float) -> float:
    shutoff, k = PUMP_CURVES[model]
    return shutoff - k * flow * flow


# ---------------------------------------------------------------- drawing helpers
PAGE_W, PAGE_H, MARGIN = 595, 842, 56
INK, GRID, HEADER_FILL = (0.1, 0.1, 0.12), (0.35, 0.35, 0.38), (0.90, 0.93, 0.97)


def _page(doc: pymupdf.Document, heading: str = "") -> tuple[pymupdf.Page, float]:
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    number = doc.page_count
    page.insert_text((MARGIN, PAGE_H - 30), f"{FOOTER}  Page {number}", fontsize=7, color=GRID)
    y = MARGIN + 10
    if heading:
        page.insert_text((MARGIN, y), heading, fontsize=16, fontname="hebo", color=INK)
        y += 22
    return page, y


def _para(page: pymupdf.Page, y: float, text: str, size: float = 10, font: str = "helv") -> float:
    rect = pymupdf.Rect(MARGIN, y, PAGE_W - MARGIN, PAGE_H - 60)
    left = page.insert_textbox(rect, text, fontsize=size, fontname=font, color=INK, lineheight=1.35)
    return rect.y1 - left + 10


def _table(
    page: pymupdf.Page,
    y: float,
    header: list[str],
    rows: list[list[str]],
    widths: list[float],
    ruled: bool = True,
    row_h: float = 17,
    size: float = 9,
    align: str | None = None,
) -> float:
    """Draw a table. ``align`` has one letter per column: l(eft) or r(ight)."""
    align = align or "l" + "r" * (len(header) - 1)
    for r, row in enumerate([header] + rows):
        x = MARGIN
        for c, cell in enumerate(row):
            rect = pymupdf.Rect(x, y, x + widths[c], y + row_h)
            if ruled:
                page.draw_rect(rect, color=GRID, width=0.5, fill=HEADER_FILL if r == 0 else None)
            font = "hebo" if r == 0 else "helv"
            width = pymupdf.get_text_length(cell, fontname=font, fontsize=size)
            tx = rect.x1 - 5 - width if align[c] == "r" else rect.x0 + 5
            page.insert_text((tx, y + row_h - 5.5), cell, fontsize=size, fontname=font, color=INK)
            x += widths[c]
        y += row_h
    return y + 12


def _png(fig: Any, dpi: int = 160) -> bytes:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi, facecolor="white")
    plt.close(fig)
    return buffer.getvalue()


def _chart_quarterly() -> bytes:
    """Raster bar chart with no data labels: the values exist only as bar heights."""
    fig, ax = plt.subplots(figsize=(6.0, 3.3))
    ax.bar(list(QUARTERLY_REVENUE), list(QUARTERLY_REVENUE.values()), color="#3b6ea5", width=0.6)
    ax.set_ylim(0, 450)
    ax.yaxis.set_major_locator(MultipleLocator(50))
    ax.yaxis.set_minor_locator(MultipleLocator(10))
    ax.grid(axis="y", which="major", alpha=0.45)
    ax.grid(axis="y", which="minor", alpha=0.15)
    ax.set_axisbelow(True)
    ax.set_ylabel("Revenue (USD millions)")
    ax.set_title("Quarterly revenue, FY2025", fontsize=11)
    fig.tight_layout()
    return _png(fig)


def _chart_headcount() -> bytes:
    """Raster pie chart with printed percentage labels."""
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    labels = [f"{name} {share}%" for name, share in HEADCOUNT_SHARE.items()]
    colors = ["#3b6ea5", "#6c9bd2", "#a9c4e4", "#d98c5f", "#b9b9b9"]
    ax.pie(list(HEADCOUNT_SHARE.values()), labels=labels, colors=colors, startangle=90,
           counterclock=False, textprops={"fontsize": 9}, wedgeprops={"edgecolor": "white"})
    ax.set_title("Headcount by function, FY2025", fontsize=11)
    fig.tight_layout()
    return _png(fig)


def _chart_margin_pdf() -> bytes:
    """Vector line chart (embedded as PDF drawing commands) with printed data labels."""
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    years, values = list(OPERATING_MARGIN), list(OPERATING_MARGIN.values())
    ax.plot(years, values, marker="o", color="#3b6ea5", linewidth=1.8)
    for year, value in OPERATING_MARGIN.items():
        ax.annotate(f"{value:.1f}", (year, value), textcoords="offset points", xytext=(0, 7),
                    ha="center", fontsize=8)
    ax.set_ylim(8, 18)
    ax.set_xticks(years)
    ax.set_ylabel("Operating margin (%)")
    ax.grid(alpha=0.35)
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="pdf")
    plt.close(fig)
    return buffer.getvalue()


def _chart_pump_curves() -> bytes:
    """Raster performance curves: reading a value means following a curve to the axis."""
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    flow = np.linspace(0, 100, 201)
    for model, color in zip(MODELS, ["#3b6ea5", "#d98c5f", "#5a9e6f"]):
        head = np.array([pump_head(model, q) for q in flow])
        ax.plot(flow[head >= 0], head[head >= 0], label=model, color=color, linewidth=1.8)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.yaxis.set_major_locator(MultipleLocator(5))
    ax.xaxis.set_minor_locator(MultipleLocator(5))
    ax.yaxis.set_minor_locator(MultipleLocator(1))
    ax.grid(which="major", alpha=0.5)
    ax.grid(which="minor", alpha=0.15)
    ax.set_xlabel("Flow (m3/h)")
    ax.set_ylabel("Head (m)")
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    return _png(fig)


def _insert_png(page: pymupdf.Page, y: float, png: bytes, width: float = 400) -> float:
    with Image.open(io.BytesIO(png)) as image:
        height = width * image.height / image.width
    rect = pymupdf.Rect(MARGIN + 20, y, MARGIN + 20 + width, y + height)
    page.insert_image(rect, stream=png)
    return rect.y1 + 8


def _fmt(value: float | int) -> str:
    return f"{value:,}" if isinstance(value, int) else f"{value:,.1f}"


def _scan(page_builder: Any, seed: int = 7) -> bytes:
    """Render a page to pixels and degrade it like an office scan (skew, blur, noise, JPEG)."""
    scratch = pymupdf.open()
    page = scratch.new_page(width=PAGE_W, height=PAGE_H)
    page_builder(page)
    pix = page.get_pixmap(dpi=170, colorspace=pymupdf.csGRAY)
    image = Image.frombytes("L", (pix.width, pix.height), pix.samples)
    image = image.rotate(0.3, resample=Image.BICUBIC, fillcolor=255)
    image = image.filter(ImageFilter.GaussianBlur(0.6))
    noise = np.random.default_rng(seed).normal(0, 7, (image.height, image.width))
    pixels = np.clip(np.asarray(image, dtype=np.float32) * 0.97 + 6 + noise, 0, 255)
    buffer = io.BytesIO()
    Image.fromarray(pixels.astype(np.uint8)).save(buffer, format="JPEG", quality=72)
    scratch.close()
    return buffer.getvalue()


# ---------------------------------------------------------------- documents
def _build_report(path: Path, truth: list[dict[str, Any]]) -> None:
    doc = pymupdf.open()

    # Page 1: letter to shareholders (text only)
    page, y = _page(doc, "Norvane Industries  Annual Report 2025")
    y = _para(page, y, "Letter to shareholders", 12, "hebo")
    y = _para(page, y, (
        "Fiscal 2025 was a year of steady execution for Norvane Industries. Revenue grew to "
        "USD 1,412 million and every segment improved its profitability. We ended the year "
        f"with operations in {COUNTRIES} countries and {SITES} manufacturing sites, and we "
        "opened a new automation centre in Rotterdam."
    ))
    y = _para(page, y, (
        "Demand for energy storage systems in Asia-Pacific and for factory automation in "
        "Europe drove the year. Mobility Components faced a softer market, which we met with "
        "cost discipline rather than price cuts. The Services business now covers more than "
        "nine thousand installed systems under long-term contracts."
    ))
    y = _para(page, y, (
        "This report presents the consolidated results, a breakdown by segment and region, "
        "quarterly development, a five-year summary and our capital expenditure for the year."
    ))

    # Page 2: ruled income statement
    page, y = _page(doc, "Financial highlights")
    y = _para(page, y, "The consolidated income statement below is presented in millions of US dollars.")
    caption = "Table 1: Consolidated income statement (USD millions)"
    y = _para(page, y, caption, 9.5, "hebo") - 4
    header = ["Line item"] + YEARS
    rows = [[name] + [_fmt(v) for v in values] for name, values in INCOME.items()]
    y = _table(page, y, header, rows, [200, 90, 90, 90])
    truth.append({"doc": path.name, "page": 2, "caption": caption, "style": "ruled",
                  "header": header, "rows": rows})
    _para(page, y, (
        "Gross margin widened for the third consecutive year as product mix shifted towards "
        "software-rich automation systems. Operating expenses grew more slowly than revenue."
    ))

    # Page 3: ruled segment-by-region table
    page, y = _page(doc, "Segment results")
    y = _para(page, y, "Revenue is reported by operating segment and by the region of the customer.")
    caption = "Table 2: FY2025 revenue by segment and region (USD millions)"
    y = _para(page, y, caption, 9.5, "hebo") - 4
    header = ["Segment"] + REGIONS
    rows = [[name] + [_fmt(v) for v in values] for name, values in SEGMENTS.items()]
    y = _table(page, y, header, rows, [170, 80, 80, 80, 80])
    truth.append({"doc": path.name, "page": 3, "caption": caption, "style": "ruled",
                  "header": header, "rows": rows})
    _para(page, y, (
        "Industrial Automation remained the largest segment. Energy Systems was the fastest "
        "growing, helped by grid storage projects commissioned in the second half."
    ))

    # Page 4: two raster charts
    page, y = _page(doc, "Quarterly development and workforce")
    y = _para(page, y, "Revenue rose in each quarter of the year, as the chart below shows.")
    y = _insert_png(page, y, _chart_quarterly(), 380)
    y = _para(page, y, "Figure 1: Quarterly revenue in FY2025 (USD millions)", 9.5, "hebo")
    y = _para(page, y, "The workforce grew across all functions during the year.")
    y = _insert_png(page, y, _chart_headcount(), 330)
    _para(page, y, "Figure 2: Share of employees by function at year end FY2025", 9.5, "hebo")

    # Page 5: vector chart and a borderless table
    page, y = _page(doc, "Profitability and five-year summary")
    y = _para(page, y, "Operating margin has recovered steadily since the 2020 downturn.")
    chart = pymupdf.open("pdf", _chart_margin_pdf())
    rect = pymupdf.Rect(MARGIN + 20, y, MARGIN + 420, y + 200)
    page.show_pdf_page(rect, chart, 0)
    y = rect.y1 + 8
    y = _para(page, y, "Figure 3: Operating margin by fiscal year (percent)", 9.5, "hebo") + 6
    caption = "Table 3: Five-year summary"
    y = _para(page, y, caption, 9.5, "hebo") - 2
    y = _table(page, y, FIVE_YEAR_HEADER, FIVE_YEAR, [50, 92, 98, 70, 118, 62], ruled=False, row_h=18)
    truth.append({"doc": path.name, "page": 5, "caption": caption, "style": "borderless",
                  "header": FIVE_YEAR_HEADER, "rows": FIVE_YEAR})
    _para(page, y, "Per-share figures are based on 50 million shares outstanding in every year shown.")

    # Page 6: scanned page (image only, no text layer)
    caption = "Table 4: Capital expenditure by category, FY2025 (USD millions)"
    capex_header = ["Category", "FY2025"]
    capex_rows = [[name, _fmt(value)] for name, value in CAPEX.items()]

    def scanned(page: pymupdf.Page) -> None:
        page.insert_text((MARGIN, MARGIN + 10), "Capital expenditure", fontsize=16, fontname="hebo")
        y = _para(page, MARGIN + 32, (
            "Capital expenditure was directed mainly at production capacity for the Energy "
            "Systems segment. The table was filed on paper and is reproduced here as scanned."
        ))
        y = _para(page, y, caption, 9.5, "hebo") - 4
        _table(page, y, capex_header, capex_rows, [240, 110], row_h=20, size=10)

    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    page.insert_image(page.rect, stream=_scan(scanned))
    truth.append({"doc": path.name, "page": 6, "caption": caption, "style": "scanned",
                  "header": capex_header, "rows": capex_rows})

    doc.save(path, deflate=True)
    doc.close()


def _build_manual(path: Path, truth: list[dict[str, Any]]) -> None:
    doc = pymupdf.open()

    # Page 1: overview and a ruled specification table with models as columns
    page, y = _page(doc, "HX Series Centrifugal Pumps  Service Manual")
    y = _para(page, y, (
        "This manual covers installation checks, torque settings, performance data and routine "
        "maintenance for the HX-200, HX-250 and HX-300 end-suction centrifugal pumps. The pumps "
        "are covered by a 24 month warranty from the date of commissioning."
    ))
    y = _para(page, y, (
        "All models use ISO VG 68 bearing oil. The bearing housing holds 1.2 litres. Do not run "
        "the pump dry: the mechanical seal relies on the pumped liquid for cooling."
    ))
    caption = "Table 1: Technical specifications"
    y = _para(page, y, caption, 9.5, "hebo") - 4
    header = ["Parameter"] + MODELS
    rows = [[name] + values for name, values in SPECS.items()]
    y = _table(page, y, header, rows, [190, 85, 85, 85])
    truth.append({"doc": path.name, "page": 1, "caption": caption, "style": "ruled",
                  "header": header, "rows": rows})

    # Page 2: long ruled table
    page, y = _page(doc, "Torque settings")
    y = _para(page, y, "Tighten fasteners with a calibrated torque wrench to the values below.")
    caption = "Table 2: Fastener torque settings"
    y = _para(page, y, caption, 9.5, "hebo") - 4
    _table(page, y, TORQUE_HEADER, TORQUE, [170, 70, 80, 160], row_h=16, align="llrl")
    truth.append({"doc": path.name, "page": 2, "caption": caption, "style": "ruled",
                  "header": TORQUE_HEADER, "rows": TORQUE})

    # Page 3: raster performance curves and a borderless maintenance table
    page, y = _page(doc, "Performance and maintenance")
    y = _para(page, y, "Use the performance curves to check the duty point of an installed pump.")
    y = _insert_png(page, y, _chart_pump_curves(), 400)
    y = _para(page, y, "Figure 1: Head against flow for the HX series at 2,900 rpm", 9.5, "hebo") + 6
    caption = "Table 3: Maintenance intervals"
    y = _para(page, y, caption, 9.5, "hebo") - 2
    _table(page, y, MAINTENANCE_HEADER, MAINTENANCE, [190, 150, 100], ruled=False, row_h=18)
    truth.append({"doc": path.name, "page": 3, "caption": caption, "style": "borderless",
                  "header": MAINTENANCE_HEADER, "rows": MAINTENANCE})

    # Page 4: error codes (a table of text cells)
    page, y = _page(doc, "Troubleshooting")
    y = _para(page, y, (
        "The controller shows an error code when a protective function trips. Clear the cause "
        "before resetting the controller."
    ))
    caption = "Table 4: Controller error codes"
    y = _para(page, y, caption, 9.5, "hebo") - 4
    y = _table(page, y, ERROR_HEADER, ERROR_CODES, [60, 190, 230], align="lll")
    truth.append({"doc": path.name, "page": 4, "caption": caption, "style": "ruled",
                  "header": ERROR_HEADER, "rows": ERROR_CODES})
    _para(page, y, "If a code returns after reset, contact an authorised service partner.")

    doc.save(path, deflate=True)
    doc.close()


def build_samples(out_dir: str | Path) -> dict[str, Any]:
    """Write both PDFs and ``ground_truth.json``; return the ground truth."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tables: list[dict[str, Any]] = []
    _build_report(out / REPORT_FILE, tables)
    _build_manual(out / MANUAL_FILE, tables)
    truth = {
        "note": "Synthetic corpus. Values are defined in mmrag/samples.py.",
        "files": [REPORT_FILE, MANUAL_FILE],
        "tables": tables,
        "charts": {
            "quarterly_revenue": QUARTERLY_REVENUE,
            "headcount_share_percent": HEADCOUNT_SHARE,
            "operating_margin_percent": {str(k): v for k, v in OPERATING_MARGIN.items()},
            "pump_curves_head_m": {m: {"shutoff": s, "k": k} for m, (s, k) in PUMP_CURVES.items()},
        },
    }
    (out / "ground_truth.json").write_text(json.dumps(truth, indent=2), encoding="utf-8")
    return truth
