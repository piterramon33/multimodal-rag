"""Test multimodal-rag on a real report: U.S. Census Bureau, "Income in the United States: 2024"
(P60-286, September 2025, public domain), https://www2.census.gov/library/publications/2025/demo/p60-286.pdf

Every gold answer below was read from the PDF itself. A source counts as correct when the
cited page of the PDF actually prints the gold number.

Usage (from the repository root, after downloading the PDF above):
    python scripts/real_doc_eval.py p60-286.pdf .mmrag-realdoc eval_results/real-doc
"""

import faulthandler
import json
import os
import re
import sys
import time
from pathlib import Path

faulthandler.dump_traceback_later(1200, repeat=True)


def stage(text: str) -> None:
    print(f"[{time.strftime('%d/%m %H:%M:%S')}] {text}", flush=True)


pdf, index_dir, out_dir = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
os.environ.setdefault("MMRAG_LLM", "gemini")
os.environ.setdefault("MMRAG_EMBEDDER", "minilm")
stage(f"importing (provider {os.environ['MMRAG_LLM']})")

import pymupdf  # noqa: E402

from mmrag.pipeline import MULTIMODAL, TEXT_ONLY, Pipeline  # noqa: E402
from mmrag.text import numbers_in  # noqa: E402

# (id, kind, question, gold number). Kinds: "text" = also stated in the prose or printed on a
# chart, "table" = only in an appendix table.
QUESTIONS = [
    ("R01", "text", "What was median household income in the United States in 2024?", 83730),
    ("R02", "text", "What was the median income of married-couple households in 2024?", 128700),
    ("R03", "text", "What was the Gini index of money income inequality in 2024?", 0.488),
    ("R04", "text", "What was the ratio of household income at the 90th percentile to the 10th percentile in 2024?", 12.61),
    ("R05", "text", "What share of aggregate household income did the lowest quintile receive in 2024, in percent?", 3.1),
    ("R06", "text", "What was the female-to-male earnings ratio for full-time, year-round workers in 2024, in percent?", 80.9),
    ("R07", "text", "What was the median income of Asian households in 2024?", 121700),
    ("R08", "text", "What income did a household need in 2024 to be in the top 5 percent?", 335700),
    ("R09", "text", "What was the median household income of householders aged 65 and older in 2024?", 56680),
    ("R10", "table", "What was the median income in 2023 of family households with a female householder and no spouse present?", 61010),
    ("R11", "table", "What was the margin of error of the 2024 median income estimate for all households?", 1050),
    ("R12", "table", "How many women worked full-time, year-round with earnings in 2024, in thousands?", 53840),
]

page_text: dict[int, str] = {}
with pymupdf.open(pdf) as doc:
    for number, page in enumerate(doc, start=1):
        page_text[number] = page.get_text()


def printed(value: float, text: str) -> bool:
    return any(abs(n - value) < 1e-9 for n in numbers_in(text))


pipeline = Pipeline(index_dir=index_dir)
stage(f"pipeline ready: answerer={pipeline.answerer.name} describer={pipeline.describer.name} "
      f"ocr={getattr(pipeline.ocr, 'name', 'none')} embedder={pipeline.index.embedder.name}")
report = None
if pdf.name not in {d["source"] for d in pipeline.index.documents.values()}:
    started = time.time()
    report = pipeline.ingest(pdf)
    stage(f"ingested {report.pages} pages in {time.time() - started:.0f}s: {report.texts} passages, "
          f"{report.tables} tables, {report.figures} figures, {report.llm_calls} model calls, "
          f"parse {report.parse_seconds_per_page:.2f}s/page, describe {report.describe_seconds:.0f}s, "
          f"cost {report.cost_usd}, fallback descriptions {report.fallback_descriptions}")
else:
    stage("already indexed, reused")
doc_stats = next(d for d in pipeline.index.documents.values() if d["source"] == pdf.name)

rows = []
for mode in (MULTIMODAL, TEXT_ONLY):
    for qid, kind, question, gold in QUESTIONS:
        answer = pipeline.ask(question, mode=mode, fallback=False)
        cited = answer.sources
        rows.append({
            "mode": mode, "qid": qid, "kind": kind, "question": question, "gold": gold,
            "value": answer.value, "answer": answer.text, "insufficient": answer.insufficient,
            "correct": printed(gold, answer.value or ""),
            "cited": [f"p{e.page} {e.kind}" for e in cited],
            "source_ok": bool(cited) and printed(gold, page_text.get(cited[0].page, "")),
            "retrieved_pages": sorted({h.element.page for h in answer.hits}),
            "retrieved_ok": any(printed(gold, page_text.get(h.element.page, "")) for h in answer.hits),
            "cost_usd": answer.cost_usd or 0.0, "seconds": round(answer.seconds, 1),
        })
        stage(f"{mode:10s} {qid} {'OK ' if rows[-1]['correct'] else 'MISS'} gold={gold} value={answer.value!r} cited={rows[-1]['cited'][:2]}")

out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "real-doc-results.json").write_text(
    json.dumps({"document": doc_stats, "answerer": pipeline.answerer.name, "rows": rows}, indent=2), encoding="utf-8")


def rate(selected, key):
    return f"{sum(r[key] for r in selected)}/{len(selected)}"


lines = [
    "# Real-document test: Census Bureau P60-286",
    "",
    f"Document: *Income in the United States: 2024*, U.S. Census Bureau, P60-286 (September 2025), "
    f"{doc_stats['pages']} pages, public domain. Answerer and figure descriptions: `{pipeline.answerer.name}`.",
    "",
    f"Ingest: {doc_stats['tables']} tables, {doc_stats['figures']} figures, {doc_stats['texts']} passages; "
    f"parse {doc_stats['parse_seconds_per_page']:.2f} s/page; {doc_stats['llm_calls']} model calls.",
    "",
    "| Metric | Multimodal | Text-only baseline |",
    "| --- | --- | --- |",
]
for label, key, pick in [
    ("Correct, all questions", "correct", lambda r: True),
    ("Correct, figures stated in the text or on a chart", "correct", lambda r: r["kind"] == "text"),
    ("Correct, appendix-table-only figures", "correct", lambda r: r["kind"] == "table"),
    ("Cited page prints the answer", "source_ok", lambda r: True),
    ("A retrieved page prints the answer", "retrieved_ok", lambda r: True),
]:
    cells = [rate([r for r in rows if r["mode"] == m and pick(r)], key) for m in (MULTIMODAL, TEXT_ONLY)]
    lines.append(f"| {label} | {cells[0]} | {cells[1]} |")
lines += ["", "| ID | Question | Gold | Multimodal | Text-only |", "| --- | --- | --- | --- | --- |"]
by = {(r["mode"], r["qid"]): r for r in rows}
for qid, kind, question, gold in QUESTIONS:
    cell = lambda r: f"{(r['value'] or '(none)')[:40]} {'ok' if r['correct'] else 'miss'}".replace("|", "/")  # noqa: E731
    lines.append(f"| {qid} | {question} | {gold} | {cell(by[(MULTIMODAL, qid)])} | {cell(by[(TEXT_ONLY, qid)])} |")
(out_dir / "real-doc-report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines[:16]), flush=True)
stage("saved " + str(out_dir / "real-doc-report.md"))
