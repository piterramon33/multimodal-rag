"""A second real document: BLS Report 1119, "Consumer expenditures in 2024" (August 2026).

Download (public domain, US federal government work; bls.gov refuses automated clients, so this
uses the St. Louis Fed's FRASER copy):
    https://fraser.stlouisfed.org/docs/publications/bls/reports/consumer_expenditures2024.pdf

It differs from the Census report on purpose: a different agency and layout (a web page printed
to 8 upright pages), tables with no rotation, one table continued on the next page with its
header repeated, cells holding two numbers, rows with empty cells ("no data reported"), negative
values, and three charts drawn as vector graphics rather than images. The charts' values are
the same as Tables 2 and 5, so no question depends on a chart alone.

The questions were written from the PDF's plain page text before the system saw the document,
and were run once. The pages listed with each question were checked by hand; a source counts as
correct only when the cited page states this fact.

Usage (from the repository root):
    python scripts/second_doc_eval.py consumer_expenditures2024.pdf INDEX_DIR eval_results/second-doc
"""

import faulthandler
import json
import os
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

from mmrag.text import numbers_in  # noqa: E402

# Negative gold values must survive number extraction, or a right answer would score as wrong.
for sample in ("-21.6 percent", "−410 dollars"):
    if not any(n < 0 for n in numbers_in(sample)):
        sys.exit(f"numbers_in drops the sign in {sample!r}: {numbers_in(sample)}")

from mmrag.pipeline import MULTIMODAL, TEXT_ONLY, Pipeline  # noqa: E402

# (id, question, gold number, pages that state this fact, where the answer is printed)
QUESTIONS = [
    ("B01", "What were average annual expenditures on dairy products in 2024, in dollars?", 631, [2], "table"),
    ("B02", "By what percent did spending on public and other transportation change from 2022 to 2023?", 29.7, [2], "table"),
    ("B03", "How many consumer units were there in 2023, in thousands?", 134556, [1], "table, shared cell"),
    ("B04", "What were average annual expenditures of all consumer units in 2022, in dollars?", 72973, [2], "table, shared cell"),
    ("B05", "What was the 2024 inflation rate for beef, in percent?", 5.4, [3], "table"),
    ("B06", "What percent of total annual expenditures went to shelter in 2024?", 20.8, [4], "table"),
    ("B07", "By how many dollars did housing expenditures change from 2023 to 2024 for the third income quintile?", 1419, [5], "table"),
    ("B08", "By what percent did education spending change from 2023 to 2024 for the second income quintile?", -21.6, [6], "continued table"),
    ("B09", "By how many dollars did cash contributions change from 2023 to 2024 for the highest income quintile?", -410, [6], "continued table"),
    ("B10", "By what percent did income before taxes grow from 2020 to 2021?", 3.7, [1], "table"),
    ("B11", "By what percent did apparel and services spending change from 2023 to 2024 for the fourth income quintile?", -18.2, [5], "table"),
    ("B12", "What were average annual expenditures on gasoline and other fuels in 2024, in dollars?", 2645, [2], "table, empty cells"),
    ("B13", "What was average vehicle insurance spending in 2024, in dollars?", 1993, [7], "notes text"),
]


def printed(value: float, text: str) -> bool:
    return any(abs(n - value) < 1e-9 for n in numbers_in(text))


pipeline = Pipeline(index_dir=index_dir)
answerer_name = pipeline.answerer.name
stage(f"pipeline ready: answerer={answerer_name} describer={pipeline.describer.name} "
      f"embedder={pipeline.index.embedder.name}")
if pdf.name not in {d["source"] for d in pipeline.index.documents.values()}:
    started = time.time()
    report = pipeline.ingest(pdf)
    stage(f"ingested {report.pages} pages in {time.time() - started:.0f}s: {report.tables} tables, "
          f"{report.figures} figures, {report.llm_calls} model calls, cost {report.cost_usd}")
else:
    stage("already indexed, reused")
doc_stats = next(d for d in pipeline.index.documents.values() if d["source"] == pdf.name)

rows = []
for mode in (MULTIMODAL, TEXT_ONLY):
    for qid, question, gold, pages, where in QUESTIONS:
        answer = pipeline.ask(question, mode=mode, fallback=False)
        cited = answer.sources
        rows.append({
            "mode": mode, "qid": qid, "question": question, "gold": gold, "gold_pages": pages,
            "where": where, "value": answer.value, "answer": answer.text,
            "insufficient": answer.insufficient, "correct": printed(gold, answer.value or ""),
            "cited": [f"p{e.page} {e.kind}" for e in cited],
            "source_ok": bool(cited) and cited[0].page in pages,
            "retrieved_pages": sorted({h.element.page for h in answer.hits}),
            "retrieved_ok": any(h.element.page in pages for h in answer.hits),
            "cost_usd": answer.cost_usd or 0.0, "seconds": round(answer.seconds, 1),
        })
        r = rows[-1]
        stage(f"{mode:10s} {qid} {'OK ' if r['correct'] else 'MISS'} gold={gold} value={answer.value!r} "
              f"cited={r['cited'][:2]} source_ok={r['source_ok']}")

out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "results.json").write_text(
    json.dumps({"document": doc_stats, "answerer": answerer_name, "rows": rows}, indent=2), encoding="utf-8")


def rate(selected, key):
    return f"{sum(r[key] for r in selected)}/{len(selected)}"


tables = [q for q in QUESTIONS if q[4] != "notes text"]
lines = [
    "# Second real document: BLS Report 1119, Consumer expenditures in 2024",
    "",
    f"{len(QUESTIONS)} questions written from the PDF's plain text before the system saw it, run once. "
    f"Answerer: `{answerer_name}`. A source is correct only when the cited page states this fact.",
    "",
    f"Ingest: {doc_stats['tables']} tables, {doc_stats['figures']} figures, {doc_stats['texts']} passages; "
    f"parse {doc_stats['parse_seconds_per_page']:.2f} s/page; {doc_stats['llm_calls']} model calls.",
    "",
    "| Metric | Multimodal | Text-only baseline |",
    "| --- | --- | --- |",
]
for label, key, pick in [
    (f"Answer correct, all {len(QUESTIONS)}", "correct", lambda r: True),
    (f"Answer correct, table questions ({len(tables)})", "correct", lambda r: r["where"] != "notes text"),
    ("Cited page states the fact", "source_ok", lambda r: True),
    ("A retrieved page states the fact", "retrieved_ok", lambda r: True),
]:
    cells = [rate([r for r in rows if r["mode"] == m and pick(r)], key) for m in (MULTIMODAL, TEXT_ONLY)]
    lines.append(f"| {label} | {cells[0]} | {cells[1]} |")
lines += ["", "| ID | Question | Gold | Pages | Where | Multimodal | Text-only |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
by = {(r["mode"], r["qid"]): r for r in rows}
for qid, question, gold, pages, where in QUESTIONS:
    def cell(r):
        mark = ("ok" if r["correct"] else "miss") + ("" if r["source_ok"] else ", wrong source")
        return f"{(r['value'] or '(none)')[:40]} {mark}".replace("|", "/")
    lines.append(f"| {qid} | {question} | {gold} | {', '.join(map(str, pages))} | {where} | "
                 f"{cell(by[(MULTIMODAL, qid)])} | {cell(by[(TEXT_ONLY, qid)])} |")
(out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines[:12]), flush=True)
stage("saved " + str(out_dir / "report.md"))
