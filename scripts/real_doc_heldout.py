"""Held-out table questions on the Census report P60-286 (see real_doc_eval.py for the source).

The 12 questions in real_doc_eval.py were used while fixing the table parser. These 20 were
written afterwards, from the PDF's plain page text and before any system output was seen, and
were not used to tune anything. Every answer appears only in an appendix table (never in the
prose), 15 of them on pages printed in landscape and rotated 90 degrees.

A figure such as 16.0 recurs on many pages of a statistical report, so a source counts as
correct only when the cited page states this fact: the pages listed with each question were
checked by hand. "Answer correct" compares the stated value with the gold number.

Usage (from the repository root, after downloading the PDF):
    python scripts/real_doc_heldout.py p60-286.pdf INDEX_DIR eval_results/real-doc [heldout|fresh]
Add `rescore` as a fifth argument to rescore saved results against the current page lists
without calling any model (for a corrected page list; answers are not changed).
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

from mmrag.pipeline import MULTIMODAL, TEXT_ONLY, Pipeline  # noqa: E402
from mmrag.text import numbers_in  # noqa: E402

ROTATED = set(range(22, 36)) | {41, 42}

# (id, question, gold number, pages that state this fact; the first is the table page)
QUESTIONS = [
    ("H01", "In 2024, what percent of all households had money income of $200,000 and over?", 16.0, [22]),
    ("H02", "What was the mean income of all households in 2023, in 2024 dollars?", 117500, [22]),
    ("H03", "How many households were there in the United States in 2022, in thousands?", 131400, [22]),
    ("H04", "What was the median income of households with a White alone householder in 2024?", 88010, [23, 8, 21, 51]),
    ("H05", "What percent of White alone households had income under $15,000 in 2024?", 6.0, [23]),
    ("H06", "What was the mean income of White alone, not Hispanic households in 2024?", 129800, [25]),
    ("H07", "How many Black alone households were there in 2024, in thousands?", 18590, [27, 21, 50, 51]),
    ("H08", "What was the margin of error of the 2024 median income of Black alone households?", 1244, [27, 21, 51]),
    ("H09", "What percent of Asian alone households had income of $200,000 and over in 2024?", 29.3, [29]),
    ("H10", "What was the mean income of Asian alone households in 2024?", 170300, [29]),
    ("H11", "What was the mean income of Hispanic households in 2024?", 99340, [33]),
    ("H12", "What was the median income of American Indian and Alaska Native alone households in 2024?", 59050, [31]),
    ("H13", "What was the mean logarithmic deviation of equivalence-adjusted income in 2024?", 0.626, [41]),
    ("H14", "What was the Theil index of equivalence-adjusted income in 2024?", 0.403, [41]),
    ("H15", "What share of equivalence-adjusted income did the highest quintile receive in 2023, in percent?", 50.4, [41, 36]),
    ("H16", "What were the median earnings in 2024 of Asian people with earnings?", 67310, [44]),
    ("H17", "What were the median earnings in 2023 of Black people with earnings?", 44210, [44]),
    ("H18", "What were the median earnings in 2023 of women who worked full-time, year-round?", 56670, [46, 44]),
    ("H19", "What was the median post-tax income in 2024 of family households with a female householder and no spouse present?", 55300, [50, 51]),
    ("H20", "What was the median post-tax income of married-couple households in 2024?", 108700, [50, 51]),
]

# A second held-out set, written after the H results had been seen and before the retrieval
# change was tried, and run once. Every answer is printed only on table pages (checked by hand).
FRESH = [
    ("F01", "What was household income at the 70th percentile in 2024?", 135000, [37]),
    ("F02", "What was household income at the 30th percentile in 2023, in 2024 dollars?", 49150, [37]),
    ("F03", "What was the ratio of household income at the 50th percentile to the 10th percentile in 2023?", 4.25, [37, 36]),
    ("F04", "What was the mean household income of the highest quintile in 2024?", 316100, [39]),
    ("F05", "What was the mean household income of the lowest quintile in 2023, in 2024 dollars?", 18100, [39]),
    ("F06", "What was the Theil index of household money income in 2023?", 0.429, [39]),
    ("F07", "What was the Atkinson index of household income with e=0.25 in 2024?", 0.105, [39]),
    ("F08", "In 1989, what share of equivalence-adjusted income did the highest quintile receive, in percent?", 45.3, [42]),
    ("F09", "What was the median income of Hispanic households in 2014, in 2024 dollars?", 54690, [34]),
    ("F10", "What was the median income of White alone households in 2011, in 2024 dollars?", 70320, [24]),
]

# A third set, written after the F results had been seen and before the continued-table
# summaries were tried, and run once. All ten sit in Table A-2, which runs over 14 rotated
# pages with the same title and columns; most ask for a row printed above the page's first
# group label (the group continues from the previous page), or for a group whose name differs
# from a neighbour's only by "or in combination". Values checked by hand against the page.
FRESH2 = [
    ("G01", "How many households of all races were there in 1980, in thousands?", 82370, [23]),
    ("G02", "What was the mean income of White alone households in 2005, in 2024 dollars?", 101200, [24]),
    ("G03", "What was the median income of White, not Hispanic households in 1998, in 2024 dollars?", 76620, [26]),
    ("G04", "What was the median income of Black alone or in combination households in 2012, in 2024 dollars?", 44550, [27]),
    ("G05", "How many Black alone households were there in 2003, in thousands?", 13630, [28]),
    ("G06", "What was the median income of Asian alone households in 2008, in 2024 dollars?", 92020, [30]),
    ("G07", "What was the median income of American Indian and Alaska Native alone households in 2015, in 2024 dollars?", 51430, [32]),
    ("G08", "What was the mean income of White alone, not Hispanic households in 2012, in 2024 dollars?", 102800, [25]),
    ("G09", "What was the median income of all households in 1970, in 2024 dollars?", 59040, [23, 38]),
    ("G10", "What was the median income of Asian alone or in combination households in 2010, in 2024 dollars?", 88210, [29]),
]
SET = sys.argv[4] if len(sys.argv) > 4 else "heldout"
if SET == "fresh":
    QUESTIONS = FRESH
elif SET == "fresh2":
    QUESTIONS = FRESH2
N_ROT = sum(1 for q in QUESTIONS if q[3][0] in ROTATED)


def printed(value: float, text: str) -> bool:
    return any(abs(n - value) < 1e-9 for n in numbers_in(text))


RESCORE = len(sys.argv) > 5 and sys.argv[5] == "rescore"
if RESCORE:
    saved = json.loads((out_dir / f"{SET}-results.json").read_text(encoding="utf-8"))
    doc_stats, answerer_name, rows = saved["document"], saved["answerer"], saved["rows"]
    pages_of = {qid: pages for qid, _, _, pages in QUESTIONS}
    for r in rows:
        pages = pages_of[r["qid"]]
        r["gold_pages"] = pages
        r["source_ok"] = bool(r["cited"]) and int(r["cited"][0].split()[0][1:]) in pages
        r["retrieved_ok"] = any(p in pages for p in r["retrieved_pages"])
    stage(f"rescored {len(rows)} saved rows against the current page lists")
else:
    pipeline = Pipeline(index_dir=index_dir)
    answerer_name = pipeline.answerer.name
    stage(f"pipeline ready: answerer={pipeline.answerer.name} describer={pipeline.describer.name} "
          f"embedder={pipeline.index.embedder.name}")
if not RESCORE:
    if pdf.name not in {d["source"] for d in pipeline.index.documents.values()}:
        started = time.time()
        report = pipeline.ingest(pdf)
        stage(f"ingested {report.pages} pages in {time.time() - started:.0f}s: {report.tables} tables, "
              f"{report.figures} figures, {report.llm_calls} model calls, cost {report.cost_usd}, "
              f"fallback descriptions {report.fallback_descriptions}")
    else:
        stage("already indexed, reused")
    doc_stats = next(d for d in pipeline.index.documents.values() if d["source"] == pdf.name)

    rows = []
    for mode in (MULTIMODAL, TEXT_ONLY):
        for qid, question, gold, pages in QUESTIONS:
            answer = pipeline.ask(question, mode=mode, fallback=False)
            cited = answer.sources
            rows.append({
                "mode": mode, "qid": qid, "question": question, "gold": gold, "gold_pages": pages,
                "rotated": pages[0] in ROTATED, "value": answer.value, "answer": answer.text,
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
(out_dir / f"{SET}-results.json").write_text(
    json.dumps({"document": doc_stats, "answerer": answerer_name, "rows": rows}, indent=2), encoding="utf-8")


def rate(selected, key):
    return f"{sum(r[key] for r in selected)}/{len(selected)}"


lines = [
    f"# Held-out table questions ({SET}): Census Bureau P60-286",
    "",
    f"{len(QUESTIONS)} questions written from the PDF's plain text and not used to tune anything. "
    f"Every answer is only in an appendix table; {N_ROT} are on pages rotated 90 degrees. "
    f"Answerer: `{answerer_name}`. A source is correct only when the cited page states "
    "this fact (pages checked by hand), not merely when it prints the same number.",
    "",
    f"Ingest: {doc_stats['tables']} tables, {doc_stats['figures']} figures, {doc_stats['texts']} passages; "
    f"parse {doc_stats['parse_seconds_per_page']:.2f} s/page; {doc_stats['llm_calls']} model calls.",
    "",
    "| Metric | Multimodal | Text-only baseline |",
    "| --- | --- | --- |",
]
for label, key, pick in [
    (f"Answer correct, all {len(QUESTIONS)}", "correct", lambda r: True),
    (f"Answer correct, rotated pages ({N_ROT})", "correct", lambda r: r["rotated"]),
    (f"Answer correct, upright pages ({len(QUESTIONS) - N_ROT})", "correct", lambda r: not r["rotated"]),
    ("Cited page states the fact", "source_ok", lambda r: True),
    ("A retrieved page states the fact", "retrieved_ok", lambda r: True),
]:
    cells = [rate([r for r in rows if r["mode"] == m and pick(r)], key) for m in (MULTIMODAL, TEXT_ONLY)]
    lines.append(f"| {label} | {cells[0]} | {cells[1]} |")
lines += ["", "| ID | Question | Gold | Pages | Multimodal | Text-only |", "| --- | --- | --- | --- | --- | --- |"]
by = {(r["mode"], r["qid"]): r for r in rows}
for qid, question, gold, pages in QUESTIONS:
    def cell(r):
        mark = ("ok" if r["correct"] else "miss") + ("" if r["source_ok"] else ", wrong source")
        return f"{(r['value'] or '(none)')[:40]} {mark}".replace("|", "/")
    lines.append(f"| {qid} | {question} | {gold} | {', '.join(map(str, pages))} | "
                 f"{cell(by[(MULTIMODAL, qid)])} | {cell(by[(TEXT_ONLY, qid)])} |")
(out_dir / f"{SET}-report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines[:14]), flush=True)
stage("saved " + str(out_dir / f"{SET}-report.md"))
