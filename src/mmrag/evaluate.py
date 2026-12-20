"""Evaluation: the 20 questions, run through the multimodal pipeline and the text-only baseline.

Metrics
    accuracy            answer correct (numbers within the question's tolerance, phrases by match)
    table accuracy      accuracy over table questions, including tables on scanned pages
    number exact match  first number in the answer equals the gold value exactly; counted over
                        numeric questions whose value is printed or computed, not estimated
    source correctness  the first cited source is on a page that holds the answer
    retrieval hit       a source on the right page was retrieved at all
    answer in evidence  the gold number is present in the evidence handed to the answerer
    parse time, cost    from the ingest reports

``answer in evidence`` does not depend on which answerer is used, so it is the fairest
single comparison between the two pipelines when no model is configured.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .models import FIGURE, Answer
from .pipeline import MULTIMODAL, TEXT_ONLY, Pipeline
from .questions import QUESTIONS, Question
from .tables import clean_rows
from .text import numbers_in

MODES = (MULTIMODAL, TEXT_ONLY)


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def score(question: Question, answer: Answer) -> dict[str, Any]:
    """Score one answer against its gold value and gold source pages."""
    gold_pages = set(question.sources)
    cited = answer.sources
    retrieved = [hit.element for hit in answer.hits]
    evidence_text = "\n".join(
        (e.summary if e.kind == FIGURE else e.content) for e in retrieved
    )
    result: dict[str, Any] = {
        "correct": False,
        "exact": None,
        "source_ok": bool(cited) and (cited[0].source, cited[0].page) in gold_pages,
        "source_kind_ok": bool(cited) and (cited[0].source, cited[0].page) in gold_pages
        and cited[0].kind == question.kind,
        "retrieved_ok": any((e.source, e.page) in gold_pages for e in retrieved),
        "in_evidence": None,
    }
    if question.numeric:
        gold = float(question.answer)
        found = numbers_in(answer.value)
        result["correct"] = any(abs(n - gold) <= question.tolerance + 1e-9 for n in found)
        if question.tolerance == 0:
            result["exact"] = bool(found) and abs(found[0] - gold) < 1e-9
        # Only meaningful for printed values: a tolerance band would match unrelated numbers.
        if question.tolerance == 0:
            result["in_evidence"] = any(abs(n - gold) < 1e-9 for n in numbers_in(evidence_text))
    else:
        said = _norm(answer.value or answer.text)
        golds = [_norm(str(question.answer)), *(_norm(a) for a in question.aliases)]
        result["correct"] = any(g and g in said for g in golds)
        result["in_evidence"] = any(g and g in _norm(evidence_text) for g in golds)
    return result


def _rate(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    values = [row[key] for row in rows if row.get(key) is not None]
    return {"n": len(values), "hits": sum(bool(v) for v in values),
            "rate": round(sum(bool(v) for v in values) / len(values), 3) if values else None}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tables = [r for r in rows if r["category"] in ("table", "scanned")]
    summary = {
        "accuracy": _rate(rows, "correct"),
        "table_accuracy": _rate(tables, "correct"),
        "number_exact_match": _rate(rows, "exact"),
        "source_correctness": _rate(rows, "source_ok"),
        "retrieval_hit": _rate(rows, "retrieved_ok"),
        "answer_in_evidence": _rate(rows, "in_evidence"),
        "by_category": {
            category: _rate([r for r in rows if r["category"] == category], "correct")
            for category in ("table", "chart", "scanned", "text")
        },
        "seconds_per_question": round(sum(r["seconds"] for r in rows) / max(len(rows), 1), 2),
    }
    costs = [r["cost_usd"] for r in rows]
    summary["cost_per_question_usd"] = (
        None if any(c is None for c in costs) else round(sum(costs) / max(len(costs), 1), 5)
    )
    return summary


def table_fidelity(pipeline: Pipeline, truth: dict[str, Any]) -> dict[str, Any]:
    """Compare every parsed table with the table that was drawn, cell by cell.

    This is the automated version of checking numbers against the table by hand: it tells
    you whether a wrong answer could be the parser's fault before any model is involved.
    """
    report: list[dict[str, Any]] = []
    for expected in truth["tables"]:
        want = clean_rows([expected["header"], *expected["rows"]])
        candidates = [
            e for e in pipeline.index.elements.values()
            if e.kind == "table" and e.source == expected["doc"] and e.page == expected["page"]
        ]
        best = {"matched": 0, "element": None}
        for element in candidates:
            frame = pipeline.index.load_frame(element)
            got = clean_rows([list(frame.columns), *frame.values.tolist()])
            matched = sum(
                1
                for r, row in enumerate(want)
                for c, cell in enumerate(row)
                if r < len(got) and c < len(got[r]) and _norm(got[r][c]) == _norm(cell)
            )
            if matched > best["matched"]:
                best = {"matched": matched, "element": element.element_id}
        total = sum(len(row) for row in want)
        report.append({
            "doc": expected["doc"], "page": expected["page"], "caption": expected["caption"],
            "style": expected["style"], "cells": total, "matched": best["matched"],
            "element": best["element"],
        })
    cells, matched = sum(r["cells"] for r in report), sum(r["matched"] for r in report)
    return {"cells": cells, "matched": matched, "rate": round(matched / cells, 4) if cells else None,
            "tables": report}


def run(pipeline: Pipeline, questions: list[Question] | None = None, k: int = 6,
        truth: dict[str, Any] | None = None) -> dict[str, Any]:
    questions = questions or QUESTIONS
    results: dict[str, Any] = {
        "answerer": pipeline.answerer.name,
        "describer": pipeline.describer.name,
        "ocr": getattr(pipeline.ocr, "name", "none"),
        "embedder": pipeline.index.embedder.name,
        "top_k": k,
        "documents": pipeline.index.documents,
        "modes": {},
    }
    for mode in MODES:
        rows: list[dict[str, Any]] = []
        for question in questions:
            # No fallback: a failed model call must stop the run, not be scored as the model's answer.
            answer = pipeline.ask(question.question, k=k, mode=mode, fallback=False)
            cited = answer.sources
            rows.append({
                "answerer": answer.answerer,
                "qid": question.qid, "category": question.category, "question": question.question,
                "gold": question.answer, "unit": question.unit, "tolerance": question.tolerance,
                "note": question.note, "value": answer.value, "answer": answer.text,
                "insufficient": answer.insufficient,
                "cited": [f"{e.source} p{e.page} {e.kind}" for e in cited],
                "cited_ids": [e.element_id for e in cited],
                "gold_sources": [f"{f} p{p}" for f, p in question.sources],
                "seconds": round(answer.seconds, 2), "cost_usd": answer.cost_usd if answer.usage.calls else 0.0,
                **score(question, answer),
            })
        results["modes"][mode] = {"summary": summarize(rows), "questions": rows}
    if truth is not None:
        results["table_fidelity"] = table_fidelity(pipeline, truth)
    return results


# ---------------------------------------------------------------------- reports
def _cell(rate: dict[str, Any]) -> str:
    return "n/a" if rate["rate"] is None else f"{rate['hits']}/{rate['n']} ({rate['rate']:.0%})"


def render_report(results: dict[str, Any]) -> str:
    """Markdown report of one evaluation run."""
    mm, base = (results["modes"][m]["summary"] for m in MODES)
    offline = results["answerer"].startswith("offline")
    lines = [
        "# Evaluation report",
        "",
        f"- Answerer: **{results['answerer']}**",
        f"- Figure descriptions: **{results['describer']}**",
        f"- OCR for scanned pages: **{results['ocr']}**",
        f"- Embedder: {results['embedder']}, top-k = {results['top_k']}",
        "",
    ]
    if offline:
        lines += [
            "> **No vision model was used in this run.** Answers come from the model-free fallback",
            "> (table cell lookup for the multimodal pipeline, nearest-number matching for text).",
            "> Charts were not read, so chart questions cannot be answered, and the accuracy gap",
            "> between the pipelines is partly an artefact of the fallback. Treat *answer in evidence*,",
            "> *retrieval hit* and *source correctness* as the meaningful comparison here, and rerun",
            "> with a Claude or Gemini API key for accuracy and cost figures.",
            "",
        ]
    lines += [
        "## Multimodal RAG vs plain text-only RAG",
        "",
        "| Metric | Multimodal | Text-only baseline |",
        "| --- | --- | --- |",
        f"| Accuracy, all 20 questions | {_cell(mm['accuracy'])} | {_cell(base['accuracy'])} |",
        f"| Table question accuracy | {_cell(mm['table_accuracy'])} | {_cell(base['table_accuracy'])} |",
        f"| Number exact match | {_cell(mm['number_exact_match'])} | {_cell(base['number_exact_match'])} |",
        f"| Source correctness | {_cell(mm['source_correctness'])} | {_cell(base['source_correctness'])} |",
        f"| Retrieval hit (right page retrieved) | {_cell(mm['retrieval_hit'])} | {_cell(base['retrieval_hit'])} |",
        f"| Answer present in evidence | {_cell(mm['answer_in_evidence'])} | {_cell(base['answer_in_evidence'])} |",
    ]
    for category in ("table", "chart", "scanned", "text"):
        lines.append(
            f"| Accuracy: {category} questions | {_cell(mm['by_category'][category])} "
            f"| {_cell(base['by_category'][category])} |"
        )

    def money(value: float | None) -> str:
        return "unknown model price" if value is None else f"${value:.4f}"

    lines += [
        f"| Seconds per question | {mm['seconds_per_question']} | {base['seconds_per_question']} |",
        f"| Cost per question | {money(mm['cost_per_question_usd'])} | {money(base['cost_per_question_usd'])} |",
        "",
        "## Parse time and cost per page",
        "",
        "| Document | Pages | Scanned | Tables | Figures | Parse s/page | Describe s | Model calls | Cost/page |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for doc in results["documents"].values():
        cost = doc.get("cost_per_page")
        lines.append(
            f"| {doc['source']} | {doc['pages']} | {len(doc['scanned_pages'])} | {doc['tables']} | "
            f"{doc['figures']} | {doc['parse_seconds_per_page']:.2f} | {doc['describe_seconds']:.1f} | "
            f"{doc['llm_calls']} | {'unknown' if cost is None else f'${cost:.4f}'} |"
        )
    if offline:
        lines += ["", "Cost per page is $0 because no model was called. It is not a measurement of the vision pipeline."]
    failed = sum(doc.get("fallback_descriptions", 0) for doc in results["documents"].values())
    if failed:
        lines += ["", f"**{failed} figure description(s) failed with the configured describer and fell back "
                      "to the offline description.** Chart results and cost per page are affected; "
                      "fix the cause and ingest again."]

    fidelity = results.get("table_fidelity")
    if fidelity:
        lines += [
            "",
            "## Table extraction fidelity (parsed cells vs the cells that were drawn)",
            "",
            f"Overall: **{fidelity['matched']}/{fidelity['cells']}** cells identical "
            f"({fidelity['rate']:.1%}).",
            "",
            "| Document | Page | Table | Style | Cells matched |",
            "| --- | --- | --- | --- | --- |",
        ]
        for table in fidelity["tables"]:
            lines.append(
                f"| {table['doc']} | {table['page']} | {table['caption']} | {table['style']} | "
                f"{table['matched']}/{table['cells']} |"
            )

    lines += ["", "## Per question", "",
              "| ID | Question | Gold | Multimodal | ok | src | Text-only | ok | src |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    mark = lambda flag: "yes" if flag else "no"  # noqa: E731
    baseline_rows = {r["qid"]: r for r in results["modes"][TEXT_ONLY]["questions"]}
    for row in results["modes"][MULTIMODAL]["questions"]:
        other = baseline_rows[row["qid"]]
        gold = f"{row['gold']} {row['unit']}".strip() + (f" (±{row['tolerance']})" if row["tolerance"] else "")
        show = lambda r: (r["value"] or "(none)").replace("|", "/")[:60]  # noqa: E731
        lines.append(
            f"| {row['qid']} | {row['question']} | {gold} | {show(row)} | {mark(row['correct'])} | "
            f"{mark(row['source_ok'])} | {show(other)} | {mark(other['correct'])} | {mark(other['source_ok'])} |"
        )
    return "\n".join(lines) + "\n"


def render_hand_check(results: dict[str, Any], pipeline: Pipeline) -> str:
    """A worksheet for checking each answer against its source by eye."""
    lines = [
        "# Hand-check worksheet",
        "",
        "For each question: open the cited page, find the value, and tick the box if the answer",
        "matches what is printed. The cited original is reproduced below each question.",
        "",
    ]
    for row in results["modes"][MULTIMODAL]["questions"]:
        lines += [
            f"## {row['qid']}. {row['question']}",
            "",
            f"- System answer: **{row['value'] or '(none)'}**",
            f"- Expected: {row['gold']} {row['unit']}".rstrip(),
            f"- Cited: {', '.join(row['cited']) or '(nothing cited)'}",
            "- [ ] Checked against the document by hand",
            "",
        ]
        for element_id in row["cited_ids"][:1]:
            element = pipeline.index.elements.get(element_id)
            if element is None:
                continue
            if element.kind == FIGURE:
                lines += [f"Figure image: `{element.image}`", "", f"> {element.summary}", ""]
            else:
                lines += [element.content, ""]
    return "\n".join(lines) + "\n"


def save(results: dict[str, Any], pipeline: Pipeline, out_dir: str | Path) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    def slug(text: str) -> str:
        return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")

    answerer = "offline" if results["answerer"].startswith("offline") else slug(results["answerer"])
    # The embedder is part of the name so runs with different embedders do not overwrite each other.
    tag = f"{answerer}-{slug(results['embedder'])}"
    paths = {
        "results": out / f"results-{tag}.json",
        "report": out / f"report-{tag}.md",
        "hand_check": out / f"hand-check-{tag}.md",
    }
    paths["results"].write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    paths["report"].write_text(render_report(results), encoding="utf-8")
    paths["hand_check"].write_text(render_hand_check(results, pipeline), encoding="utf-8")
    return paths
