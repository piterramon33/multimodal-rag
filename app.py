"""Streamlit app: ask questions of PDFs and see the page, table or figure behind each answer.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)  # index, samples and results are relative to the project, wherever it is launched from
sys.path.insert(0, str(ROOT / "src"))

from mmrag import evaluate  # noqa: E402
from mmrag.models import FIGURE, TABLE, Answer, Element  # noqa: E402
from mmrag.parse import render_page  # noqa: E402
from mmrag.pipeline import MULTIMODAL, TEXT_ONLY, Pipeline  # noqa: E402
from mmrag.samples import build_samples  # noqa: E402

SAMPLES = Path("data/samples")
RESULTS = Path("eval_results")
EXAMPLES = [
    "What was Norvane's net income in FY2025?",
    "What is the maximum pressure of the HX-250 pump?",
    "What torque should the impeller lock nut be tightened to?",
    "What share of employees work in Engineering?",
    "What was total capital expenditure in FY2025?",
]

st.set_page_config(page_title="Multimodal RAG for tables and images", page_icon="📊", layout="wide")


@st.cache_resource(show_spinner="Loading index and models…")
def get_pipeline() -> Pipeline:
    return Pipeline()


@st.cache_data(show_spinner=False)
def page_image(pdf: str, page: int, bbox: tuple[float, ...] | None, stamp: float) -> bytes:
    return render_page(pdf, page, bbox)


def show_original(pipeline: Pipeline, element: Element) -> None:
    """The original behind a source: the whole table, the figure image, or the passage."""
    if element.kind == TABLE:
        frame = pipeline.index.load_frame(element)
        if element.caption:
            st.caption(element.caption)
        st.dataframe(frame, hide_index=True, width="stretch")
        notes = []
        if element.from_ocr:
            notes.append("Transcribed from a scanned page by OCR: compare with the page image.")
        if element.parts > 1:
            notes.append(f"Part {element.part} of {element.parts}, split between rows.")
        if notes:
            st.caption(" ".join(notes))
    elif element.kind == FIGURE:
        image = pipeline.index.load_image(element)
        if image:
            st.image(image, caption=element.caption or None)
        st.caption(f"Description ({element.described_by}): {element.summary}")
    else:
        st.markdown(f"> {element.content[:1500]}")


def show_source(pipeline: Pipeline, element: Element, label: str, expanded: bool) -> None:
    title = f"{label} · {element.source} · page {element.page} · {element.kind}"
    if element.caption:
        title += f" · {element.caption}"
    with st.expander(title, expanded=expanded):
        left, right = st.columns([3, 2], gap="large")
        with left:
            show_original(pipeline, element)
        with right:
            pdf = pipeline.index.pdf_path(element)
            if pdf.exists():
                bbox = element.bbox if any(element.bbox) else None
                st.image(
                    page_image(str(pdf), element.page, bbox, pdf.stat().st_mtime),
                    caption=f"Page {element.page}" + (", source outlined in red" if bbox else ""),
                )


def show_answer(pipeline: Pipeline, answer: Answer, heading: str) -> None:
    st.subheader(heading)
    if answer.insufficient:
        st.warning(answer.text)
    else:
        st.markdown(f"#### {answer.text}")
    for warning in answer.warnings:
        st.info(warning)
    cost = "" if not answer.usage.calls else (
        f" · ${answer.cost_usd:.4f}" if answer.cost_usd is not None else " · cost unknown for this model"
    )
    st.caption(f"Answered by {answer.answerer} in {answer.seconds:.1f}s{cost}")

    cited = answer.sources
    cited_ids = {element.element_id for element in cited}
    if cited:
        st.markdown("**Sources used**")
        for number, element in enumerate(cited, start=1):
            show_source(pipeline, element, f"Source {number}", expanded=number == 1)
    others = [hit.element for hit in answer.hits if hit.element.element_id not in cited_ids]
    if others:
        st.markdown("**Other retrieved evidence**" if cited else "**Retrieved evidence**")
        for number, element in enumerate(others, start=1):
            show_source(pipeline, element, f"Retrieved {number}", expanded=False)


def sidebar(pipeline: Pipeline) -> tuple[int, bool]:
    with st.sidebar:
        st.header("Documents")
        counts = pipeline.index.counts()
        st.caption(
            f"{counts['documents']} documents · {counts['text']} passages · "
            f"{counts['table']} tables · {counts['figure']} figures"
        )
        for doc in pipeline.index.documents.values():
            scanned = f", {len(doc['scanned_pages'])} scanned" if doc["scanned_pages"] else ""
            st.markdown(f"**{doc['source']}**  \n{doc['pages']} pages{scanned} · "
                        f"{doc['tables']} tables · {doc['figures']} figures")

        uploads = st.file_uploader("Add PDFs", type="pdf", accept_multiple_files=True)
        if uploads and st.button("Ingest uploaded PDFs", type="primary"):
            folder = pipeline.index.root / "uploads"
            folder.mkdir(exist_ok=True)
            for upload in uploads:
                target = folder / upload.name
                target.write_bytes(upload.getvalue())
                with st.spinner(f"Parsing {upload.name}…"):
                    report = pipeline.ingest(target)
                for warning in report.warnings:
                    st.warning(warning)
            st.rerun()
        if st.button("Load the two sample documents"):
            with st.spinner("Generating and parsing the synthetic samples…"):
                truth = build_samples(SAMPLES)
                for name in truth["files"]:
                    pipeline.ingest(SAMPLES / name)
            st.rerun()

        st.header("Settings")
        k = st.slider("Sources to retrieve", 3, 10, 6)
        compare = st.checkbox("Compare with plain text-only RAG", value=False)

        st.header("Models")
        offline = pipeline.answerer.name.startswith("offline")
        st.markdown(
            f"- Answers: `{pipeline.answerer.name}`\n"
            f"- Figure descriptions: `{pipeline.describer.name}`\n"
            f"- OCR: `{getattr(pipeline.ocr, 'name', 'none')}`\n"
            f"- Embeddings: `{pipeline.index.embedder.name}`"
        )
        if offline:
            st.warning(
                "No model credentials found, so the app is running offline: tables are answered "
                "by cell lookup and charts cannot be read. Set ANTHROPIC_API_KEY or GEMINI_API_KEY and restart to "
                "use the vision model."
            )
    return k, compare


def tab_ask(pipeline: Pipeline, k: int, compare: bool) -> None:
    if not pipeline.index.elements:
        st.info("No documents yet. Add PDFs in the sidebar, or load the two sample documents.")
        return
    st.caption("Try: " + " · ".join(f"“{q}”" for q in EXAMPLES[:3]))
    with st.form("ask"):
        question = st.text_input("Question", placeholder="Ask about a number in a table or a chart…")
        submitted = st.form_submit_button("Ask", type="primary")
    if submitted and question.strip():
        with st.spinner("Retrieving and answering…"):
            st.session_state["answers"] = {
                MULTIMODAL: pipeline.ask(question, k=k, mode=MULTIMODAL),
                **({TEXT_ONLY: pipeline.ask(question, k=k, mode=TEXT_ONLY)} if compare else {}),
            }
    answers = st.session_state.get("answers")
    if not answers:
        return
    if TEXT_ONLY in answers:
        left, right = st.columns(2, gap="large")
        with left:
            show_answer(pipeline, answers[MULTIMODAL], "Multimodal")
        with right:
            show_answer(pipeline, answers[TEXT_ONLY], "Text-only baseline")
    else:
        show_answer(pipeline, answers[MULTIMODAL], "Answer")


def tab_library(pipeline: Pipeline) -> None:
    elements = list(pipeline.index.elements.values())
    if not elements:
        st.info("Nothing indexed yet.")
        return
    left, right = st.columns(2)
    source = left.selectbox("Document", sorted({e.source for e in elements}))
    kinds = right.multiselect("Show", [TABLE, FIGURE, "text"], default=[TABLE, FIGURE])
    for element in elements:
        if element.source == source and element.kind in kinds:
            show_source(pipeline, element, element.element_id.rsplit("-", 1)[-1], expanded=False)


def tab_evaluation(pipeline: Pipeline, k: int) -> None:
    st.markdown(
        "Twenty questions over the two synthetic sample documents, answered by the multimodal "
        "pipeline and by a plain text-only baseline. Gold answers come from the same constants "
        "that generate the PDFs."
    )
    offline = pipeline.answerer.name.startswith("offline")
    note = "No model calls; takes a few seconds." if offline else (
        "This calls the model API about 40 times for answers, plus figure descriptions."
    )
    if st.button("Run the evaluation now"):
        with st.spinner("Ingesting samples and answering 20 questions twice…"):
            truth = build_samples(SAMPLES)
            for name in truth["files"]:
                pipeline.ingest(SAMPLES / name)
            evaluate.save(evaluate.run(pipeline, k=k, truth=truth), pipeline, RESULTS)
    st.caption(note)
    reports = sorted(RESULTS.glob("results-*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not reports:
        st.info("No evaluation results yet.")
        return
    chosen = st.selectbox("Run", reports, format_func=lambda p: p.stem.removeprefix("results-"))
    st.markdown(evaluate.render_report(json.loads(chosen.read_text(encoding="utf-8"))))


def main() -> None:
    st.title("Multimodal RAG for tables and images")
    pipeline = get_pipeline()
    k, compare = sidebar(pipeline)
    ask, library, evaluation = st.tabs(["Ask", "Library", "Evaluation"])
    with ask:
        tab_ask(pipeline, k, compare)
    with library:
        tab_library(pipeline)
    with evaluation:
        tab_evaluation(pipeline, k)


main()
