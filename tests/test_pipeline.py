"""End to end, offline: ingest the corpus, ask, check the answer and the source shown."""

import base64

import pandas as pd
import pytest

from mmrag import evaluate, samples
from mmrag.answer import ModelAnswerer, Evidence, OfflineAnswerer
from mmrag.describe import ModelDescriber, OfflineDescriber
from mmrag.embed import HashingEmbedder
from mmrag.llm import ClaudeClient, LLMError, cost_usd
from mmrag.models import FIGURE, TABLE, TEXT, Element, Usage
from mmrag.pipeline import MULTIMODAL, TEXT_ONLY, Pipeline, baseline_chunks
from mmrag.questions import QUESTIONS
from mmrag.store import Index, IndexMismatch


def test_ingest_reports_counts_time_and_zero_cost_offline(pipeline):
    report = pipeline.reports[samples.REPORT_FILE]
    assert (report.pages, report.tables, report.figures, report.scanned_pages) == (6, 4, 3, [6])
    assert report.parse_seconds_per_page > 0
    assert report.llm_calls == 0 and report.cost_per_page == 0.0


def test_originals_are_stored_and_linked_from_elements(pipeline):
    index = pipeline.index
    for element in index.elements.values():
        if element.kind == TABLE:
            assert (index.root / element.csv).exists()
            assert isinstance(index.load_frame(element), pd.DataFrame)
        if element.kind == FIGURE:
            assert index.load_image(element)[:4] == b"\x89PNG"
        assert index.pdf_path(element).exists()


def test_embedded_text_is_a_summary_but_evidence_is_the_whole_table(pipeline):
    element = next(e for e in pipeline.index.elements.values() if e.caption.startswith("Table 2: Fastener"))
    assert "185" not in element.summary  # the summary carries labels, not the numbers
    assert "| Impeller lock nut | M20 | 185 | Single pass |" in element.content
    assert len(pipeline.index.load_frame(element)) == len(samples.TORQUE)


@pytest.mark.parametrize(
    "question, value, page",
    [
        ("What was Norvane's net income in FY2025?", "164", 2),
        ("What is the maximum pressure of the HX-250 pump?", "10.0", 1),
        ("What torque should the impeller lock nut be tightened to?", "185", 2),
        ("How many employees did Norvane have in 2021?", "5,420", 5),
        ("What was total capital expenditure in FY2025?", "153.0", 6),
    ],
)
def test_table_questions_are_answered_with_the_right_cell_and_source(pipeline, question, value, page):
    answer = pipeline.ask(question)
    assert answer.value == value
    (source,) = answer.sources
    assert source.kind == TABLE and source.page == page


def test_chart_question_retrieves_the_figure_and_admits_it_cannot_read_it(pipeline):
    answer = pipeline.ask("What head does the HX-200 deliver at a flow of 40 m3/h?")
    assert any(hit.element.kind == FIGURE and hit.element.page == 3 for hit in answer.hits)
    assert any("cannot read" in warning for warning in answer.warnings)


def test_text_only_baseline_uses_blind_chunks_and_skips_the_scanned_page(pipeline, corpus):
    folder, _ = corpus
    chunks = baseline_chunks(folder / samples.REPORT_FILE)
    assert chunks and all(c.kind == TEXT for c in chunks)
    assert 6 not in {c.page for c in chunks}  # no text layer, no OCR: the page is invisible
    answer = pipeline.ask("What was total capital expenditure in FY2025?", mode=TEXT_ONLY)
    assert answer.mode == TEXT_ONLY and all(h.element.element_id.count("chunk") for h in answer.hits)
    assert "153.0" not in " ".join(h.element.content for h in answer.hits)


def test_reingesting_a_document_replaces_it(pipeline, corpus):
    folder, _ = corpus
    before = pipeline.index.counts()
    pipeline.ingest(folder / samples.MANUAL_FILE)
    assert pipeline.index.counts() == before


def test_index_refuses_a_different_embedder(pipeline):
    with pytest.raises(IndexMismatch):
        Index(pipeline.index.root, HashingEmbedder(dimensions=64))


def test_a_document_is_listed_only_once_fully_indexed(corpus, tmp_path, monkeypatch):
    folder, _ = corpus
    fresh = Pipeline(index_dir=tmp_path, embedder=HashingEmbedder(), describer=OfflineDescriber(),
                     answerer=OfflineAnswerer(), ocr=None)

    def die(chunks):
        raise KeyboardInterrupt  # the run stops between the multimodal index and the baseline

    monkeypatch.setattr(fresh.index, "add_baseline", die)
    with pytest.raises(KeyboardInterrupt):
        fresh.ingest(folder / samples.MANUAL_FILE)
    assert Index(tmp_path, HashingEmbedder()).documents == {}  # a resumed run will ingest it again


def test_evaluation_runs_and_table_fidelity_is_perfect(pipeline, corpus):
    _, truth = corpus
    results = evaluate.run(pipeline, truth=truth)
    assert results["table_fidelity"]["rate"] == 1.0
    multimodal, baseline = (results["modes"][m]["summary"] for m in (MULTIMODAL, TEXT_ONLY))
    assert multimodal["accuracy"]["n"] == baseline["accuracy"]["n"] == len(QUESTIONS) == 20
    assert multimodal["table_accuracy"]["rate"] > baseline["table_accuracy"]["rate"]
    report = evaluate.render_report(results)
    assert "No vision model was used" in report and "Table extraction fidelity" in report


# ------------------------------------------------------------------ model-backed components
def _evidence() -> list[Evidence]:
    table = Element("d-p001-table1", "d", "d.pdf", 1, TABLE, (0, 0, 1, 1),
                    "Table 1: Specs\n\n| Parameter | HX-250 |\n| --- | --- |\n| Max pressure (bar) | 10.0 |",
                    caption="Table 1: Specs")
    figure = Element("d-p002-figure1", "d", "d.pdf", 2, FIGURE, (0, 0, 1, 1), "Figure 1: Curve",
                     caption="Figure 1: Curve", summary="Line chart of head against flow.")
    frame = pd.DataFrame([["Max pressure (bar)", "10.0"]], columns=["Parameter", "HX-250"])
    return [Evidence("S1", table, frame=frame), Evidence("S2", figure, image=b"\x89PNG fake")]


def test_claude_answerer_sends_the_table_markdown_and_the_figure_image(fake_anthropic):
    client = fake_anthropic({"answer": "The HX-250 is rated to 10.0 bar.", "value": "10.0 bar",
                             "sources": ["S1"], "insufficient": False})
    answerer = ModelAnswerer(ClaudeClient(client=client, model="claude-opus-5-5", effort="medium"))
    answer = answerer.answer("What is the maximum pressure of the HX-250?", _evidence())

    request = client.requests[0]
    content = request["messages"][0]["content"]
    assert "| Max pressure (bar) | 10.0 |" in content[0]["text"] and content[0]["text"].startswith("[S1] d.pdf, page 1")
    image = next(block for block in content if block["type"] == "image")
    assert base64.standard_b64decode(image["source"]["data"]) == b"\x89PNG fake"
    assert content[-1]["text"].startswith("Question:")
    assert request["output_config"]["format"]["type"] == "json_schema"
    assert request["fallbacks"] == "default" and request["model"] == "claude-opus-5-5"

    assert answer.value == "10.0 bar" and answer.source_ids == ["d-p001-table1"]
    assert answer.cost_usd == pytest.approx((2000 * 4 + 100 * 20) / 1_000_000)


def test_claude_describer_looks_at_the_image_and_tracks_usage(fake_anthropic):
    client = fake_anthropic("Bar chart of quarterly revenue; Q3 ~365.")
    describer = ModelDescriber(ClaudeClient(client=client, model="claude-opus-5-5", use_fallbacks=False))
    element = _evidence()[1].element
    assert describer.describe(b"png", element, "Revenue rose each quarter.") == "Bar chart of quarterly revenue; Q3 ~365."
    content = client.requests[0]["messages"][0]["content"]
    assert content[0]["type"] == "image" and "Figure 1: Curve" in content[1]["text"]
    assert "fallbacks" not in client.requests[0]
    assert describer.usage.calls == 1 and describer.usage.input_tokens == 2000


def test_invalid_json_from_the_model_is_reported_not_swallowed(fake_anthropic):
    answerer = ModelAnswerer(ClaudeClient(client=fake_anthropic("not json"), model="claude-opus-5-5"))
    with pytest.raises(LLMError):
        answerer.answer("q", _evidence())


class _FailingAnswerer:
    name = "claude-opus-5-5"

    def answer(self, question, evidence):
        raise LLMError("Claude API credentials were rejected. Check ANTHROPIC_API_KEY.")


def test_a_failed_model_call_falls_back_visibly_when_asking_but_aborts_the_evaluation(pipeline, monkeypatch):
    monkeypatch.setattr(pipeline, "answerer", _FailingAnswerer())
    answer = pipeline.ask("What was Norvane's net income in FY2025?")
    assert answer.answerer.startswith("offline") and "offline fallback" in answer.warnings[0]
    # The evaluation must not score fallback answers under the model's name.
    with pytest.raises(LLMError):
        evaluate.run(pipeline)


class _FailingDescriber:
    name = "claude-opus-5-5"
    usage = Usage()

    def describe(self, png, element, context):
        raise LLMError("Claude API returned 404. Check the configured model id (MMRAG_MODEL).")


def test_failed_figure_descriptions_are_counted_and_reported(pipeline, corpus, monkeypatch):
    folder, _ = corpus
    monkeypatch.setattr(pipeline, "describer", _FailingDescriber())
    report = pipeline.ingest(folder / samples.MANUAL_FILE)
    assert report.fallback_descriptions == report.figures == 1
    figure = next(e for e in pipeline.index.elements.values() if e.kind == FIGURE and e.doc_id == report.doc_id)
    assert figure.described_by.startswith("offline")
    empty = {mode: {"summary": evaluate.summarize([]), "questions": []} for mode in (MULTIMODAL, TEXT_ONLY)}
    results = {"answerer": "claude-opus-5-5", "describer": "claude-opus-5-5", "ocr": "x", "embedder": "x",
               "top_k": 6, "documents": pipeline.index.documents, "modes": empty}
    assert "1 figure description(s) failed" in evaluate.render_report(results)


def test_cost_is_unknown_for_a_model_without_a_listed_price():
    assert cost_usd(Usage(1, 1000, 1000), "some-future-model") is None


def test_offline_answerer_returns_the_whole_row_when_no_column_matches():
    frame = pd.DataFrame([["E07", "Motor overtemperature", "Let motor cool"]], columns=["Code", "Meaning", "Action"])
    element = Element("m-p004-table1", "m", "m.pdf", 4, TABLE, (0, 0, 1, 1), "", caption="Table 4")
    answer = OfflineAnswerer().answer("What does error code E07 mean?", [Evidence("S1", element, frame=frame)])
    assert "Motor overtemperature" in answer.value
