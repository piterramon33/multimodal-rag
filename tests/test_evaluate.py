from mmrag import samples
from mmrag.evaluate import MODES, save, score, summarize
from mmrag.models import FIGURE, TABLE, Answer, Element, Hit
from mmrag.questions import QUESTIONS, Question


def _answer(value: str, page: int, kind: str = TABLE, source: str = samples.REPORT_FILE, content: str = "") -> Answer:
    element = Element("e1", "d", source, page, kind, (0, 0, 1, 1), content, summary=content)
    return Answer(question="q", text=value, value=value, source_ids=["e1"], hits=[Hit(element, 1.0)])


def _question(qid: str) -> Question:
    return next(q for q in QUESTIONS if q.qid == qid)


def test_gold_answers_come_from_the_generator_constants():
    by_id = {q.qid: q for q in QUESTIONS}
    assert by_id["T01"].answer == 164 and by_id["T11"].answer == 223 - 191
    assert by_id["C05"].answer == samples.pump_head("HX-200", 40) == 18.0
    assert sum(samples.QUARTERLY_REVENUE.values()) == samples.INCOME["Revenue"][-1]
    assert {q.category for q in QUESTIONS} == {"table", "chart", "scanned", "text"}


def test_printed_numbers_must_match_exactly():
    question = _question("T01")
    right = score(question, _answer("164 USD millions", 2, content="| Net income | 118 | 139 | 164 |"))
    assert right["correct"] and right["exact"] and right["source_ok"] and right["in_evidence"]
    wrong = score(question, _answer("163", 2))
    assert not wrong["correct"] and wrong["exact"] is False


def test_year_in_the_answer_is_not_mistaken_for_the_value():
    assert score(_question("T02"), _answer("FY2024: 496", 2))["exact"]


def test_chart_estimates_are_scored_within_tolerance_and_excluded_from_exact_match():
    question = _question("C01")  # gold 365 +/- 12
    near = score(question, _answer("about 370", 4, FIGURE))
    assert near["correct"] and near["exact"] is None and near["source_kind_ok"]
    assert not score(question, _answer("340", 4, FIGURE))["correct"]


def test_phrase_answers_accept_aliases():
    question = _question("T04")
    assert score(question, _answer("Asia Pacific", 3))["correct"]
    assert not score(question, _answer("EMEA", 3))["correct"]


def test_citing_the_wrong_page_fails_source_correctness_even_with_the_right_number():
    result = score(_question("T02"), _answer("496", 5))
    assert result["correct"] and not result["source_ok"]


def test_runs_with_different_embedders_do_not_overwrite_each_other(tmp_path):
    results = {"answerer": "offline (table lookup, no model)", "describer": "x", "ocr": "x", "top_k": 6, "documents": {},
               "modes": {mode: {"summary": summarize([]), "questions": []} for mode in MODES}}
    for embedder in ("hashing-512", "all-MiniLM-L6-v2"):
        save({**results, "embedder": embedder}, None, tmp_path)
    assert {p.name for p in tmp_path.glob("report-*.md")} == {
        "report-offline-hashing-512.md", "report-offline-all-minilm-l6-v2.md"}
