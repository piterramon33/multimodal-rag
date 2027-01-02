# Multimodal RAG for tables and images

[![CI](https://github.com/piterramon33/multimodal-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/piterramon33/multimodal-rag/actions/workflows/ci.yml)

A RAG system for PDFs whose answers live in tables, charts and images (annual reports,
manuals). It answers questions that depend on a number inside a table or a figure and shows
the page, table or figure it used.

Plain RAG flattens each page to a text blob and cuts it into fixed-size chunks. A table
becomes a stream of numbers with no row or column, a chart becomes nothing at all, and a
scanned page is invisible. This project keeps the structure instead.

## How it works

```
PDF page ──► parse ──► text passages ─────────────────────────────► embed ─┐
                  ├──► tables (whole, Markdown + CSV) ─► summary ─► embed ─┤
                  ├──► figures (PNG crop) ─► vision description ─► embed ─┤   Chroma
                  └──► scanned page ─► OCR ─► tables / text ──────► embed ─┘
                                                                           │
question ─► retrieve (dense + lexical) ─► load the ORIGINAL table / image ─┘
         ─► vision model answers from originals ─► answer + sources shown on the page
```

1. **Parse into text, tables and images** (`parse.py`, PyMuPDF). Ruled tables come from
   `find_tables`. Figures are raster images plus clusters of vector drawings, so charts
   drawn as paths are found too. Borderless tables are rebuilt from word positions
   (`layout.py`). Text that sits inside a table or figure is not repeated as a passage.
2. **Tables stay whole** (`tables.py`). One table is one retrieval unit, stored as Markdown
   and CSV. A table too large for one passage is split only between rows, with the header
   repeated on every part. When one table stacks several groups under one header (a row
   such as "WHITE ALONE" with no values), a leading `Group` column names each row's group,
   carried over from the previous page when a page continues the table.
3. **A vision model describes each chart and image** (`describe.py`, Claude or Gemini).
4. **What is embedded is short text; what it links to is the original** (`store.py`). Table
   summaries (caption, column names, row labels), figure descriptions and passages go into
   Chroma. Each vector carries the id of the original CSV or PNG kept beside the index.
5. **At question time the original goes to the model** (`answer.py`): the whole table as
   Markdown, the figure as an image. Retrieval fuses dense similarity with a lexical ranking,
   because cell questions are made of exact labels such as `HX-250` or `FY2024`. The top two
   lexical hits and the top dense hit always make the final six; the other slots go by
   reciprocal-rank fusion (see "Retrieval" below).
6. **Sources are shown** (`app.py`): the original table or figure, next to the page render
   with the source outlined.
7. **Scanned pages go through OCR** (`ocr.py`): local RapidOCR, or vision-model
   transcription. The same layout code rebuilds their tables.

## Quick start

```powershell
uv venv --python 3.13
uv pip install -e ".[llm,gemini,ocr,dev]"
.venv\Scripts\mmrag make-samples          # writes two synthetic PDFs to data\samples
.venv\Scripts\mmrag ingest data\samples\norvane_annual_report_2025.pdf data\samples\hx_series_pump_manual.pdf
.venv\Scripts\mmrag ask "What torque should the impeller lock nut be tightened to?"
.venv\Scripts\streamlit run app.py
```

Run the evaluation and the tests:

```powershell
.venv\Scripts\mmrag eval                  # 20 questions, multimodal vs text-only baseline
.venv\Scripts\python -m pytest
```

### With and without a vision model

Set `ANTHROPIC_API_KEY` to use Claude (`claude-opus-5-5` by default; change it with
`MMRAG_MODEL`). Figure descriptions, answers and optionally scanned-page transcription then
go through the model, and costs are tracked from the API's token counts. Refusal fallbacks
are enabled by default (`MMRAG_FALLBACKS=off` disables them). See `.env.example`.

Or set `GEMINI_API_KEY` to use Gemini (`gemini-3.5-flash-lite` by default) through Google's
OpenAI-compatible endpoint. With both keys set Claude is used; `MMRAG_LLM=gemini` or
`mmrag --llm gemini` picks Gemini. On Gemini's free tier Google may use what you send to
improve its products, so do not send confidential PDFs that way.

Without credentials everything still runs, offline and for free, with honest limits:

| | With a vision model | Offline |
| --- | --- | --- |
| Figure descriptions | written from the image | caption + text printed on the figure |
| Reading a value off a chart | yes | **no** |
| Table questions | model reads the whole table | cell lookup by row and column label |
| Scanned pages | RapidOCR or vision transcription | RapidOCR |

## Evaluation

`mmrag eval` builds the corpus, ingests it, and asks 20 questions twice: once through the
multimodal pipeline and once through a plain text-only baseline (per-page text blob, 900
character chunks, no OCR). Gold answers are computed from the same constants that generate
the PDFs (`samples.py`, `questions.py`), so they cannot drift from the documents.

The corpus is synthetic and says so on every page: an annual report for a fictional company
and a pump service manual, covering ruled tables, borderless tables, a 28-row table, raster
charts with no data labels, a vector chart, a pie chart with printed labels, and a scanned
page.

Metrics: table question accuracy, number exact match, source correctness, parse time and
cost per page, plus retrieval hit rate and whether the gold number is present in the
evidence handed to the answerer.

### Results with a vision model (Claude and Gemini)

Two runs, each using one model for figure descriptions and answers, with MiniLM embeddings
and RapidOCR: `claude-opus-5-5` (effort `medium`) on 2026-12-24 and `gemini-3.5-flash-lite`,
rerun on 2027-01-01 with the current retrieval and table parsing, on a freshly built index. The Claude run used the earlier
retrieval (plain fusion) and was not repeated, since it costs money. Within a run both pipelines used
the same model, so the difference comes from what each one retrieves and hands it. Full output:
`eval_results/report-claude-opus-5-5-all-minilm-l6-v2.md` and
`eval_results/report-gemini-3-5-flash-lite-all-minilm-l6-v2.md`.

| Metric | Multimodal, Claude | Text-only, Claude | Multimodal, Gemini | Text-only, Gemini |
| --- | --- | --- | --- | --- |
| Accuracy, all 20 questions | 20/20 | 15/20 | 20/20 | 15/20 |
| Table question accuracy (incl. scanned) | 14/14 | 12/14 | 14/14 | 12/14 |
| Chart questions | 5/5 | 2/5 | 5/5 | 2/5 |
| Scanned-page questions | 2/2 | 0/2 | 2/2 | 0/2 |
| Number exact match | 15/15 | 12/15 | 15/15 | 12/15 |
| Source correctness | 20/20 | 18/20 | 20/20 | 17/20 |
| Right page retrieved | 20/20 | 18/20 | 20/20 | 18/20 |
| Seconds per question | 5.0 | 3.4 | 3.3 | 2.8 |
| Cost per question | $0.014 | $0.011 | $0.0012 | $0.0006 |
| Cost per page ingested (figure descriptions) | about $0.005 | none | about $0.0003 | none |

Costs are list prices (Gemini: paid tier; on its free tier the run cost nothing). The whole
Claude run cost $0.55, the Gemini run about $0.04. Seconds per question depend heavily on the
machine, which was overloaded during the first Gemini run (12.6 s and 22.5 s then). Over
the three Gemini runs (2026-12-22/23, 2026-12-31, 2027-01-01) the multimodal side scored
20/20 each time; the baseline scored 14 or 15 of 20, with 17 or 18 sources right.

How to read this:

- **Charts are where the image matters.** Both models read values that exist only in the
  pictures: a bar with no label (365), a point on a pump curve (18 m), a pie share (38%).
  Claude marked its estimates as such ("~365", "~18 m"). For those, the baseline answered
  "not in the sources" rather than guessing. Its chart hits are the line chart, whose data
  labels are vector text inside the PDF, and the highest quarter, inferred from the sentence
  "revenue rose in each quarter".
- **On ruled and borderless tables the baseline also scored 12/12.** With a capable model,
  the numbers in flattened page text are enough for these small tables. The multimodal side
  adds exact citations to the table and the scanned page, which the baseline cannot see.
- **The two models land on the same answers here.** The questions are too few and too easy
  to separate them; the difference that shows is cost (about 12x) and speed.
- One question (T11) needs a subtraction, so its answer is not printed anywhere; both models
  computed it correctly.
- **Everything is synthetic and small:** two PDFs written alongside the parser, 20 questions.
  Treat these as a working demonstration, not a benchmark.

### Real document: U.S. Census Bureau report

To check the system outside its own synthetic corpus, it was run on *Income in the United
States: 2024* (U.S. Census Bureau, P60-286, September 2025): 58 pages, 5 charts, about 30
pages of appendix tables, public domain. Twelve questions were written with answers read from
the PDF. Nine of the answers also appear in the prose or are printed on a chart; three appear
only in appendix tables. A source counts as correct only when the cited page prints the
answer. Model: `gemini-3.5-flash-lite`. The PDF is not in the repository;
`scripts/real_doc_eval.py` names its URL and reruns the test.

| Metric | Multimodal, first run | Multimodal, after the parser fix | Text-only baseline |
| --- | --- | --- | --- |
| Correct, all 12 questions | 10/12 | **12/12** | 11/12 |
| Correct, appendix-table-only answers | 1/3 | **3/3** | 2/3 |
| Cited page prints the answer | 10/12 | **12/12** | 11/12 |
| A retrieved page prints the answer | 12/12 | 12/12 | 12/12 |

Ingest cost under one cent (9 figure descriptions) and took 15 minutes on this machine.
Reports: `eval_results/real-doc/report-before-fix.md` and `report-after-fix.md`.

**What the first run found.** The multimodal pipeline lost to the plain-text baseline on the
appendix tables. Those tables have column rules but no line between data rows, so PyMuPDF's
`find_tables` returned the whole table body as one row, every cell a stack of 30 values
(`59,270 59,870 59,440 …`), and the model could not tell which value belonged to which row.
Their three-level headers ("2024" → "Median income" → "Estimate | Margin of error") also came
out as columns named `col_3`. Plain text kept the reading order, so the baseline did better.
The synthetic corpus never showed this: every table there is fully ruled with one-line headers.

**The fix** (`parse.py`, `tables.py`): a row that holds several stacked rows is rebuilt from
word positions, one row per printed line, each word placed in the column whose rules contain
it; superscript footnote markers are dropped by font size, so "2024" with footnote 2 no longer
reads "20242"; spanning headers are folded into one name per column ("2024 Median income
(dollars) Margin of error¹ (±)"). With that, the multimodal pipeline answered all three
table-only questions and cited the right table each time.

**Rotated pages.** Checking every table in the report, not just the ones the 12 questions
touch, showed the fix had missed half of them: 17 of the 33 ruled tables still had cells
holding several stacked values. Sixteen are the landscape tables, on pages rotated 90 degrees
(22–35, 41, 42), which came out one character per row. PyMuPDF returns those tables' boxes as the page is displayed, but text,
image and drawing positions in the unrotated page, so the rebuilt rows read characters in
the wrong direction, and the tables' own text was indexed a second time as loose passages.
Every position is now turned into displayed coordinates first. The fix also tightened the
earlier heuristics: only cells holding a column of numbers are rebuilt (a row with wrapped
text stays one row), a footnote marker is recognised by touching the word it marks rather
than by font size alone (a whole column in smaller type is kept; "m" with a raised 2 reads
"m²"), and a row of values with no label is not mistaken for a header.

| Census tables, ruled (33) | Before | After |
| --- | --- | --- |
| Tables with cells holding several stacked values | 17 | **0** |

**Held-out questions.** To test the rotated tables without tuning to them, 20 more questions
were written after the fix, all answerable only from appendix tables, 15 of them on rotated
pages (`scripts/real_doc_heldout.py`). Nothing was changed after seeing their results.

| Held-out (20) | Multimodal | Text-only baseline |
| --- | --- | --- |
| Correct, all 20 | **17/20** | 2/20 |
| Correct, rotated pages (15) | **12/15** | 1/15 |
| Correct, upright pages (5) | **5/5** | 1/5 |
| Cited page states the fact | **17/20** | 5/20 |
| A retrieved page states the fact | 18/20 | 14/20 |

The three misses are retrieval misses, not reading errors: the model was not handed the
table part with the answer and said the sources did not contain it, rather than guessing.
Two of them (2023 mean income, 2022 household count, both in the "ALL RACES" block of
Table A-2) ask for a year other than the latest, and the third asks for a mean where the
prose gives only the median. On the same rebuilt index the original 12 questions scored
11/12 for both pipelines: the multimodal miss is R01 (2024 median household income), whose
sentence sits in the report's "Highlights" box; its top six passages scored within 0.002 of
each other and none held the sentence. It was answered correctly on the previous index.
Reports: `eval_results/real-doc/heldout-report.md` and `report-after-rotation-fix.md`.

### Retrieval

**What was wrong.** An offline check, with no model calls, ranks the element holding each
answer (`scripts/retrieval_check.py`). On the Census questions the lexical ranking almost
always has it near the top, while the dense ranking (MiniLM) often misses it entirely. Plain
reciprocal-rank fusion weighs the two equally, so a lexical hit that the dense side never
saw sinks: R01 went from lexical rank 1 to fused rank 6, the last slot sent to the model, and
H11 from 2 to 15. Separately, H03's column header "Number (thou-sands)" holds a soft hyphen
(U+00AD, shown here as "-"), which split the word, so "thousands" matched nothing.

**The change** (`store.py`, `tables.py`). The top two lexical hits and the top dense hit
always make the final six, and the rest go by fused score. Soft hyphens are removed from
table cells, passages and the baseline's chunks. The rule was picked among nine variants on
the earlier index, using only the 12 original Census questions and the 20 synthetic ones.
A variant that scored higher on the held-out set was not picked, because choosing it would
have meant tuning to questions already seen.

**Fresh questions.** Ten more appendix-table questions (F01–F10), with answers read from the
PDF, were written before this retrieval ran on them. Both the retrieval check and the answers
below were run on them once, after the rule was fixed. Answer-bearing element in the top six,
on the index rebuilt with the soft-hyphen fix, before the group column of the next section
(second table in `eval_results/real-doc/retrieval-check.md`):

| Retrieval, top six | Plain fusion (before) | New rule |
| --- | --- | --- |
| Original 12 (dev) | 12/12 | 12/12 |
| Synthetic 20 (dev) | 20/20 | 20/20 |
| Held-out 20 (seen) | 17/20 | 18/20 |
| **Fresh 10** | **2/10** | **7/10** |

On that index plain fusion also gets all 12 dev questions, so the 11/12 → 12/12 gain
in the answers below cannot be credited to the rule alone: the soft-hyphen fix landed in the
same rebuild. The fresh set is where the rule shows: plain fusion put the answer in the top
six for 2 of 10 questions, the new rule for 7. On the current index (first table in that file)
plain fusion gets 11/12 dev questions and 5/10 fresh ones, against 12/12 and 9/10 for the rule.

End to end, with `gemini-3.5-flash-lite`:

| Census report, after the change | Multimodal | Text-only baseline |
| --- | --- | --- |
| Original 12 (dev) | **12/12** (was 11/12) | 11/12 |
| Held-out 20 (seen) | 16/20 (was 17/20) | 2/20 |
| **Fresh 10 (run once)** | **7/10** | 1/10 |
| Fresh: cited page states the fact | 7/10 | 5/10 |
| Fresh: a retrieved page states the fact | 7/10 | 10/10 |

The fresh source rows were rescored once, without new model calls, after a page list was
found incomplete: F03's 2023 ratio of 4.25 is printed both in Table A-4a (page 37) and in
Table A-3 (page 36), and the answer cited page 36. Only page 37 had been listed
(`scripts/real_doc_heldout.py ... fresh rescore`).

How to read this:

- **The clean number is 7/10 against 1/10.** The baseline retrieves a page with the answer
  every time but cannot read a rotated or multi-level appendix table from flattened text.
- **Two seen questions got worse.** H07 and H08 (Black alone households, 2024) were answered
  from page 26, the "BLACK ALONE OR IN COMBINATION" block of Table A-2, which shares every
  word of the question; before, both were answered correctly from page 21. For H07 the new
  rule brought page 26 into the six. For H08 page 26 was already among the pages retrieved
  before, so its cause is not established; the index was rebuilt in the same step.
- **The remaining misses are retrieval misses on near-identical pages.** Table A-2 runs over
  14 pages with the same title and columns, and the race group appears only as a row label
  inside the table, so those pages' summaries are nearly the same. F10 (White alone, 2011)
  sits on page 24, which continues the "WHITE ALONE" block without its label; page 24 ranked
  20th, and the model answered from page 23. F06 (page 39) and F09 (page 34) ranked 7th and
  9th, just outside the six, and H03's table still ranks 29th.
- **What would help next** is in the next section: naming each row's group, so those 14
  pages stop looking identical.

### Tables that continue across pages

**The problem.** Table A-2 stacks more than a dozen groups over 14 rotated pages under one
title and one header. A group is named only by a row with no values ("WHITE ALONE"), often
broken over two or three lines, and each page starts with rows that continue the group from the page before,
without naming it. To retrieval and to a model reading one page, the rows "2012 … 44,550" of
"Black alone or in combination" and "2012 … 44,020" of "Black alone" look alike.

**The change** (`tables.py`, `parse.py`). A table with such label rows gets a leading
`Group` column naming each row's group; the label rows are dropped and a label broken over
consecutive rows is joined. Rows above a page's first label take the last group of the same
table on the previous page (same header, consecutive pages). The summary lists the groups
first. Appendix captions ("Table A-2.") are now recognised, and a bare label takes the title
block below it. Only rows whose label is in capitals with every other cell empty count, so
the synthetic tables are unchanged (294/294 cells still match).

**Fresh questions, before and after.** Ten questions (G01–G10) were written and committed
before the change, all in Table A-2, most asking for a row above a page's first label or for
a group that differs from a neighbour only by "or in combination". They were run once on the
index built before the change and once on the rebuilt one, with the same code otherwise and
`gemini-3.5-flash-lite`:

| Fresh set G (10, all rotated) | Before | After |
| --- | --- | --- |
| Multimodal, answer correct | 5/10 | **10/10** |
| Multimodal, cited page states the fact | 5/10 | **10/10** |
| Answer-bearing element in the top six (offline) | 5/10 | **10/10** |
| Text-only baseline, answer correct | 0/10 | 0/10 |

The five misses before were all the confusion the change targets. G05 (Black alone, 2003)
was answered with 13,970, the "alone or in combination" figure; G06 (Asian alone, 2008) with
91,920 from the "alone or in combination" block; G02 (White alone, 2005) with 105,200, the
"White alone, not Hispanic" mean.

The same rebuilt index on the other sets, all of which have now been seen:

| Census report, rebuilt index | Multimodal | Text-only baseline |
| --- | --- | --- |
| Original 12 (dev) | 12/12 | 11/12 |
| Held-out 20 (seen) | 18/20 (was 16/20) | 2/20 |
| Fresh F 10 (seen) | 9/10 (was 7/10) | 1/10 |
| Fresh G 10 (run once) | **10/10** | 0/10 |

The synthetic evaluation, rerun on a new index, kept 20/20 for the multimodal side. The
remaining Census misses: H03 (2022 household count), whose table part ranks 15th, still a
retrieval miss; H19, answered 55,330 for 55,300 from the right page (55,330 is printed nowhere
in the report; the page-50 table only gained a one-value `Group` column, "HOUSEHOLDS"); and
F06, the Theil index, whose upright table on page 39 is still not retrieved. Its title is not
picked up as a caption because it sits too far above the table.

How much to trust this: set G tests exactly the pattern the change was built for, in one
table of one report. It shows the fix works on that pattern, not that it generalises. H and F
improved too, but both had been seen before this change was designed. Reports:
`eval_results/real-doc/*-after-group-labels.md`; ranks: `retrieval-check.md`.

The synthetic evaluation with Gemini was rerun with this retrieval; the multimodal side kept
20/20 (table above). Reports: `eval_results/real-doc/report-after-retrieval-fix.md`,
`heldout-report-after-retrieval-fix.md` and `fresh-report.md`.

### Second real document: BLS consumer expenditures

To see whether the Census results carry over to another publisher, the same pipeline was run,
with no code changes, on BLS Report 1119, *Consumer expenditures in 2024* (August 2026,
public domain; `scripts/second_doc_eval.py` says where to download it). It is a web page
printed to 8 upright pages: five tables, one of which (Table 2) continues onto the next page
with its header repeated, rows with empty "no data reported" cells, negative values, and three
charts drawn as vector graphics. The charts repeat the values of Tables 2 and 5, so no question
depends on a chart alone.

Thirteen questions were written from the PDF's plain text and committed (`c4d8394`) before
the system saw the document, then run once with Gemini. Twelve are answered only in a table,
one only in the notes. A source counts only if the cited page states the fact.

| Metric | Multimodal | Text-only baseline |
| --- | --- | --- |
| Answer correct, all 13 | **12/13** | 6/13 |
| Answer correct, table questions (12) | **11/12** | 5/12 |
| Cited page states the fact | **12/13** | 7/13 |
| A retrieved page states the fact | 12/13 | 11/13 |

Ingest made 4 model calls (about 0.003 USD at list price; free tier here) and took 332 s of
wall time on this overloaded machine, model calls included. In most of its misses the
text-only baseline had retrieved the right page but could not read the value out of the
flattened table, and answered "not in the sources"; for B04 it gave the 2024 figure instead.

What the run also showed, none of it fixed yet (diagnosed afterwards with PyMuPDF, no model
calls):

- **A table lost on page 6.** The printed page has a border drawn as vector paths, covering
  89% of the page. On page 6, `find_tables` takes that whole border as a single one-cell
  table holding Table 5's continuation, the text and Chart 3. It is discarded for having fewer
  than two rows, and with no table left, the border's drawing cluster becomes one whole-page
  figure. The continuation of Table 5 was never indexed as a table. B08 and B09 were still
  answered correctly, from the vision model's description of that page image, which is not
  the intended path.
- **Notes pages stored as images.** Pages 7 and 8 have no table, and their border became a
  whole-page figure in the same way; B13 (answered only in the notes) came through it.
- **Vector charts missed.** On pages 3 and 5 each chart's paths are clustered together with
  the page border, and that cluster is dropped as "the grid of a ruled table" because the
  page's ruled table lies inside it. Only the cover photo was described.
- **B04 missed on retrieval.** Total spending in 2022 is printed only in the part of Table 2
  on page 2, and page 2 was not among the six retrieved parts; the model gave the 2024 figure
  from page 1. That part is stored without its caption ("Table."), but B01, B02 and B12
  retrieved the same part, so the missing caption is a suspect, not a verified cause.
- The cells holding two numbers ("66,928 72,973") were split correctly, and the empty cells
  keep their "[2]" marker, which in this report means "no data reported".

So 3 of the 12 multimodal hits (B08, B09, B13) came through a whole-page image, not through
the table and text path. These 13 questions have now been seen; a before/after test of any
fix needs new questions written first.

Report: `eval_results/second-doc/report.md`.

### Offline runs (no vision model)

These runs used **no vision model** and RapidOCR for the scanned
page. They were run twice, with the MiniLM embedder and with the model-free hashing
embedder. Full output: `eval_results/report-offline-all-minilm-l6-v2.md` and
`eval_results/report-offline-hashing-512.md`. The table shows the MiniLM run.

| Metric | Multimodal | Text-only baseline |
| --- | --- | --- |
| Table question accuracy | 11/14 (79%) | 2/14 (14%) |
| Number exact match | 11/15 (73%) | 3/15 (20%) |
| Source correctness | 17/20 (85%) | 16/20 (80%) |
| Right page retrieved | 20/20 | 18/20 |
| Gold number present in evidence | 16/18 | 13/18 |
| Chart questions | 0/5 | 0/5 |
| Scanned-page questions | 2/2 | 0/2 |
| Table extraction fidelity (cells identical to source) | 294/294 | not applicable |

How to read this:

- **The accuracy gap is inflated by the offline answerer.** The multimodal side does a cell
  lookup in a real table; the baseline side can only pick the number nearest the question's
  words in flattened text. A language model would recover many baseline answers. The
  model-independent rows are "right page retrieved", "gold number present in evidence" and
  the scanned-page row, where the baseline never sees the page at all.
- **Chart questions are 0/5 on both sides** because nothing read the images. That is the
  part a vision model is for; see the Gemini results above.
- **Cost per page is $0 here** because no model was called. It is not a measurement.
- The three multimodal table misses are questions the lookup heuristic cannot do: a
  comparison across a row, a subtraction of two cells, and "earnings per share" against a
  column headed "EPS".
- **The embedder barely matters here.** MiniLM and the hashing embedder gave identical
  results except one baseline source (17/20 with hashing, 16/20 with MiniLM). Retrieval fuses
  the dense ranking with a lexical one, and on a two-document corpus whose questions name
  exact labels, the lexical side decides most rankings. A larger corpus would test this.
- Parse time ranged from about 1 to 5 s/page for the manual and 4 to 14 s/page for the
  report across runs, on a machine shared with several other heavy jobs; almost all of the
  report's time is OCR of its one scanned page.

To run it with a model, set `ANTHROPIC_API_KEY` or `GEMINI_API_KEY`, delete `.mmrag`, and
run `mmrag eval` again. It writes `eval_results/report-<model>-<embedder>.md` beside the
other reports. Expect roughly 44 model calls (4 figure descriptions, 40 answers).

### Checking numbers by hand

`eval_results/hand-check-*.md` is a worksheet: each question, the system's answer, the cited
source and the original table reproduced below it, with a box to tick once you have compared
it with the PDF. The automated counterpart is the table-fidelity check above, which compares
every parsed cell with the cell that was drawn.

## Layout

```
app.py                 Streamlit app (Ask, Library, Evaluation)
src/mmrag/parse.py     page -> text / tables / figures; scanned-page handling
src/mmrag/layout.py    rows and columns from positioned text (borderless and OCR tables)
src/mmrag/tables.py    cleaning, Markdown/CSV, row-safe splitting, summaries
src/mmrag/ocr.py       RapidOCR and vision-model transcription back ends
src/mmrag/describe.py  figure descriptions (vision model, or offline fallback)
src/mmrag/llm.py       Claude client and price table
src/mmrag/gemini.py    Gemini client with the same interface
src/mmrag/providers.py picks Claude, Gemini or offline
src/mmrag/embed.py     MiniLM or hashing embedder
src/mmrag/store.py     Chroma index + originals on disk + hybrid search
src/mmrag/answer.py    model answerer (tables as Markdown, figures as images), offline answerer
src/mmrag/pipeline.py  ingest / ask, and the text-only baseline
src/mmrag/samples.py   synthetic corpus with known ground truth
src/mmrag/questions.py the 20 questions
src/mmrag/evaluate.py  scoring, report, hand-check worksheet
scripts/               real_doc_eval.py, real_doc_heldout.py, retrieval_check.py: Census tests;
                       second_doc_eval.py: BLS test
tests/                 80 tests, all offline
```

## Known limits

- Testing covers the synthetic corpus, written alongside the parser, a real 58-page Census
  report and an 8-page BLS report. The 294/294 table fidelity is measured on the synthetic
  tables only. Merged body cells are untested.
- A page border drawn as vector paths breaks parsing (BLS report): `find_tables` can take the
  border as a one-cell table and drop the real table inside it, the border can become a
  whole-page figure, and vector charts clustered with it are dropped. A table part that
  continues on the next page does not inherit its caption.
- Retrieval is still the weak point on the real report. Several misses are table parts
  that were not retrieved, and near-identical continued tables (Table A-2 over 14 pages) are
  confused with each other. Near-tied scores make the top six sensitive to index changes.
- A footnote marker is dropped when it is in a smaller font and touches a number on its left;
  after a letter, a digit marker is kept as a superscript. A marker set apart from its word
  would be read as a value.
- The offline synthetic evaluation was not rerun after the rotated-page, retrieval and
  group-column changes; the 294/294 cell-fidelity test, which runs in the suite, and the
  Gemini synthetic rerun cover those tables.
- Both the Claude and the Gemini paths have been run against the real APIs (results above).
  Neither has used vision OCR for the scanned page: RapidOCR handled it.
- RapidOCR read every number on the scanned page correctly but dropped spaces between some
  words ("Machinery&equipment"). The table-fidelity check ignores spacing and punctuation,
  so it does not show this.
- Tables that continue across pages are still indexed one part per page; only the group
  label is carried over. A group label is recognised only in capitals, on a row with no
  values. A caption set far above its table (the upright appendix pages, e.g. page 39) is
  not picked up.
- Borderless-table detection relies on consistent column gaps; merged cells and multi-line
  cells can shift a column.
- Figure detection is geometric. A decorative vector graphic larger than 80 x 60 pt is
  treated as a figure and described.
- The hashing embedder matches vocabulary, not meaning. In `auto` mode it is used only when
  MiniLM cannot be loaded, and an index keeps the embedder it was built with; delete
  `.mmrag` to rebuild with MiniLM.
- `tokenizers` is pinned below 1.0: chromadb 1.5 calls a method that tokenizers 1.0 removed,
  so MiniLM fails to load with it.
- Prices in `llm.py` are list prices as of 2026-11-03 and need checking before you quote a
  cost.
