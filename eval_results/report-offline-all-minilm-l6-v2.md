# Evaluation report

- Answerer: **offline (table lookup, no model)**
- Figure descriptions: **offline (caption and printed text, image not read)**
- OCR for scanned pages: **rapidocr**
- Embedder: all-MiniLM-L6-v2, top-k = 6

> **No vision model was used in this run.** Answers come from the model-free fallback
> (table cell lookup for the multimodal pipeline, nearest-number matching for text).
> Charts were not read, so chart questions cannot be answered, and the accuracy gap
> between the pipelines is partly an artefact of the fallback. Treat *answer in evidence*,
> *retrieval hit* and *source correctness* as the meaningful comparison here, and rerun
> with a Claude API key for accuracy and cost figures.

## Multimodal RAG vs plain text-only RAG

| Metric | Multimodal | Text-only baseline |
| --- | --- | --- |
| Accuracy, all 20 questions | 12/20 (60%) | 3/20 (15%) |
| Table question accuracy | 11/14 (79%) | 2/14 (14%) |
| Number exact match | 11/15 (73%) | 3/15 (20%) |
| Source correctness | 17/20 (85%) | 16/20 (80%) |
| Retrieval hit (right page retrieved) | 20/20 (100%) | 18/20 (90%) |
| Answer present in evidence | 16/18 (89%) | 13/18 (72%) |
| Accuracy: table questions | 9/12 (75%) | 2/12 (17%) |
| Accuracy: chart questions | 0/5 (0%) | 0/5 (0%) |
| Accuracy: scanned questions | 2/2 (100%) | 0/2 (0%) |
| Accuracy: text questions | 1/1 (100%) | 1/1 (100%) |
| Seconds per question | 2.26 | 1.89 |
| Cost per question | $0.0000 | $0.0000 |

## Parse time and cost per page

| Document | Pages | Scanned | Tables | Figures | Parse s/page | Describe s | Model calls | Cost/page |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| norvane_annual_report_2025.pdf | 6 | 1 | 4 | 3 | 14.24 | 36.0 | 0 | $0.0000 |
| hx_series_pump_manual.pdf | 4 | 0 | 4 | 1 | 5.33 | 33.6 | 0 | $0.0000 |

Cost per page is $0 because no model was called. It is not a measurement of the vision pipeline.

## Table extraction fidelity (parsed cells vs the cells that were drawn)

Overall: **294/294** cells identical (100.0%).

| Document | Page | Table | Style | Cells matched |
| --- | --- | --- | --- | --- |
| norvane_annual_report_2025.pdf | 2 | Table 1: Consolidated income statement (USD millions) | ruled | 28/28 |
| norvane_annual_report_2025.pdf | 3 | Table 2: FY2025 revenue by segment and region (USD millions) | ruled | 30/30 |
| norvane_annual_report_2025.pdf | 5 | Table 3: Five-year summary | borderless | 36/36 |
| norvane_annual_report_2025.pdf | 6 | Table 4: Capital expenditure by category, FY2025 (USD millions) | scanned | 14/14 |
| hx_series_pump_manual.pdf | 1 | Table 1: Technical specifications | ruled | 28/28 |
| hx_series_pump_manual.pdf | 2 | Table 2: Fastener torque settings | ruled | 116/116 |
| hx_series_pump_manual.pdf | 3 | Table 3: Maintenance intervals | borderless | 21/21 |
| hx_series_pump_manual.pdf | 4 | Table 4: Controller error codes | ruled | 21/21 |

## Per question

| ID | Question | Gold | Multimodal | ok | src | Text-only | ok | src |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T01 | What was Norvane's net income in FY2025? | 164.0 USD millions | 164 | yes | yes | 1,186 | no | yes |
| T02 | What was gross profit in FY2024? | 496.0 USD millions | 496 | yes | yes | 858 | no | yes |
| T03 | How much revenue did the Industrial Automation segment generate in EMEA? | 248.0 USD millions | 248 | yes | yes | 212 | no | yes |
| T04 | In which region did Energy Systems have its highest revenue? | Asia-Pacific | Energy Systems / 96 / 141 / 178 / 415 | no | yes | 591 | no | yes |
| T05 | What were earnings per share in 2023? | 2.36 USD | 0.76 | no | yes | 5,710 | no | yes |
| T06 | What dividend per share was paid for 2025? | 1.04 USD | 1.04 | yes | yes | 1,412 | no | yes |
| T07 | How many employees did Norvane have in 2021? | 5420.0 | 5,420 | yes | yes | 1,038 | no | yes |
| T08 | What is the maximum pressure of the HX-250 pump? | 10.0 bar | 10.0 | yes | yes | HX-300 | no | yes |
| T09 | What torque should the impeller lock nut be tightened to? | 185.0 Nm | 185 | yes | yes | 185 | yes | yes |
| T10 | After how many operating hours should the mechanical seal be replaced? | 8000.0 hours | 8,000 | yes | yes | 8,000 | yes | yes |
| T11 | By how much did operating income increase from FY2024 to FY2025? | 32.0 USD millions | 191 | no | yes | 1,186 | no | yes |
| T12 | What does controller error code E07 mean? | Motor overtemperature | E07 / Motor overtemperature / Let motor cool, clean fan cove | yes | yes | 4 | no | yes |
| C01 | What was revenue in the third quarter of FY2025? | 365.0 USD millions (±12.0) | 1,412 | no | no | 1 | no | yes |
| C02 | Which quarter of FY2025 had the highest revenue? | Q4 | 1,412 | no | no | 1 | no | yes |
| C03 | What was the operating margin in 2021? | 12.1 % | 18 | no | yes | 18 | no | yes |
| C04 | What share of employees work in Engineering? | 38.0 % | 2 | no | yes | 2021 | no | no |
| C05 | What head does the HX-200 deliver at a flow of 40 m3/h? | 18.0 m (±1.5) | 45 | no | no | HX-300 | no | no |
| S01 | How much capital expenditure went to machinery and equipment in FY2025? | 84.5 USD millions | 84.5 | yes | yes | 1,186 | no | no |
| S02 | What was total capital expenditure in FY2025? | 153.0 USD millions | 153.0 | yes | yes | 2 | no | no |
| X01 | In how many countries does Norvane operate? | 27.0 | 27 | yes | yes | 27 | yes | yes |
