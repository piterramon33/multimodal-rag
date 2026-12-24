# Evaluation report

- Answerer: **claude-opus-5-5**
- Figure descriptions: **claude-opus-5-5**
- OCR for scanned pages: **rapidocr**
- Embedder: all-MiniLM-L6-v2, top-k = 6

## Multimodal RAG vs plain text-only RAG

| Metric | Multimodal | Text-only baseline |
| --- | --- | --- |
| Accuracy, all 20 questions | 20/20 (100%) | 15/20 (75%) |
| Table question accuracy | 14/14 (100%) | 12/14 (86%) |
| Number exact match | 15/15 (100%) | 12/15 (80%) |
| Source correctness | 20/20 (100%) | 18/20 (90%) |
| Retrieval hit (right page retrieved) | 20/20 (100%) | 18/20 (90%) |
| Answer present in evidence | 17/18 (94%) | 13/18 (72%) |
| Accuracy: table questions | 12/12 (100%) | 12/12 (100%) |
| Accuracy: chart questions | 5/5 (100%) | 2/5 (40%) |
| Accuracy: scanned questions | 2/2 (100%) | 0/2 (0%) |
| Accuracy: text questions | 1/1 (100%) | 1/1 (100%) |
| Seconds per question | 4.97 | 3.44 |
| Cost per question | $0.0143 | $0.0110 |

## Parse time and cost per page

| Document | Pages | Scanned | Tables | Figures | Parse s/page | Describe s | Model calls | Cost/page |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| norvane_annual_report_2025.pdf | 6 | 1 | 4 | 3 | 21.22 | 12.2 | 3 | $0.0048 |
| hx_series_pump_manual.pdf | 4 | 0 | 4 | 1 | 2.95 | 5.6 | 1 | $0.0045 |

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
| T01 | What was Norvane's net income in FY2025? | 164.0 USD millions | 164 USD millions | yes | yes | 164 USD millions | yes | yes |
| T02 | What was gross profit in FY2024? | 496.0 USD millions | 496 USD millions | yes | yes | 496 USD millions | yes | yes |
| T03 | How much revenue did the Industrial Automation segment generate in EMEA? | 248.0 USD millions | 248 USD millions | yes | yes | 248 USD millions | yes | yes |
| T04 | In which region did Energy Systems have its highest revenue? | Asia-Pacific | Asia-Pacific | yes | yes | Asia-Pacific | yes | yes |
| T05 | What were earnings per share in 2023? | 2.36 USD | 2.36 USD | yes | yes | 2.36 USD | yes | yes |
| T06 | What dividend per share was paid for 2025? | 1.04 USD | 1.04 USD | yes | yes | 1.04 USD | yes | yes |
| T07 | How many employees did Norvane have in 2021? | 5420.0 | 5,420 | yes | yes | 5,420 | yes | yes |
| T08 | What is the maximum pressure of the HX-250 pump? | 10.0 bar | 10.0 bar | yes | yes | 10.0 bar | yes | yes |
| T09 | What torque should the impeller lock nut be tightened to? | 185.0 Nm | 185 Nm | yes | yes | 185 Nm | yes | yes |
| T10 | After how many operating hours should the mechanical seal be replaced? | 8000.0 hours | 8,000 operating hours | yes | yes | 8,000 operating hours | yes | yes |
| T11 | By how much did operating income increase from FY2024 to FY2025? | 32.0 USD millions | 32 USD millions | yes | yes | 32 USD millions | yes | yes |
| T12 | What does controller error code E07 mean? | Motor overtemperature | Motor overtemperature | yes | yes | Motor overtemperature | yes | yes |
| C01 | What was revenue in the third quarter of FY2025? | 365.0 USD millions (±12.0) | ~365 USD millions | yes | yes | (none) | no | yes |
| C02 | Which quarter of FY2025 had the highest revenue? | Q4 | Q4 | yes | yes | Q4 | yes | yes |
| C03 | What was the operating margin in 2021? | 12.1 % | 12.1% | yes | yes | 12.1% | yes | yes |
| C04 | What share of employees work in Engineering? | 38.0 % | 38% | yes | yes | (none) | no | yes |
| C05 | What head does the HX-200 deliver at a flow of 40 m3/h? | 18.0 m (±1.5) | ~18 m | yes | yes | (none) | no | yes |
| S01 | How much capital expenditure went to machinery and equipment in FY2025? | 84.5 USD millions | 84.5 USD millions | yes | yes | (none) | no | no |
| S02 | What was total capital expenditure in FY2025? | 153.0 USD millions | 153.0 USD millions | yes | yes | (none) | no | no |
| X01 | In how many countries does Norvane operate? | 27.0 | 27 countries | yes | yes | 27 countries | yes | yes |
