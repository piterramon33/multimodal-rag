# Real-document test: Census Bureau P60-286

Document: *Income in the United States: 2024*, U.S. Census Bureau, P60-286 (September 2025), 58 pages, public domain. Answerer and figure descriptions: `gemini-3.5-flash-lite`.

Ingest: 36 tables, 8 figures, 143 passages; parse 10.92 s/page; 8 model calls.

| Metric | Multimodal | Text-only baseline |
| --- | --- | --- |
| Correct, all questions | 12/12 | 11/12 |
| Correct, figures stated in the text or on a chart | 9/9 | 9/9 |
| Correct, appendix-table-only figures | 3/3 | 2/3 |
| Cited page prints the answer | 11/12 | 11/12 |
| A retrieved page prints the answer | 12/12 | 11/12 |

| ID | Question | Gold | Multimodal | Text-only |
| --- | --- | --- | --- | --- |
| R01 | What was median household income in the United States in 2024? | 83730 | $83,730 ok | $83,730 ok |
| R02 | What was the median income of married-couple households in 2024? | 128700 | $128,700 ok | $128,700 ok |
| R03 | What was the Gini index of money income inequality in 2024? | 0.488 | 0.488 ok | 0.488 ok |
| R04 | What was the ratio of household income at the 90th percentile to the 10th percentile in 2024? | 12.61 | 12.61 ok | 12.61 ok |
| R05 | What share of aggregate household income did the lowest quintile receive in 2024, in percent? | 3.1 | 3.1 percent ok | 3.1 percent ok |
| R06 | What was the female-to-male earnings ratio for full-time, year-round workers in 2024, in percent? | 80.9 | 80.9% ok | 80.9 percent ok |
| R07 | What was the median income of Asian households in 2024? | 121700 | $121,700 ok | $121,700 ok |
| R08 | What income did a household need in 2024 to be in the top 5 percent? | 335700 | $335,700 or higher ok | $335,700 or higher ok |
| R09 | What was the median household income of householders aged 65 and older in 2024? | 56680 | $56,680 ok | $56,680 ok |
| R10 | What was the median income in 2023 of family households with a female householder and no spouse present? | 61010 | 61,010 dollars ok | $61,010 ok |
| R11 | What was the margin of error of the 2024 median income estimate for all households? | 1050 | 1,050 dollars ok | 1,050 ok |
| R12 | How many women worked full-time, year-round with earnings in 2024, in thousands? | 53840 | 53,840 thousand ok | (none) miss |
