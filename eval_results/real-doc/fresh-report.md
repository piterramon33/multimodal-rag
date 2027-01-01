# Held-out table questions (fresh): Census Bureau P60-286

10 questions written from the PDF's plain text and not used to tune anything. Every answer is only in an appendix table; 3 are on pages rotated 90 degrees. Answerer: `gemini-3.5-flash-lite`. A source is correct only when the cited page states this fact (pages checked by hand), not merely when it prints the same number.

Ingest: 36 tables, 8 figures, 143 passages; parse 10.92 s/page; 8 model calls.

| Metric | Multimodal | Text-only baseline |
| --- | --- | --- |
| Answer correct, all 10 | 7/10 | 1/10 |
| Answer correct, rotated pages (3) | 1/3 | 0/3 |
| Answer correct, upright pages (7) | 6/7 | 1/7 |
| Cited page states the fact | 6/10 | 5/10 |
| A retrieved page states the fact | 6/10 | 9/10 |

| ID | Question | Gold | Pages | Multimodal | Text-only |
| --- | --- | --- | --- | --- | --- |
| F01 | What was household income at the 70th percentile in 2024? | 135000 | 37 | 135,000 ok | (none) miss |
| F02 | What was household income at the 30th percentile in 2023, in 2024 dollars? | 49150 | 37 | 49,150 ok | (none) miss, wrong source |
| F03 | What was the ratio of household income at the 50th percentile to the 10th percentile in 2023? | 4.25 | 37 | 4.25 ok, wrong source | 7.38 miss, wrong source |
| F04 | What was the mean household income of the highest quintile in 2024? | 316100 | 39 | 316,100 ok | (none) miss |
| F05 | What was the mean household income of the lowest quintile in 2023, in 2024 dollars? | 18100 | 39 | 18,100 ok | (none) miss, wrong source |
| F06 | What was the Theil index of household money income in 2023? | 0.429 | 39 | (none) miss, wrong source | (none) miss |
| F07 | What was the Atkinson index of household income with e=0.25 in 2024? | 0.105 | 39 | 0.105 ok | 0.105 ok |
| F08 | In 1989, what share of equivalence-adjusted income did the highest quintile receive, in percent? | 45.3 | 42 | 45.3 ok | 46.6 miss, wrong source |
| F09 | What was the median income of Hispanic households in 2014, in 2024 dollars? | 54690 | 34 | (none) miss, wrong source | (none) miss, wrong source |
| F10 | What was the median income of White alone households in 2011, in 2024 dollars? | 70320 | 24 | 85,260 USD miss, wrong source | null miss |
