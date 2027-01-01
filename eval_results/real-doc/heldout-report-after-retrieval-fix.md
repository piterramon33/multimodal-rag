# Held-out table questions (heldout): Census Bureau P60-286

20 questions written from the PDF's plain text and not used to tune anything. Every answer is only in an appendix table; 15 are on pages rotated 90 degrees. Answerer: `gemini-3.5-flash-lite`. A source is correct only when the cited page states this fact (pages checked by hand), not merely when it prints the same number.

Ingest: 36 tables, 8 figures, 143 passages; parse 10.92 s/page; 8 model calls.

| Metric | Multimodal | Text-only baseline |
| --- | --- | --- |
| Answer correct, all 20 | 16/20 | 2/20 |
| Answer correct, rotated pages (15) | 11/15 | 1/15 |
| Answer correct, upright pages (5) | 5/5 | 1/5 |
| Cited page states the fact | 16/20 | 5/20 |
| A retrieved page states the fact | 19/20 | 16/20 |

| ID | Question | Gold | Pages | Multimodal | Text-only |
| --- | --- | --- | --- | --- | --- |
| H01 | In 2024, what percent of all households had money income of $200,000 and over? | 16.0 | 22 | 16.0 ok | (none) miss, wrong source |
| H02 | What was the mean income of all households in 2023, in 2024 dollars? | 117500 | 22 | (none) miss, wrong source | (none) miss, wrong source |
| H03 | How many households were there in the United States in 2022, in thousands? | 131400 | 22 | not provided miss, wrong source | (none) miss, wrong source |
| H04 | What was the median income of households with a White alone householder in 2024? | 88010 | 23, 8, 21, 51 | $88,010 ok | $92,530 miss, wrong source |
| H05 | What percent of White alone households had income under $15,000 in 2024? | 6.0 | 23 | 6.0 ok | (none) miss, wrong source |
| H06 | What was the mean income of White alone, not Hispanic households in 2024? | 129800 | 25 | $129,800 ok | (none) miss, wrong source |
| H07 | How many Black alone households were there in 2024, in thousands? | 18590 | 27, 21, 50, 51 | 19,740 miss, wrong source | null miss, wrong source |
| H08 | What was the margin of error of the 2024 median income of Black alone households? | 1244 | 27, 21, 51 | 1,229 dollars miss, wrong source | (none) miss, wrong source |
| H09 | What percent of Asian alone households had income of $200,000 and over in 2024? | 29.3 | 29 | 29.3 ok | (none) miss |
| H10 | What was the mean income of Asian alone households in 2024? | 170300 | 29 | 170,300 dollars ok | (none) miss, wrong source |
| H11 | What was the mean income of Hispanic households in 2024? | 99340 | 33 | $99,340 ok | (none) miss, wrong source |
| H12 | What was the median income of American Indian and Alaska Native alone households in 2024? | 59050 | 31 | 59,050 USD ok | 59,050 USD ok |
| H13 | What was the mean logarithmic deviation of equivalence-adjusted income in 2024? | 0.626 | 41 | 0.626 ok | null miss |
| H14 | What was the Theil index of equivalence-adjusted income in 2024? | 0.403 | 41 | 0.403 ok | (none) miss |
| H15 | What share of equivalence-adjusted income did the highest quintile receive in 2023, in percent? | 50.4 | 41, 36 | 50.4 ok | 46.6 miss, wrong source |
| H16 | What were the median earnings in 2024 of Asian people with earnings? | 67310 | 44 | $67,310 ok | null miss, wrong source |
| H17 | What were the median earnings in 2023 of Black people with earnings? | 44210 | 44 | 44,210 dollars ok | (none) miss, wrong source |
| H18 | What were the median earnings in 2023 of women who worked full-time, year-round? | 56670 | 46, 44 | $56,670 ok | $57,520 miss, wrong source |
| H19 | What was the median post-tax income in 2024 of family households with a female householder and no spouse present? | 55300 | 50, 51 | 55,300 dollars ok | $55,300 ok |
| H20 | What was the median post-tax income of married-couple households in 2024? | 108700 | 50, 51 | 108,700 dollars ok | (none) miss, wrong source |
