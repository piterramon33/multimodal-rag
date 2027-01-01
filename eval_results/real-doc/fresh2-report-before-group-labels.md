# Held-out table questions (fresh2): Census Bureau P60-286

10 questions written from the PDF's plain text and not used to tune anything. Every answer is only in an appendix table; 10 are on pages rotated 90 degrees. Answerer: `gemini-3.5-flash-lite`. A source is correct only when the cited page states this fact (pages checked by hand), not merely when it prints the same number.

Ingest: 36 tables, 8 figures, 143 passages; parse 10.92 s/page; 8 model calls.

| Metric | Multimodal | Text-only baseline |
| --- | --- | --- |
| Answer correct, all 10 | 5/10 | 0/10 |
| Answer correct, rotated pages (10) | 5/10 | 0/10 |
| Answer correct, upright pages (0) | 0/0 | 0/0 |
| Cited page states the fact | 5/10 | 0/10 |
| A retrieved page states the fact | 5/10 | 4/10 |

| ID | Question | Gold | Pages | Multimodal | Text-only |
| --- | --- | --- | --- | --- | --- |
| G01 | How many households of all races were there in 1980, in thousands? | 82370 | 23 | 82,370 ok | insufficient miss, wrong source |
| G02 | What was the mean income of White alone households in 2005, in 2024 dollars? | 101200 | 24 | 105,200 miss, wrong source | (none) miss, wrong source |
| G03 | What was the median income of White, not Hispanic households in 1998, in 2024 dollars? | 76620 | 26 | 79,000 dollars miss, wrong source | (none) miss, wrong source |
| G04 | What was the median income of Black alone or in combination households in 2012, in 2024 dollars? | 44550 | 27 | null miss, wrong source | null miss, wrong source |
| G05 | How many Black alone households were there in 2003, in thousands? | 13630 | 28 | 13,970 miss, wrong source | 13,970 miss, wrong source |
| G06 | What was the median income of Asian alone households in 2008, in 2024 dollars? | 92020 | 30 | 91,920 USD miss, wrong source | null miss, wrong source |
| G07 | What was the median income of American Indian and Alaska Native alone households in 2015, in 2024 dollars? | 51430 | 32 | 51,430 USD ok | null miss, wrong source |
| G08 | What was the mean income of White alone, not Hispanic households in 2012, in 2024 dollars? | 102800 | 25 | 102,800 USD ok | null miss, wrong source |
| G09 | What was the median income of all households in 1970, in 2024 dollars? | 59040 | 23, 38 | 59,040 dollars ok | (none) miss, wrong source |
| G10 | What was the median income of Asian alone or in combination households in 2010, in 2024 dollars? | 88210 | 29 | 88,210 dollars ok | null miss, wrong source |
