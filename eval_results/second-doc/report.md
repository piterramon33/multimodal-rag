# Second real document: BLS Report 1119, Consumer expenditures in 2024

13 questions written from the PDF's plain text before the system saw it, run once. Answerer: `gemini-3.5-flash-lite`. A source is correct only when the cited page states this fact.

Ingest: 6 tables, 4 figures, 14 passages; parse 25.62 s/page; 4 model calls.

| Metric | Multimodal | Text-only baseline |
| --- | --- | --- |
| Answer correct, all 13 | 12/13 | 6/13 |
| Answer correct, table questions (12) | 11/12 | 5/12 |
| Cited page states the fact | 12/13 | 7/13 |
| A retrieved page states the fact | 12/13 | 11/13 |

| ID | Question | Gold | Pages | Where | Multimodal | Text-only |
| --- | --- | --- | --- | --- | --- | --- |
| B01 | What were average annual expenditures on dairy products in 2024, in dollars? | 631 | 2 | table | 631 ok | 631 ok |
| B02 | By what percent did spending on public and other transportation change from 2022 to 2023? | 29.7 | 2 | table | 29.7 ok | (none) miss, wrong source |
| B03 | How many consumer units were there in 2023, in thousands? | 134556 | 1 | table, shared cell | 134,556 ok | 134,556 ok |
| B04 | What were average annual expenditures of all consumer units in 2022, in dollars? | 72973 | 2 | table, shared cell | 78,535 USD miss, wrong source | 78,535 USD miss, wrong source |
| B05 | What was the 2024 inflation rate for beef, in percent? | 5.4 | 3 | table | 5.4 percent ok | 5.4 ok |
| B06 | What percent of total annual expenditures went to shelter in 2024? | 20.8 | 4 | table | 20.8 ok | (none) miss, wrong source |
| B07 | By how many dollars did housing expenditures change from 2023 to 2024 for the third income quintile? | 1419 | 5 | table | 1,419 ok | null miss |
| B08 | By what percent did education spending change from 2023 to 2024 for the second income quintile? | -21.6 | 6 | continued table | -21.6 ok | (none) miss, wrong source |
| B09 | By how many dollars did cash contributions change from 2023 to 2024 for the highest income quintile? | -410 | 6 | continued table | -410 ok | -410 dollars ok |
| B10 | By what percent did income before taxes grow from 2020 to 2021? | 3.7 | 1 | table | 3.7 percent ok | 3.7 ok |
| B11 | By what percent did apparel and services spending change from 2023 to 2024 for the fourth income quintile? | -18.2 | 5 | table | -18.2 ok | (none) miss, wrong source |
| B12 | What were average annual expenditures on gasoline and other fuels in 2024, in dollars? | 2645 | 2 | table, empty cells | 2,645 ok | (none) miss, wrong source |
| B13 | What was average vehicle insurance spending in 2024, in dollars? | 1993 | 7 | notes text | $1,993 ok | $1,993 ok |
