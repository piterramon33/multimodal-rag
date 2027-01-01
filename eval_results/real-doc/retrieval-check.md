# Retrieval check on the re-indexed Census report

Output of `scripts/retrieval_check.py` (offline, no model calls). For each question: rank of the first retrieved element that holds the answer; the H and F sets are page-strict. Pool of 24 candidates, top 6 sent to the model. "plain rrf" is the reciprocal-rank fusion used before; "prot L+D" keeps the top L lexical and top D dense hits before filling by fused score. The current rule is prot 2+1, chosen on an earlier index using the dev columns only. The seen and fresh columns are reported, not tuned on.

```text
answer-bearing element in the top 6 (pool 24)
variant        census-R (dev)  synthetic (dev)  census-H (seen) census-F (fresh)
plain rrf               12/12            20/20            17/20             2/10
lex only                11/12            20/20            19/20             8/10
dense only               9/12            20/20             6/20             2/10
w_dense .5              12/12            20/20            17/20             3/10
prot 1+1                12/12            20/20            17/20             7/10
prot 2+1                12/12            20/20            18/20             7/10
prot 2+2                12/12            20/20            18/20             7/10
prot 3+1                12/12            20/20            19/20             8/10
prot 3+2                12/12            20/20            19/20             8/10

per-question ranks (- = not in the fused pool)

census-R (dev)
qid   plain rrf   lex only dense only w_dense .5   prot 1+1   prot 2+1   prot 2+2   prot 3+1   prot 3+2
R01           6          1          3          4          1          1          1          1          1
R02           1          1          1          1          1          1          1          1          1
R03           1          1          2          1          1          1          1          1          1
R04           1          2          5          2          3          2          2          2          2
R05           1          1          1          1          1          1          1          1          1
R06           2          2          2          1          3          2          2          2          2
R07           1          1          1          1          1          1          1          1          1
R08           1          8          1          1          2          3          3          4          4
R09           3          2          3          4          3          2          2          2          2
R10           5          1         12          3          1          1          1          1          1
R11           5          1         19          2          1          1          1          1          1
R12           6          4          8          4          6          6          6          6          6

synthetic (dev)
qid   plain rrf   lex only dense only w_dense .5   prot 1+1   prot 2+1   prot 2+2   prot 3+1   prot 3+2
T01           1          1          1          1          1          1          1          1          1
T02           1          1          1          1          1          1          1          1          1
T03           1          1          1          1          1          1          1          1          1
T04           2          2          1          2          2          2          2          2          2
T05           1          1          1          1          1          1          1          1          1
T06           1          1          1          1          1          1          1          1          1
T07           2          1          2          2          1          1          1          1          1
T08           1          1          1          1          1          1          1          1          1
T09           1          1          1          1          1          1          1          1          1
T10           1          1          1          1          1          1          1          1          1
T11           1          1          2          1          1          1          1          1          1
T12           1          1          1          1          1          1          1          1          1
C01           1          1          1          1          1          1          1          1          1
C02           1          1          1          1          1          1          1          1          1
C03           1          1          1          1          1          1          1          1          1
C04           1          1          1          1          1          1          1          1          1
C05           2          1          2          1          1          1          1          1          1
S01           1          1          1          1          1          1          1          1          1
S02           1          1          1          1          1          1          1          1          1
X01           1          1          1          1          1          1          1          1          1

census-H (seen)
qid   plain rrf   lex only dense only w_dense .5   prot 1+1   prot 2+1   prot 2+2   prot 3+1   prot 3+2
H01           4          1          7          3          1          1          1          1          1
H02          10          3          -          7         10         10         10          3          3
H03          29         12          -         20         29         29         29         29         29
H04           2          2          1          2          2          2          2          2          2
H05           2          2          5          2          4          2          2          2          2
H06           2          1          7          2          1          1          1          1          1
H07           6          1         19          2          1          1          1          1          1
H08           1          1          6          1          1          1          1          1          1
H09           1          1          3          1          1          1          1          1          1
H10           2          1          8          1          1          1          1          1          1
H11          15          2          -         14         15          2          2          2          2
H12           1          1          1          1          1          1          1          1          1
H13           3          1         13          2          1          1          1          1          1
H14           3          1          8          1          1          1          1          1          1
H15           3          1         13          2          1          1          1          1          1
H16           5          1         14          2          1          1          1          1          1
H17           3          1         11          2          1          1          1          1          1
H18           5          5          9          5          5          5          5          5          5
H19           1          1          6          1          1          1          1          1          1
H20           1          1          7          1          1          1          1          1          1

census-F (fresh)
qid   plain rrf   lex only dense only w_dense .5   prot 1+1   prot 2+1   prot 2+2   prot 3+1   prot 3+2
F01           8          1          -          8          1          1          1          1          1
F02          10          1          -         10          1          1          1          1          1
F03           1          1          6          1          1          1          1          1          1
F04          11          1          -         11          1          1          1          1          1
F05           8          1          -          8          1          1          1          1          1
F06           7          3          -          6          7          7          7          3          3
F07           8          1          -          8          1          1          1          1          1
F08           2          1          5          1          1          1          1          1          1
F09           8         15         13          8          8          9          9         10         10
F10          20         11          -         17         20         20         20         20         20
```
