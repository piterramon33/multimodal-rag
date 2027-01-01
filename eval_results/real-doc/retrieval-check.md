# Retrieval check on the re-indexed Census report

Offline, no model calls. For each question: rank of the first retrieved element that holds the answer (page-strict for the H set). Pool of 24 candidates, top 6 sent to the model. "shipped" is the plain reciprocal-rank fusion used before this change; "prot L+D" keeps the top L lexical and top D dense hits before filling by fused score. The new default is prot 2+1, chosen on the dev columns (census-R, synthetic) only.

```text
answer-bearing element in the top 6 (pool 24)
variant        census-R (dev)  synthetic (dev)  census-H (seen)
shipped                 12/12            20/20            17/20
lex only                11/12            20/20            19/20
dense only               9/12            20/20             6/20
w_dense .5              12/12            20/20            17/20
prot 1+1                12/12            20/20            17/20
prot 2+1                12/12            20/20            18/20
prot 2+2                12/12            20/20            18/20
prot 3+1                12/12            20/20            19/20
prot 3+2                12/12            20/20            19/20

per-question ranks (- = not in the fused pool)

census-R (dev)
qid     shipped   lex only dense only w_dense .5   prot 1+1   prot 2+1   prot 2+2   prot 3+1   prot 3+2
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
qid     shipped   lex only dense only w_dense .5   prot 1+1   prot 2+1   prot 2+2   prot 3+1   prot 3+2
T01           1          1          1          1          1          1          1          1          1
T02           1          1          1          1          1          1          1          1          1
T03           1          1          1          1          1          1          1          1          1
T04           2          2          1          2          2          2          2          2          2
T05           1          1          1          1          1          1          1          1          1
T06           1          1          1          1          1          1          1          1          1
T07           2          1          3          2          1          1          1          1          1
T08           2          1          2          1          1          1          1          1          1
T09           1          1          1          1          1          1          1          1          1
T10           1          1          1          1          1          1          1          1          1
T11           1          1          3          1          1          1          1          1          1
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
qid     shipped   lex only dense only w_dense .5   prot 1+1   prot 2+1   prot 2+2   prot 3+1   prot 3+2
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
```
