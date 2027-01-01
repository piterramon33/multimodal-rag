"""Offline retrieval check on the Census report and the synthetic corpus (no model calls).

For each question, the rank of the first retrieved element that holds the answer, under the
current rule (top 2 lexical + top 1 dense protected, "prot 2+1") and under alternatives,
including the plain reciprocal-rank fusion used before. Census H and F hits are page-strict.
The rule was chosen on the dev columns only; the seen and fresh columns are reported, not tuned on.

Usage: python scripts/retrieval_check.py CENSUS_INDEX SYNTHETIC_INDEX REPO_DIR
"""
import ast
import os
import sys
from pathlib import Path

os.environ["MMRAG_LLM"] = "offline"
os.environ["MMRAG_EMBEDDER"] = "minilm"
from mmrag.pipeline import Pipeline  # noqa: E402
from mmrag.questions import QUESTIONS as SYNTHETIC  # noqa: E402
from mmrag.store import ELEMENTS  # noqa: E402
from mmrag.text import numbers_in  # noqa: E402

census_dir, synthetic_dir, repo = sys.argv[1], sys.argv[2], Path(sys.argv[3])
K = 6


def literal(path: Path, name: str = "QUESTIONS"):
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == name:
            return ast.literal_eval(node.value)


def holds(e, gold):
    return any(abs(n - gold) < 1e-9 for n in numbers_in(f"{e.content}\n{e.summary}"))


# (set, qid, question, hit predicate)
cases = []
for qid, _kind, q, gold in literal(repo / "scripts" / "real_doc_eval.py"):
    cases.append(("census-R (dev)", qid, q, lambda e, g=gold: holds(e, g)))
for qid, q, gold, pages in literal(repo / "scripts" / "real_doc_heldout.py"):
    cases.append(("census-H (seen)", qid, q, lambda e, g=gold, p=set(pages): e.page in p and holds(e, g)))
for qid, q, gold, pages in literal(repo / "scripts" / "real_doc_heldout.py", "FRESH"):
    cases.append(("census-F (fresh)", qid, q, lambda e, g=gold, p=set(pages): e.page in p and holds(e, g)))
for qid, q, gold, pages in literal(repo / "scripts" / "real_doc_heldout.py", "FRESH2"):
    cases.append(("census-G (fresh2)", qid, q, lambda e, g=gold, p=set(pages): e.page in p and holds(e, g)))
for sq in SYNTHETIC:
    gold_pages = set(sq.sources)
    cases.append(("synthetic (dev)", sq.qid, sq.question, lambda e, gp=gold_pages: (e.source, e.page) in gp))


def rankings(store, question):
    items = store._items(ELEMENTS)
    pool = min(len(items), max(4 * K, 20))
    dense = store._collections[ELEMENTS].query(
        query_embeddings=store.embedder.embed([question]), n_results=pool, include=["distances"]
    )["ids"][0]
    lexical = store._lexical(ELEMENTS, question, pool)
    return items, dense, lexical


def rrf(dense, lexical, w_dense=1.0, w_lex=1.0, c=60):
    fused = {}
    for weight, ranking in ((w_dense, dense), (w_lex, lexical)):
        for rank, i in enumerate(ranking):
            fused[i] = fused.get(i, 0.0) + weight / (c + rank)
    return sorted(fused, key=fused.__getitem__, reverse=True)


def protected(dense, lexical, m_lex, m_dense):
    """Each ranker's top few are kept; the rest of the k slots go by fusion order."""
    out = []
    for i in lexical[:m_lex] + dense[:m_dense] + rrf(dense, lexical):
        if i not in out:
            out.append(i)
    return out


VARIANTS = {
    "plain rrf": lambda d, l: rrf(d, l),
    "lex only": lambda d, l: l,
    "dense only": lambda d, l: d,
    "w_dense .5": lambda d, l: rrf(d, l, w_dense=0.5),
    "prot 1+1": lambda d, l: protected(d, l, 1, 1),
    "prot 2+1": lambda d, l: protected(d, l, 2, 1),
    "prot 2+2": lambda d, l: protected(d, l, 2, 2),
    "prot 3+1": lambda d, l: protected(d, l, 3, 1),
    "prot 3+2": lambda d, l: protected(d, l, 3, 2),
}

stores = {"census": Pipeline(index_dir=census_dir).index, "synthetic": Pipeline(index_dir=synthetic_dir).index}
results = {}  # (set, variant) -> list of (qid, rank or None)
for set_name, qid, question, hit in cases:
    store = stores["synthetic" if set_name.startswith("synthetic") else "census"]
    items, dense, lexical = rankings(store, question)
    for name, rule in VARIANTS.items():
        ranking = rule(dense, lexical)
        rank = next((r for r, i in enumerate(ranking, 1) if i in items and hit(items[i])), None)
        results.setdefault((set_name, name), []).append((qid, rank))

sets = ["census-R (dev)", "synthetic (dev)", "census-H (seen)", "census-F (fresh)", "census-G (fresh2)"]
print(f"answer-bearing element in the top {K} (pool {max(4 * K, 20)})")
print(f"{'variant':12s} " + " ".join(f"{s:>16s}" for s in sets))
for name in VARIANTS:
    cells = []
    for s in sets:
        rows = results[(s, name)]
        cells.append(f"{sum(1 for _, r in rows if r and r <= K)}/{len(rows)}")
    print(f"{name:12s} " + " ".join(f"{c:>16s}" for c in cells))

print("\nper-question ranks (- = not in the fused pool)")
for s in sets:
    print(f"\n{s}")
    qids = [q for q, _ in results[(s, 'plain rrf')]]
    print("qid  " + " ".join(f"{n:>10s}" for n in VARIANTS))
    for idx, qid in enumerate(qids):
        print(f"{qid:4s} " + " ".join(f"{str(results[(s, n)][idx][1] or '-'):>10s}" for n in VARIANTS))
