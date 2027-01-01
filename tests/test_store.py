from mmrag.store import fuse_rankings


def test_a_top_lexical_hit_missing_from_the_dense_list_is_kept():
    """Plain reciprocal-rank fusion puts items found by both rankings first; an answer that
    only the lexical ranking finds, at the top, must still make the list."""
    dense = [f"d{i}" for i in range(20)] + ["shared"]
    lexical = ["answer"] + [f"d{i}" for i in range(20)]
    ranked, _ = fuse_rankings(dense, lexical, k=6)
    assert ranked[0] == "answer"
    assert len(ranked) == 6


def test_protected_slots_then_fusion_order_without_duplicates():
    dense = ["a", "b", "c", "d"]
    lexical = ["b", "x", "a", "y"]
    ranked, fused = fuse_rankings(dense, lexical, k=5)
    # lexical top two (b, x), dense top one (a), then by fused score
    assert ranked[:3] == ["b", "x", "a"]
    assert len(set(ranked)) == len(ranked) == 5
    assert fused["b"] > fused["x"]


def test_k_smaller_than_the_protected_slots():
    ranked, _ = fuse_rankings(["a", "b"], ["c", "d"], k=1)
    assert ranked == ["c"]


def test_empty_rankings():
    assert fuse_rankings([], [], k=6) == ([], {})
