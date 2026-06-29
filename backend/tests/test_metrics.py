from evals.metrics import (
    aggregate,
    first_relevant_rank,
    hit_at_k,
    is_relevant,
    reciprocal_rank,
)


def test_is_relevant_normalizes_whitespace_and_case():
    assert is_relevant("Getting   Things\nDone today", "getting things done")
    assert not is_relevant("unrelated content", "getting things done")


def test_first_relevant_rank():
    contents = ["nope", "the answer is 42", "more"]
    assert first_relevant_rank(contents, "answer is 42") == 2
    assert first_relevant_rank(contents, "missing") is None


def test_hit_at_k_respects_cutoff():
    contents = ["x", "relevant span", "y"]
    assert hit_at_k(contents, "relevant span", 1) == 0.0
    assert hit_at_k(contents, "relevant span", 2) == 1.0


def test_reciprocal_rank():
    contents = ["x", "y", "the span"]
    assert reciprocal_rank(contents, "the span") == 1 / 3
    assert reciprocal_rank(contents, "absent") == 0.0


def test_aggregate_means():
    per_query = [
        (["the span"], "the span"),       # relevant @1
        (["x", "the span"], "the span"),  # relevant @2
        (["x", "y"], "missing"),          # never relevant
    ]
    agg = aggregate(per_query)
    assert agg.n == 3
    assert abs(agg.hit_at_1 - 1 / 3) < 1e-9
    assert abs(agg.hit_at_3 - 2 / 3) < 1e-9
    assert abs(agg.mrr - (1.0 + 0.5 + 0.0) / 3) < 1e-9


def test_aggregate_empty():
    agg = aggregate([])
    assert agg.n == 0 and agg.mrr == 0.0
