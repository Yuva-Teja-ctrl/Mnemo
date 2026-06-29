"""Retrieval quality metrics.

A retrieved chunk counts as *relevant* if it contains the labeled answer span (a
short, distinctive substring of the ground-truth answer). This keeps relevance
judgments objective and independent of chunk-id churn between runs.
"""

from __future__ import annotations

from dataclasses import dataclass


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def is_relevant(chunk_content: str, answer_span: str) -> bool:
    return _normalize(answer_span) in _normalize(chunk_content)


def first_relevant_rank(contents: list[str], answer_span: str) -> int | None:
    """1-based rank of the first relevant chunk, or None if absent."""
    for rank, content in enumerate(contents, start=1):
        if is_relevant(content, answer_span):
            return rank
    return None


def hit_at_k(contents: list[str], answer_span: str, k: int) -> float:
    """1.0 if a relevant chunk appears in the top k, else 0.0."""
    rank = first_relevant_rank(contents[:k], answer_span)
    return 1.0 if rank is not None else 0.0


def reciprocal_rank(contents: list[str], answer_span: str) -> float:
    """1 / rank of the first relevant chunk (0 if none) — the per-query MRR term."""
    rank = first_relevant_rank(contents, answer_span)
    return 1.0 / rank if rank is not None else 0.0


@dataclass
class AggregateMetrics:
    n: int
    hit_at_1: float
    hit_at_3: float
    hit_at_5: float
    mrr: float

    def as_row(self) -> list[str]:
        return [
            str(self.n),
            f"{self.hit_at_1:.3f}",
            f"{self.hit_at_3:.3f}",
            f"{self.hit_at_5:.3f}",
            f"{self.mrr:.3f}",
        ]


def aggregate(per_query: list[tuple[list[str], str]]) -> AggregateMetrics:
    """Compute mean metrics over (retrieved_contents, answer_span) pairs."""
    n = len(per_query)
    if n == 0:
        return AggregateMetrics(0, 0.0, 0.0, 0.0, 0.0)
    return AggregateMetrics(
        n=n,
        hit_at_1=sum(hit_at_k(c, a, 1) for c, a in per_query) / n,
        hit_at_3=sum(hit_at_k(c, a, 3) for c, a in per_query) / n,
        hit_at_5=sum(hit_at_k(c, a, 5) for c, a in per_query) / n,
        mrr=sum(reciprocal_rank(c, a) for c, a in per_query) / n,
    )
