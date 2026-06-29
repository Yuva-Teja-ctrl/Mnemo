"""Reciprocal Rank Fusion (RRF) for combining ranked result lists.

Vector similarity and full-text `ts_rank` are on incomparable scales, so naively
adding their scores is meaningless. RRF instead combines lists using only each item's
*rank position*:

    score(d) = sum over lists of  1 / (k + rank_d)

where rank is 1-based and `k` is a smoothing constant (60 is the value from the
original RRF paper). This is simple, robust, and parameter-light.
"""

from __future__ import annotations

from collections.abc import Sequence

from app.retrieval.types import RetrievedChunk

RRF_K = 60


def reciprocal_rank_fusion(
    result_lists: Sequence[Sequence[RetrievedChunk]],
    k: int = RRF_K,
) -> list[RetrievedChunk]:
    """Fuse multiple ranked lists into one, deduplicating by chunk_id."""
    fused_scores: dict[int, float] = {}
    chunks_by_id: dict[int, RetrievedChunk] = {}
    sources_by_id: dict[int, set[str]] = {}

    for results in result_lists:
        for rank, chunk in enumerate(results, start=1):
            fused_scores[chunk.chunk_id] = (
                fused_scores.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank)
            )
            chunks_by_id.setdefault(chunk.chunk_id, chunk)
            sources_by_id.setdefault(chunk.chunk_id, set()).add(chunk.source)

    fused: list[RetrievedChunk] = []
    for chunk_id, score in fused_scores.items():
        chunk = chunks_by_id[chunk_id]
        chunk.score = score
        chunk.source = "+".join(sorted(s for s in sources_by_id[chunk_id] if s))
        fused.append(chunk)

    fused.sort(key=lambda c: c.score, reverse=True)
    return fused
