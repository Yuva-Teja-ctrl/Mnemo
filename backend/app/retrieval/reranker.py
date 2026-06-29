"""Cross-encoder re-ranking.

First-stage retrieval (vector + keyword) optimizes for *recall*: get the right chunks
somewhere in the top ~20. A cross-encoder then re-scores each (query, chunk) pair by
encoding them *together*, which is far more accurate than comparing independent
embeddings, at the cost of running the model once per candidate. We therefore only
re-rank the fused shortlist, then keep the top `top_k`.
"""

from __future__ import annotations

from functools import lru_cache

from app.config import get_settings
from app.retrieval.types import RetrievedChunk


@lru_cache(maxsize=1)
def _get_reranker():
    from sentence_transformers import CrossEncoder

    settings = get_settings()
    return CrossEncoder(settings.reranker_model)


def rerank(
    query: str, candidates: list[RetrievedChunk], top_k: int
) -> list[RetrievedChunk]:
    """Re-score candidates with a cross-encoder and return the top_k."""
    if not candidates:
        return []

    model = _get_reranker()
    pairs = [(query, c.content) for c in candidates]
    scores = model.predict(pairs)

    for chunk, score in zip(candidates, scores, strict=True):
        chunk.score = float(score)

    candidates.sort(key=lambda c: c.score, reverse=True)
    return candidates[:top_k]
