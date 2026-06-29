"""Orchestrates the full retrieval pipeline.

    query
      ├── vector_search ──┐
      │                   ├── reciprocal_rank_fusion ── cross-encoder rerank ── top_k
      └── keyword_search ─┘

Both base searches run concurrently. Fusion merges them into a high-recall shortlist;
the cross-encoder then re-ranks for precision. `rerank` can be disabled to measure the
contribution of each stage (used by the evals harness).
"""

from __future__ import annotations

import asyncio

from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.retrieval import reranker
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.search import keyword_search, vector_search
from app.retrieval.types import RetrievedChunk

settings = get_settings()


async def retrieve(
    session: AsyncSession,
    query: str,
    *,
    top_k: int | None = None,
    candidate_k: int | None = None,
    use_reranker: bool = True,
) -> list[RetrievedChunk]:
    """Run hybrid retrieval and return the most relevant chunks for `query`."""
    candidate_k = candidate_k or settings.retrieval_top_k
    top_k = top_k or settings.rerank_top_k

    vector_results, keyword_results = await asyncio.gather(
        vector_search(session, query, candidate_k),
        keyword_search(session, query, candidate_k),
    )

    fused = reciprocal_rank_fusion([vector_results, keyword_results])

    if not use_reranker:
        return fused[:top_k]

    # Re-ranking is CPU-bound; run it off the event loop.
    return await asyncio.to_thread(reranker.rerank, query, fused[:candidate_k], top_k)
