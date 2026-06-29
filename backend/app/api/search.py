"""Retrieval endpoint — exposes hybrid search directly for inspection and evals."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.db import get_session
from app.retrieval.service import retrieve
from app.schemas import RetrievedChunkOut, SearchRequest

router = APIRouter(prefix="/search", tags=["retrieval"])


@router.post("", response_model=list[RetrievedChunkOut])
async def search(
    request: SearchRequest,
    session: AsyncSession = Depends(get_session),
) -> list[RetrievedChunkOut]:
    """Return the most relevant chunks for a query (hybrid retrieval + re-ranking)."""
    chunks = await retrieve(
        session,
        request.query,
        top_k=request.top_k,
        use_reranker=request.use_reranker,
    )
    return [RetrievedChunkOut(**vars(c)) for c in chunks]
