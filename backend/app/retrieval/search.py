"""The two base retrieval strategies: dense vector search and keyword search.

Each returns an independently-ranked list of chunks. They are deliberately kept
separate so they can be evaluated in isolation and fused downstream.
"""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.embeddings import embed_query
from app.models import Chunk, Document
from app.retrieval.types import RetrievedChunk


async def vector_search(
    session: AsyncSession, query: str, top_k: int
) -> list[RetrievedChunk]:
    """Semantic search via cosine distance over chunk embeddings (pgvector)."""
    query_vec = embed_query(query)
    distance = Chunk.embedding.cosine_distance(query_vec).label("distance")

    stmt = (
        select(
            Chunk.id,
            Chunk.document_id,
            Document.title,
            Chunk.chunk_index,
            Chunk.content,
            distance,
        )
        .join(Document, Document.id == Chunk.document_id)
        .order_by(distance)
        .limit(top_k)
    )
    rows = (await session.execute(stmt)).all()
    return [
        RetrievedChunk(
            chunk_id=r.id,
            document_id=r.document_id,
            document_title=r.title,
            chunk_index=r.chunk_index,
            content=r.content,
            # Convert cosine distance (0=identical) to a similarity for readability.
            score=1.0 - float(r.distance),
            source="vector",
        )
        for r in rows
    ]


async def keyword_search(
    session: AsyncSession, query: str, top_k: int
) -> list[RetrievedChunk]:
    """Lexical search via Postgres full-text search (ts_rank over the tsvector)."""
    ts_query = func.websearch_to_tsquery("english", query)
    rank = func.ts_rank(Chunk.content_tsv, ts_query).label("rank")

    stmt = (
        select(
            Chunk.id,
            Chunk.document_id,
            Document.title,
            Chunk.chunk_index,
            Chunk.content,
            rank,
        )
        .join(Document, Document.id == Chunk.document_id)
        .where(Chunk.content_tsv.op("@@")(ts_query))
        .order_by(rank.desc())
        .limit(top_k)
    )
    rows = (await session.execute(stmt)).all()
    return [
        RetrievedChunk(
            chunk_id=r.id,
            document_id=r.document_id,
            document_title=r.title,
            chunk_index=r.chunk_index,
            content=r.content,
            score=float(r.rank),
            source="keyword",
        )
        for r in rows
    ]
