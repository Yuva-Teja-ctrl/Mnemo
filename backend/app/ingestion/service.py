"""Orchestrates the ingestion pipeline: parse -> chunk -> embed -> store."""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.embeddings import embed_documents
from app.ingestion import parsers
from app.ingestion.chunker import chunk_text
from app.models import Chunk, Document

settings = get_settings()


async def ingest_document(
    session: AsyncSession,
    *,
    data: bytes,
    filename: str,
    content_type: str,
    title: str | None = None,
) -> Document:
    """Parse, chunk, embed, and persist a document and its chunks.

    Returns the created Document (with its chunks populated).
    """
    kind = parsers.detect_kind(content_type, filename)
    text = parsers.parse(data, kind)

    chunks = chunk_text(text, settings.chunk_size, settings.chunk_overlap)
    if not chunks:
        raise ValueError("Document produced no extractable text.")

    embeddings = embed_documents([c.text for c in chunks])

    document = Document(
        title=title or filename,
        source=filename,
        content_type=kind,
    )
    document.chunks = [
        Chunk(chunk_index=c.index, content=c.text, embedding=emb)
        for c, emb in zip(chunks, embeddings, strict=True)
    ]

    session.add(document)
    await session.commit()
    # Refresh only the server-generated timestamp. A full refresh would expire the
    # already-populated `chunks` relationship, and reading it later (e.g. to count
    # chunks) would trigger a lazy load — which async sessions cannot do outside an
    # await, raising MissingGreenlet. The chunks list is already in memory here.
    await session.refresh(document, attribute_names=["created_at"])
    return document
