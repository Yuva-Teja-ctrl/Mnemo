"""Document ingestion and management endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db import get_session
from app.ingestion import parsers
from app.ingestion.service import ingest_document
from app.models import Chunk, Document
from app.schemas import DocumentOut

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("", response_model=DocumentOut, status_code=201)
async def upload_document(
    file: UploadFile = File(...),
    title: str | None = Form(default=None),
    session: AsyncSession = Depends(get_session),
) -> DocumentOut:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file.")
    try:
        document = await ingest_document(
            session,
            data=data,
            filename=file.filename or "upload",
            content_type=file.content_type or "application/octet-stream",
            title=title,
        )
    except parsers.UnsupportedFileError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return DocumentOut(
        id=document.id,
        title=document.title,
        source=document.source,
        content_type=document.content_type,
        chunk_count=len(document.chunks),
        created_at=document.created_at,
    )


@router.get("", response_model=list[DocumentOut])
async def list_documents(
    session: AsyncSession = Depends(get_session),
) -> list[DocumentOut]:
    count_subq = (
        select(Chunk.document_id, func.count(Chunk.id).label("chunk_count"))
        .group_by(Chunk.document_id)
        .subquery()
    )
    rows = await session.execute(
        select(Document, func.coalesce(count_subq.c.chunk_count, 0))
        .outerjoin(count_subq, Document.id == count_subq.c.document_id)
        .order_by(Document.created_at.desc())
    )
    return [
        DocumentOut(
            id=doc.id,
            title=doc.title,
            source=doc.source,
            content_type=doc.content_type,
            chunk_count=chunk_count,
            created_at=doc.created_at,
        )
        for doc, chunk_count in rows.all()
    ]


@router.delete("/{document_id}", status_code=204)
async def delete_document(
    document_id: int,
    session: AsyncSession = Depends(get_session),
) -> None:
    result = await session.execute(
        delete(Document).where(Document.id == document_id)
    )
    if result.rowcount == 0:
        raise HTTPException(status_code=404, detail="Document not found.")
    await session.commit()
