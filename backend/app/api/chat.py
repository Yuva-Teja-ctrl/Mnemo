"""Chat endpoint — streams a grounded, cited answer via Server-Sent Events."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.db import async_session_factory
from app.generation.service import answer_question

router = APIRouter(prefix="/chat", tags=["chat"])


class ChatRequest(BaseModel):
    question: str
    top_k: int | None = None


async def _event_stream(question: str, top_k: int | None) -> AsyncIterator[str]:
    # Use a dedicated session for the lifetime of the stream rather than a
    # request-scoped dependency, since the generator outlives the handler return.
    async with async_session_factory() as session:
        async for event in answer_question(session, question, top_k=top_k):
            yield f"data: {json.dumps(event)}\n\n"


@router.post("")
async def chat(request: ChatRequest) -> StreamingResponse:
    return StreamingResponse(
        _event_stream(request.question, request.top_k),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
