"""Orchestrates a RAG turn: retrieve -> build prompt -> stream a cited answer.

Yields structured events so the transport layer (SSE) and the UI can react
progressively: sources arrive first (instant citation panel), then answer tokens
stream in, then a terminal event.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.generation.llm import LLMClient, MissingAPIKeyError, get_llm_client
from app.generation.prompt import build_messages
from app.retrieval.service import retrieve


def _serialize_source(rank: int, chunk: Any) -> dict[str, Any]:
    return {
        "marker": rank,
        "chunk_id": chunk.chunk_id,
        "document_id": chunk.document_id,
        "document_title": chunk.document_title,
        "chunk_index": chunk.chunk_index,
        "content": chunk.content,
        "score": chunk.score,
    }


async def answer_question(
    session: AsyncSession,
    question: str,
    *,
    top_k: int | None = None,
    client: LLMClient | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """Stream a grounded, cited answer to `question` as a sequence of events."""
    chunks = await retrieve(session, question, top_k=top_k)

    # 1) Emit sources up front so the UI can render the citation panel immediately.
    yield {
        "type": "sources",
        "sources": [_serialize_source(i, c) for i, c in enumerate(chunks, start=1)],
    }

    # 2) Stream the answer tokens.
    try:
        client = client or get_llm_client()
        messages = build_messages(question, chunks)
        async for delta in client.stream_chat(messages):
            yield {"type": "token", "text": delta}
    except MissingAPIKeyError as exc:
        yield {"type": "error", "message": str(exc)}
        return
    except Exception as exc:  # noqa: BLE001 - surface provider errors to the client
        yield {"type": "error", "message": f"Generation failed: {exc}"}
        return

    yield {"type": "done"}
