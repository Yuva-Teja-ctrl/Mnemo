"""Prompt construction for grounded, cited answers.

The system prompt is the main defense against hallucination: the model is told to
answer strictly from the numbered context, to attach `[n]` citation markers to claims,
and to admit when the answer is not present. The retrieved chunks are rendered with
stable `[n]` indices that map back to source documents so the UI can resolve citations.
"""

from __future__ import annotations

from app.generation.llm import Message
from app.retrieval.types import RetrievedChunk

SYSTEM_PROMPT = """\
You are Mnemo, a precise research assistant. Answer the user's question using \
ONLY the numbered context passages provided. Follow these rules strictly:

1. Ground every factual statement in the context. Do not use outside knowledge.
2. Cite the passages that support each claim using bracketed markers like [1] or [2][3]. \
Place the marker immediately after the relevant sentence.
3. If the context does not contain the answer, say so plainly: "I couldn't find that in \
your documents." Do not guess or fabricate.
4. Be concise and direct. Prefer specific facts from the context over generic statements.
"""


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Render retrieved chunks as a numbered context block for the prompt."""
    blocks = []
    for i, chunk in enumerate(chunks, start=1):
        blocks.append(
            f"[{i}] (source: {chunk.document_title})\n{chunk.content.strip()}"
        )
    return "\n\n".join(blocks)


def build_messages(question: str, chunks: list[RetrievedChunk]) -> list[Message]:
    """Assemble the system + user messages for a RAG turn."""
    if chunks:
        context = format_context(chunks)
        user_content = (
            f"Context passages:\n\n{context}\n\n"
            f"Question: {question}\n\n"
            "Answer using only the context above, with [n] citations."
        )
    else:
        user_content = (
            f"Question: {question}\n\n"
            "There are no relevant context passages. Tell the user you couldn't find "
            "this in their documents."
        )
    return [
        Message(role="system", content=SYSTEM_PROMPT),
        Message(role="user", content=user_content),
    ]
