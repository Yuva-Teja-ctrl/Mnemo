"""Structure-aware recursive text chunking.

Chunk quality is one of the biggest levers on RAG performance. Rather than cutting
on a fixed character count (which splits sentences and destroys meaning), this splitter
recursively tries progressively finer separators — paragraphs, then lines, then
sentences, then words — so chunks stay close to the target size while respecting
natural boundaries. A configurable overlap preserves context across chunk edges.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Ordered from coarsest to finest. We prefer to split on the coarsest boundary
# that keeps pieces under the target size.
_SEPARATORS = ["\n\n", "\n", ". ", " "]


@dataclass(frozen=True)
class Chunk:
    index: int
    text: str


def _split_on(text: str, separator: str) -> list[str]:
    if separator == "":
        return list(text)
    parts = text.split(separator)
    # Re-attach the separator (except for the last part) so we don't lose it.
    return [p + separator if i < len(parts) - 1 else p for i, p in enumerate(parts)]


def _recursive_split(text: str, max_size: int, sep_idx: int = 0) -> list[str]:
    if len(text) <= max_size:
        return [text] if text.strip() else []

    if sep_idx >= len(_SEPARATORS):
        # No separators left; hard-split by character window.
        return [text[i : i + max_size] for i in range(0, len(text), max_size)]

    separator = _SEPARATORS[sep_idx]
    pieces = _split_on(text, separator)

    chunks: list[str] = []
    buffer = ""
    for piece in pieces:
        if len(piece) > max_size:
            # Flush what we have, then split this oversized piece more finely.
            if buffer.strip():
                chunks.append(buffer)
            buffer = ""
            chunks.extend(_recursive_split(piece, max_size, sep_idx + 1))
        elif len(buffer) + len(piece) <= max_size:
            buffer += piece
        else:
            if buffer.strip():
                chunks.append(buffer)
            buffer = piece
    if buffer.strip():
        chunks.append(buffer)
    return chunks


def _apply_overlap(chunks: list[str], overlap: int) -> list[str]:
    if overlap <= 0 or len(chunks) <= 1:
        return chunks
    result = [chunks[0]]
    for prev, current in zip(chunks, chunks[1:], strict=False):
        tail = prev[-overlap:]
        result.append(tail + current)
    return result


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    """Split text into overlapping, boundary-aware chunks.

    Sizes are measured in characters, which is a fast, model-agnostic proxy for tokens.
    """
    normalized = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not normalized:
        return []

    raw = _recursive_split(normalized, chunk_size)
    overlapped = _apply_overlap(raw, chunk_overlap)
    return [
        Chunk(index=i, text=c.strip())
        for i, c in enumerate(overlapped)
        if c.strip()
    ]
