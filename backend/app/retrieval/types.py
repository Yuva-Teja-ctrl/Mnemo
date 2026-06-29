"""Shared retrieval data types."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RetrievedChunk:
    """A chunk returned by a retrieval strategy, with provenance and a score."""

    chunk_id: int
    document_id: int
    document_title: str
    chunk_index: int
    content: str
    score: float
    # How this chunk was found, for debugging / explainability in the UI.
    source: str = ""
