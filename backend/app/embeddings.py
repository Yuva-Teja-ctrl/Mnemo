"""Local embedding model wrapper (sentence-transformers / BGE).

The model is loaded lazily on first use and cached for the process lifetime so the
weights are only loaded once. BGE retrieval models are asymmetric: queries should be
prefixed with a short instruction while passages are embedded as-is. Getting this
right is a small change with a measurable impact on retrieval quality.
"""

from __future__ import annotations

from functools import lru_cache

from app.config import get_settings

# Recommended retrieval instruction for BGE English models.
_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


@lru_cache(maxsize=1)
def _get_model():
    # Imported lazily so importing this module (e.g. in tests) doesn't pull in torch.
    from sentence_transformers import SentenceTransformer

    settings = get_settings()
    return SentenceTransformer(settings.embedding_model)


def embed_documents(texts: list[str]) -> list[list[float]]:
    """Embed passages for storage. Vectors are L2-normalized for cosine similarity."""
    if not texts:
        return []
    model = _get_model()
    vectors = model.encode(
        texts, normalize_embeddings=True, show_progress_bar=False
    )
    return [v.tolist() for v in vectors]


def embed_query(query: str) -> list[float]:
    """Embed a search query with the BGE retrieval instruction prefix."""
    model = _get_model()
    vector = model.encode(
        _QUERY_INSTRUCTION + query,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vector.tolist()
