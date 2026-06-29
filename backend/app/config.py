"""Application configuration loaded from environment / .env."""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # Database
    database_url: str = (
        "postgresql+asyncpg://mnemo:mnemo@localhost:5432/mnemo"
    )

    # Models (run locally via sentence-transformers)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384  # bge-small-en-v1.5 output dimension
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Generation LLM
    llm_provider: Literal["openai", "anthropic", "groq"] = "groq"
    llm_model: str = "llama-3.3-70b-versatile"
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    groq_api_key: str = ""

    # Retrieval tuning
    retrieval_top_k: int = 20
    rerank_top_k: int = 5
    chunk_size: int = 800
    chunk_overlap: int = 120


@lru_cache
def get_settings() -> Settings:
    return Settings()
