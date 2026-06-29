"""FastAPI application entrypoint."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text

# Import models so they are registered on Base.metadata before create_all.
from app import (
    __version__,
    models,  # noqa: F401  (side-effect import)
)
from app.api import chat, documents, search
from app.db import Base, engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Ensure the pgvector extension and tables exist on startup."""
    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.create_all)
    yield
    await engine.dispose()


app = FastAPI(
    title="Mnemo",
    description="A depth-focused RAG knowledge assistant.",
    version=__version__,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(documents.router)
app.include_router(search.router)
app.include_router(chat.router)


@app.get("/health", tags=["system"])
async def health() -> dict[str, str]:
    """Liveness probe with a database round-trip."""
    async with engine.connect() as conn:
        await conn.execute(text("SELECT 1"))
    return {"status": "ok", "version": __version__}
