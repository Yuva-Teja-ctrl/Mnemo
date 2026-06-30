"""Async database engine, session factory, and ORM base.

Supports both a local Postgres (e.g. the Docker container) and managed cloud
providers such as Neon or Supabase. Cloud providers require TLS and hand out
libpq-style connection strings containing `sslmode`/`channel_binding` query
parameters, which the asyncpg driver does not understand. We strip those params
and translate them into an explicit SSL context so the same `DATABASE_URL` works
whether it points at localhost or the cloud.
"""

import ssl
from collections.abc import AsyncGenerator
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from app.config import get_settings

settings = get_settings()

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", ""}


def _prepare_connection(url: str) -> tuple[str, dict]:
    """Return an asyncpg-compatible URL and connect_args, handling TLS for cloud DBs."""
    parts = urlsplit(url)
    query = dict(parse_qsl(parts.query))

    # asyncpg rejects these libpq-only params; capture and remove them.
    sslmode = query.pop("sslmode", None)
    query.pop("channel_binding", None)

    clean_url = urlunsplit(
        (parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment)
    )

    connect_args: dict = {}
    host = parts.hostname or ""
    # Use TLS when the provider asked for it, or whenever the host is remote.
    needs_ssl = (sslmode not in (None, "disable", "allow")) or (
        host not in _LOCAL_HOSTS
    )
    if needs_ssl:
        connect_args["ssl"] = ssl.create_default_context()

    return clean_url, connect_args


_url, _connect_args = _prepare_connection(settings.database_url)

engine = create_async_engine(_url, pool_pre_ping=True, connect_args=_connect_args)
async_session_factory = async_sessionmaker(
    engine, class_=AsyncSession, expire_on_commit=False
)


class Base(DeclarativeBase):
    """Base class for all ORM models."""


async def get_session() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency that yields a database session."""
    async with async_session_factory() as session:
        yield session
