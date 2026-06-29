"""End-to-end smoke test: schema -> ingest -> hybrid retrieve + rerank.

Runs against the live Postgres+pgvector container. Generation (LLM) is intentionally
excluded because it requires a provider API key; everything up to retrieval is exercised
with real embeddings and a real cross-encoder.
"""

import asyncio

from sqlalchemy import text

from app.db import Base, async_session_factory, engine
from app.ingestion.service import ingest_document
from app.retrieval.service import retrieve

DOCS = [
    (
        "creatine.md",
        b"# Creatine\n\nCreatine increases water retention inside muscle cells, "
        b"which can boost strength output. It is one of the most researched "
        b"supplements and is considered safe for healthy adults.\n\n"
        b"## Dosing\n\nA common protocol is 5 grams per day with no loading phase.",
    ),
    (
        "sleep.md",
        b"# Sleep\n\nDeep sleep is when most physical recovery happens. Growth "
        b"hormone is released during slow-wave sleep. Aim for 7 to 9 hours nightly "
        b"to support muscle repair and cognitive function.",
    ),
    (
        "taxes.md",
        b"# Taxes\n\nA Roth IRA uses after-tax contributions and grows tax-free. "
        b"Withdrawals in retirement are not taxed, unlike a traditional IRA.",
    ),
]


async def main() -> None:
    # Fresh schema.
    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)

    async with async_session_factory() as session:
        for filename, data in DOCS:
            doc = await ingest_document(
                session, data=data, filename=filename, content_type="text/markdown"
            )
            print(f"  ingested {filename!r}: {len(doc.chunks)} chunk(s)")

    print("\nQuery: 'how much creatine should I take daily?'")
    async with async_session_factory() as session:
        results = await retrieve(
            session, "how much creatine should I take daily?", top_k=3
        )
    for r in results:
        print(f"  [{r.source:16}] score={r.score:+.3f} :: {r.content[:70]!r}")

    assert results, "retrieval returned nothing"
    top = results[0]
    assert "creatine" in top.content.lower() or "5 grams" in top.content.lower(), (
        f"top result is off-topic: {top.content!r}"
    )
    print("\nE2E OK: relevant creatine chunk ranked first.")
    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
