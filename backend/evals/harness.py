"""Retrieval evaluation harness.

Ingests a labeled corpus into a fresh schema, then evaluates several retrieval
configurations on the same question set so their contributions are directly comparable:

    vector_only      — dense semantic search alone
    keyword_only     — full-text search alone
    hybrid           — vector + keyword fused with RRF (no re-ranker)
    hybrid_rerank    — hybrid + cross-encoder re-ranking (the production config)

Run with:  python -m evals.harness
Requires the database to be running and reachable.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from pathlib import Path

from sqlalchemy import text

from app.db import Base, async_session_factory, engine
from app.ingestion.service import ingest_document
from app.retrieval.search import keyword_search, vector_search
from app.retrieval.service import retrieve
from app.retrieval.types import RetrievedChunk
from evals.metrics import aggregate

DATASET_PATH = Path(__file__).parent / "dataset.json"
TOP_K = 5

# Each config maps a query -> ranked chunk list (top-K), using the production code.
Retriever = Callable[[object, str], Awaitable[list[RetrievedChunk]]]


def _build_configs() -> dict[str, Retriever]:
    async def vector_only(session, q):
        return await vector_search(session, q, TOP_K)

    async def keyword_only(session, q):
        return await keyword_search(session, q, TOP_K)

    async def hybrid(session, q):
        return await retrieve(session, q, top_k=TOP_K, use_reranker=False)

    async def hybrid_rerank(session, q):
        return await retrieve(session, q, top_k=TOP_K, use_reranker=True)

    return {
        "vector_only": vector_only,
        "keyword_only": keyword_only,
        "hybrid": hybrid,
        "hybrid_rerank": hybrid_rerank,
    }


async def _reset_and_ingest(corpus: list[dict]) -> None:
    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)

    async with async_session_factory() as session:
        for doc in corpus:
            await ingest_document(
                session,
                data=doc["content"].encode("utf-8"),
                filename=doc["filename"],
                content_type="text/markdown",
            )


def _agg_row(stored: dict | None) -> list[str]:
    """Format a stored AggregateMetrics dict into a table row."""
    if not stored:
        return ["0", "0.000", "0.000", "0.000", "0.000"]
    return [
        str(stored["n"]),
        f"{stored['hit_at_1']:.3f}",
        f"{stored['hit_at_3']:.3f}",
        f"{stored['hit_at_5']:.3f}",
        f"{stored['mrr']:.3f}",
    ]


def _print_table(title: str, rows: list[tuple[str, list[str]]]) -> None:
    header = ["config", "n", "hit@1", "hit@3", "hit@5", "MRR"]
    widths = [
        max(len(header[i]), max((len(r[1][i - 1]) if i else len(r[0])) for r in rows))
        for i in range(len(header))
    ]
    print(f"\n{title}")

    def fmt(cells: list[str]) -> str:
        return "  ".join(c.ljust(widths[i]) for i, c in enumerate(cells))

    print(fmt(header))
    print("  ".join("-" * w for w in widths))
    for name, cells in rows:
        print(fmt([name, *cells]))


async def main() -> None:
    data = json.loads(DATASET_PATH.read_text())
    questions = data["questions"]
    print(f"Loaded {len(data['corpus'])} docs, {len(questions)} questions.")

    await _reset_and_ingest(data["corpus"])

    configs = _build_configs()
    overall_rows: list[tuple[str, list[str]]] = []
    results_dump: dict[str, dict] = {}

    for name, retriever in configs.items():
        per_query: list[tuple[list[str], str]] = []
        by_category: dict[str, list[tuple[list[str], str]]] = {}
        async with async_session_factory() as session:
            for item in questions:
                chunks = await retriever(session, item["question"])
                contents = [c.content for c in chunks]
                span = item["answer_span"]
                per_query.append((contents, span))
                by_category.setdefault(item["category"], []).append((contents, span))

        agg = aggregate(per_query)
        overall_rows.append((name, agg.as_row()))
        results_dump[name] = {
            "overall": agg.__dict__,
            "by_category": {c: aggregate(v).__dict__ for c, v in by_category.items()},
        }

    _print_table("=== Overall retrieval quality ===", overall_rows)

    # Per-category view highlights *where* each strategy wins (e.g. keyword search
    # on rare-term/numeric queries, vector search on paraphrased/semantic ones).
    categories = sorted({q["category"] for q in questions})
    for cat in categories:
        rows = [
            (name, _agg_row(results_dump[name]["by_category"].get(cat)))
            for name in configs
        ]
        _print_table(f"=== Category: {cat} ===", rows)

    print("\nWriting evals/results.json ...")
    (Path(__file__).parent / "results.json").write_text(json.dumps(results_dump, indent=2))
    await engine.dispose()
    print("Done.")


if __name__ == "__main__":
    asyncio.run(main())
