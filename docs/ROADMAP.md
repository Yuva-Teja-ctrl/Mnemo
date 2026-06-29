# Roadmap

Milestone checklist for Mnemo. The emphasis is on the parts that separate a real
RAG system from a tutorial demo.

- [x] **1. Foundation** — repo structure, FastAPI app, config, Postgres + pgvector via Docker
- [x] **2. Ingestion** — parse PDF/Markdown/text, structure-aware chunking, local embeddings, storage
- [x] **3. Hybrid retrieval** — vector + full-text search fused with Reciprocal Rank Fusion
- [x] **4. Re-ranking** — cross-encoder second-stage re-ranking
- [x] **5. Generation** — grounded answers with citations, streaming, provider-agnostic LLM
- [x] **6. Evals harness** — labeled QA set + retrieval/answer metrics (the key differentiator)
- [x] **7. Frontend** — Next.js chat UI with upload and citation display
- [x] **8. Polish** — tests, CI, docs, deployment

## Why these choices matter (interview talking points)

- **Hybrid retrieval** beats pure vector search on keyword-heavy / out-of-distribution queries.
- **Re-ranking** trades a little latency for a large precision gain in the top results.
- **Citations** make answers verifiable and build user trust.
- **Evals** let us measure regressions and justify every tuning decision with data.
