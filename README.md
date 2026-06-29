# Mnemo 🧠

A depth-focused **Retrieval-Augmented Generation (RAG)** knowledge assistant. Upload your
documents (PDF, Markdown, text), then ask questions and get answers **with citations** that
trace back to the exact source passage.

This is intentionally built beyond the typical "chat with your PDF" demo. The engineering
focus is on the parts that actually determine RAG quality — hybrid retrieval, re-ranking,
grounded citations, and a real evaluation harness that **measures** quality instead of
guessing at it.

---

## Why this is more than a wrapper

Most RAG demos stop at "embed chunks, do a cosine-similarity search, stuff them into a
prompt." This project deliberately implements the techniques that separate a working
retrieval system from a fragile one:

| Technique | What it does | Why it matters |
|---|---|---|
| **Hybrid retrieval** | Dense vector search **and** keyword full-text search, run in parallel | Pure vector search misses exact terms, names, and numbers; keyword search misses paraphrases. Together they cover both. |
| **Reciprocal Rank Fusion** | Merges the two ranked lists by rank position | Vector similarity and `ts_rank` are on different scales and can't be naively added; RRF fuses them robustly. |
| **Cross-encoder re-ranking** | A second-stage model re-scores the shortlist | First-stage retrieval optimizes recall; re-ranking adds precision where it counts — the top results. |
| **Grounded citations** | Every claim carries a `[n]` marker back to a source chunk | Makes answers verifiable and suppresses hallucination. |
| **Evaluation harness** | Labeled QA set + retrieval metrics, comparing strategies head-to-head | Turns "I built RAG" into "I measured and improved RAG." See [`backend/evals`](backend/evals). |

---

## Architecture

```
┌──────────────┐     ┌──────────────────────────────────────────────────────┐
│  Next.js UI  │────▶│  FastAPI backend                                     │
│  upload +    │     │                                                      │
│  streaming   │     │  Ingest:  parse → chunk → embed (BGE) → store        │
│  chat +      │◀────│                                                      │
│  citations   │ SSE │  Query:   ┌ vector search ┐                          │
└──────────────┘     │           ┤               ├ RRF → rerank → LLM (cite)│
                     │           └ keyword search ┘                         │
                     └──────────────────────────────────────────────────────┘
                                          │
                                    ┌─────▼──────┐
                                    │ Postgres + │
                                    │  pgvector  │
                                    └────────────┘
```

## Tech stack

| Layer        | Choice                                                      |
|--------------|-------------------------------------------------------------|
| Backend      | Python 3.11, FastAPI, async SQLAlchemy                      |
| Embeddings   | `sentence-transformers` BGE (`bge-small-en-v1.5`), local    |
| Storage      | Postgres + `pgvector` + full-text search (one database)     |
| Re-ranking   | Cross-encoder (`ms-marco-MiniLM-L-6-v2`), local             |
| Generation   | Provider-agnostic — Groq / OpenAI / Anthropic               |
| Frontend     | Next.js 14 (App Router) + TypeScript                        |
| Tooling      | pytest, ruff, GitHub Actions CI                             |

Embeddings and re-ranking run **locally** (free, no API key, no vendor lock-in). Only the
final answer generation calls a hosted LLM — and that provider is a one-line config change.

---

## Getting started

### 1. Database

```bash
# Requires Docker. Starts Postgres 16 with the pgvector extension.
bash scripts/start_db.sh
# or, if you have the compose plugin:
docker compose up -d
```

### 2. Backend

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

Set your LLM provider in `.env`. The default is **Groq** (free API key from
<https://console.groq.com>):

```ini
LLM_PROVIDER=groq
LLM_MODEL=llama-3.3-70b-versatile
GROQ_API_KEY=your_key_here
```

Run the API (the first request downloads the local models, ~a few hundred MB):

```bash
uvicorn app.main:app --reload
```

Interactive API docs: <http://localhost:8000/docs>

### 3. Frontend

```bash
cd frontend
npm install
cp .env.local.example .env.local   # points at http://localhost:8000 by default
npm run dev
```

Open <http://localhost:3000>, upload a document, and start asking questions.

---

## Evaluating retrieval quality

The evaluation harness is the heart of the project. It ingests a labeled corpus and
compares four retrieval configurations on the same questions:

```bash
cd backend
python -m evals.harness
```

It reports `hit@1 / hit@3 / hit@5` and `MRR`, both overall and broken down by question
category (semantic / numeric / keyword) — showing exactly *where* each strategy wins and
why the hybrid + re-rank configuration is the best all-rounder. Details in
[`backend/evals/README.md`](backend/evals/README.md).

---

## Tests & CI

```bash
cd backend
pytest -q          # unit tests for chunking, fusion, metrics, prompting, generation
ruff check app evals tests
```

GitHub Actions runs the backend lint + tests and the frontend type-check + build on every
push and PR — see [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

---

## Deployment

- **Database:** any managed Postgres with the `pgvector` extension (Supabase, Neon, RDS).
- **Backend:** containerized via [`backend/Dockerfile`](backend/Dockerfile). Deploy to
  Fly.io, Render, or any container host. Mount a volume at `/models` to cache the local
  models across restarts.
- **Frontend:** deploy to Vercel; set `NEXT_PUBLIC_API_URL` to your backend URL.

---

## Project structure

```
mnemo/
├── backend/
│   ├── app/
│   │   ├── ingestion/      # parse → chunk → embed → store
│   │   ├── retrieval/      # vector + keyword search, RRF fusion, re-ranking
│   │   ├── generation/     # provider-agnostic LLM, citation prompt, streaming
│   │   ├── api/            # /documents, /search, /chat (SSE) routers
│   │   ├── models.py       # Document + Chunk (vector + tsvector columns)
│   │   └── main.py
│   ├── evals/              # labeled dataset, metrics, comparison harness
│   └── tests/
├── frontend/               # Next.js + TypeScript UI
├── scripts/                # database launcher
└── docs/                   # roadmap
```

See [`docs/ROADMAP.md`](docs/ROADMAP.md) for the milestone breakdown.
