# Evaluation Harness

This is the part of the project that turns "I built a RAG app" into "I measured and
improved a RAG system." It evaluates retrieval quality on a labeled question set and,
crucially, **compares retrieval strategies head-to-head** so every architectural choice
is justified by data rather than vibes.

## What it measures

For each question, a short distinctive `answer_span` defines ground truth: a retrieved
chunk is *relevant* if it contains that span. From that we compute:

- **hit@1 / hit@3 / hit@5** — did a relevant chunk appear in the top *k*?
- **MRR** — mean reciprocal rank of the first relevant chunk.

## Configurations compared

| Config           | Description                                            |
|------------------|--------------------------------------------------------|
| `vector_only`    | Dense semantic search alone                            |
| `keyword_only`   | Postgres full-text search alone                        |
| `hybrid`         | Vector + keyword fused with Reciprocal Rank Fusion     |
| `hybrid_rerank`  | Hybrid + cross-encoder re-ranking (production default) |

Results are also broken down **by question category** (`semantic`, `numeric`,
`keyword`) — this is where the story lands: keyword search tends to win on rare-term
and numeric queries, dense search wins on paraphrased/semantic queries, and the hybrid
+ re-rank config should be at or near the top across all of them.

## Running it

```bash
# Database must be running and reachable (see project README).
cd backend
python -m evals.harness
```

This ingests the labeled corpus into a fresh schema, runs every configuration over all
questions, prints comparison tables, and writes machine-readable output to
`evals/results.json`.

## Extending

Add documents to `dataset.json["corpus"]` and questions to `dataset.json["questions"]`
(each with an `answer_span` that appears verbatim in some chunk and a `category`). The
harness validates and picks them up automatically.
