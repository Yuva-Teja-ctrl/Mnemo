-- Validates the real DB layer: schema DDL, generated tsvector, pgvector cosine
-- distance ordering, and full-text search operators — exactly as the ORM produces them.
\set ON_ERROR_STOP on

CREATE EXTENSION IF NOT EXISTS vector;

DROP TABLE IF EXISTS chunks;
DROP TABLE IF EXISTS documents;

CREATE TABLE documents (
    id SERIAL NOT NULL,
    title VARCHAR(512) NOT NULL,
    source VARCHAR(1024) NOT NULL,
    content_type VARCHAR(64) NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL,
    PRIMARY KEY (id)
);

CREATE TABLE chunks (
    id SERIAL NOT NULL,
    document_id INTEGER NOT NULL,
    chunk_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    embedding VECTOR(384) NOT NULL,
    content_tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', content)) STORED NOT NULL,
    PRIMARY KEY (id),
    FOREIGN KEY(document_id) REFERENCES documents (id) ON DELETE CASCADE
);
CREATE INDEX ix_chunks_content_tsv ON chunks USING gin (content_tsv);
CREATE INDEX ix_chunks_document_id ON chunks (document_id);
CREATE INDEX ix_chunks_embedding ON chunks USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);

INSERT INTO documents (id, title, source, content_type) VALUES
  (1, 'Creatine Notes', 'creatine.md', 'markdown'),
  (2, 'Sleep Notes', 'sleep.md', 'markdown');

-- Craft 384-dim vectors. Query target is [1,0,0,...].
--   A: [1,0,...]      -> identical direction  -> smallest cosine distance
--   B: [0,1,0,...]    -> orthogonal           -> larger distance
INSERT INTO chunks (document_id, chunk_index, content, embedding) VALUES
  (1, 0, 'Creatine increases water retention. Take 5 grams daily.',
        ('[1' || repeat(',0',383) || ']')::vector),
  (2, 0, 'Deep sleep releases growth hormone for recovery.',
        ('[0,1' || repeat(',0',382) || ']')::vector);

\echo '--- generated tsvector auto-populated? (expect non-empty) ---'
SELECT id, (content_tsv IS NOT NULL AND content_tsv <> '') AS tsv_ok FROM chunks ORDER BY id;

\echo '--- vector cosine ordering for query [1,0,...] (expect chunk 1 first, distance ~0) ---'
SELECT id, round((embedding <=> ('[1' || repeat(',0',383) || ']')::vector)::numeric, 4) AS cos_dist
FROM chunks ORDER BY embedding <=> ('[1' || repeat(',0',383) || ']')::vector LIMIT 5;

\echo '--- full-text search: websearch_to_tsquery(creatine) (expect only chunk 1) ---'
SELECT id, round(ts_rank(content_tsv, websearch_to_tsquery('english','creatine'))::numeric,4) AS rank
FROM chunks
WHERE content_tsv @@ websearch_to_tsquery('english','creatine')
ORDER BY rank DESC;

\echo '--- ON DELETE CASCADE: deleting document 1 removes its chunks ---'
DELETE FROM documents WHERE id = 1;
SELECT count(*) AS remaining_chunks_for_doc1 FROM chunks WHERE document_id = 1;

\echo 'DB_LAYER_OK'
