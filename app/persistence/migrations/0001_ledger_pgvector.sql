CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE TABLE IF NOT EXISTS niblit_ledger_proposals (
    id TEXT PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    status TEXT NOT NULL,
    symbol TEXT NOT NULL,
    payload JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE TABLE IF NOT EXISTS niblit_vectors (
    id BIGSERIAL PRIMARY KEY,
    doc_id TEXT NOT NULL,
    source_doc_id TEXT,
    text_sha256 TEXT,
    content TEXT NOT NULL DEFAULT '',
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    vector vector(384) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

ALTER TABLE niblit_vectors ADD COLUMN IF NOT EXISTS content TEXT NOT NULL DEFAULT '';
ALTER TABLE niblit_vectors ADD COLUMN IF NOT EXISTS source_doc_id TEXT;
ALTER TABLE niblit_vectors ADD COLUMN IF NOT EXISTS text_sha256 TEXT;
ALTER TABLE niblit_vectors ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW();

CREATE UNIQUE INDEX IF NOT EXISTS uq_niblit_vectors_doc_id
    ON niblit_vectors (doc_id);

CREATE INDEX IF NOT EXISTS idx_niblit_vectors_embedding_hnsw
    ON niblit_vectors USING hnsw (vector vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_niblit_vectors_content_trgm
    ON niblit_vectors USING gin (content gin_trgm_ops);

CREATE TABLE IF NOT EXISTS niblit_ast_symbols (
    id BIGSERIAL PRIMARY KEY,
    repo_id TEXT NOT NULL,
    file_path TEXT NOT NULL,
    language TEXT NOT NULL,
    kind TEXT NOT NULL,
    name TEXT NOT NULL,
    qualified_name TEXT NOT NULL,
    signature TEXT NOT NULL DEFAULT '',
    calls JSONB NOT NULL DEFAULT '[]'::jsonb,
    bases JSONB NOT NULL DEFAULT '[]'::jsonb,
    line_start INT NOT NULL DEFAULT 0,
    line_end INT NOT NULL DEFAULT 0,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_niblit_ast_symbols_repo_name
    ON niblit_ast_symbols (repo_id, name);
