-- Durable derivative identity for the Cloud vector index.
--
-- MemoryRuntime keeps a bounded in-process map of {source_doc_id: (doc_id,
-- text_sha256)} so it can classify insert / idempotent retry / duplicate-content
-- conflict / supersede. That map is per worker and lost on restart, which is not
-- enough to hold "one derivative row per Core memory" across a fleet.
--
-- These columns move the verdict into PostgreSQL:
--   * source_doc_id  -- the Core document this vector was built from;
--   * text_sha256    -- the content checksum it was built from.
-- The periodic unique index makes a second concurrent row for the same Core
-- source impossible, so supersede and conflict refusal do not depend on which
-- worker handled the request.
--
-- Both statements are idempotent and safe to re-run. PGVectorStore._ensure_schema
-- applies the same DDL at boot; this file is the explicit migration for operators
-- and for clusters whose application role cannot run ALTER TABLE.
--
-- A fresh cluster has no niblit_vectors table yet: the application creates it at
-- boot. This file therefore reports the table as not present, skips the ALTER,
-- and still succeeds. It must not fail init on a new install.
--
-- ON_ERROR_STOP makes any real failure here abort PostgreSQL init instead of
-- letting the container go live with a migration that did not apply.

\set ON_ERROR_STOP on

SELECT to_regclass('public.niblit_vectors') IS NOT NULL AS vector_table_present \gset

\if :vector_table_present

ALTER TABLE niblit_vectors ADD COLUMN IF NOT EXISTS source_doc_id TEXT;
ALTER TABLE niblit_vectors ADD COLUMN IF NOT EXISTS text_sha256 TEXT;

CREATE UNIQUE INDEX IF NOT EXISTS niblit_vectors_source_idx
    ON niblit_vectors (source_doc_id)
    WHERE source_doc_id IS NOT NULL;

\echo '002-derivative-keys: applied to the existing niblit_vectors table'

\else

\warn '002-derivative-keys: niblit_vectors is not present yet; the application creates it at boot and the same DDL applies then. Migration skipped, init continues.'

\endif

-- Rows indexed before these columns existed keep NULL source_doc_id and are
-- excluded by the periodic predicate; they are rebuilt by replaying the Core
-- proposals rather than guessed at.
