-- Enable the pgvector extension. The SQL extension is named `vector`;
-- `CREATE EXTENSION pgvector` fails, which previously left a plain PostgreSQL
-- container without vector support.
CREATE EXTENSION IF NOT EXISTS vector;

-- The role password is required and has no default: a default credential that
-- works is a credential, whatever its binding.
\set ON_ERROR_STOP on
\getenv niblit_password POSTGRES_PASSWORD
\if :{?niblit_password}
\else
\set niblit_password ''
\endif
-- An empty value is missing too. psql's \quit cannot carry an exit status
-- (PG15 ignores "\quit 3"), so fail with a real error: under ON_ERROR_STOP
-- that aborts init instead of continuing to create the role.
SELECT (:'niblit_password' = '') AS niblit_password_missing \gset
\if :niblit_password_missing
\warn 'REFUSED: POSTGRES_PASSWORD is not set. This deployment ships no default database password.'
DO $guard$ BEGIN RAISE EXCEPTION 'niblit init refused: POSTGRES_PASSWORD is not set'; END $guard$;
\endif

-- The postgres image already creates POSTGRES_USER/POSTGRES_DB with this
-- password. Keep the role guard for clusters that run this script directly.
SELECT format('CREATE ROLE niblit WITH LOGIN PASSWORD %L NOINHERIT', :'niblit_password')
WHERE NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'niblit')
\gexec

GRANT ALL PRIVILEGES ON DATABASE niblit TO niblit;
GRANT ALL PRIVILEGES ON SCHEMA public TO niblit;
