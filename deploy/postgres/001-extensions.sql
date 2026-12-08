-- Enable the pgvector extension. The SQL extension is named `vector`;
-- `CREATE EXTENSION pgvector` fails, which previously left a plain PostgreSQL
-- container without vector support.
CREATE EXTENSION IF NOT EXISTS vector;

-- The role password is required and has no default: a default credential that
-- works is a credential, whatever its binding.
\getenv niblit_password POSTGRES_PASSWORD
\if :{?niblit_password}
\else
\warn 'REFUSED: POSTGRES_PASSWORD is not set. This deployment ships no default database password.'
\quit 3
\endif

-- The postgres image already creates POSTGRES_USER/POSTGRES_DB with this
-- password. Keep the role guard for clusters that run this script directly.
SELECT format('CREATE ROLE niblit WITH LOGIN PASSWORD %L NOINHERIT', :'niblit_password')
WHERE NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'niblit')
\gexec

GRANT ALL PRIVILEGES ON DATABASE niblit TO niblit;
GRANT ALL PRIVILEGES ON SCHEMA public TO niblit;
