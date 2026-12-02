-- Enable the pgvector extension. The SQL extension is named `vector`;
-- `CREATE EXTENSION pgvector` fails, which previously left a plain PostgreSQL
-- container without vector support.
CREATE EXTENSION IF NOT EXISTS vector;

-- The postgres image already creates POSTGRES_USER/POSTGRES_DB. Keep the role
-- guard for deployments that point this script at an existing cluster.
DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'niblit') THEN
        CREATE ROLE niblit WITH LOGIN PASSWORD 'niblit_pass' NOINHERIT;
    END IF;
END
$$;

GRANT ALL PRIVILEGES ON DATABASE niblit TO niblit;
GRANT ALL PRIVILEGES ON SCHEMA public TO niblit;
