-- Docker PostgreSQL entrypoint initialization script
-- Mirrors database/schema.sql for fresh container startup.

\ir schema.sql
