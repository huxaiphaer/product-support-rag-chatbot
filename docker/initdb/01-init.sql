-- Runs automatically the first time the Postgres data volume is created.
-- Enables the pgvector extension so embeddings can be stored and queried.
CREATE EXTENSION IF NOT EXISTS vector;
