CREATE EXTENSION IF NOT EXISTS vector;
CREATE SCHEMA IF NOT EXISTS domain;

CREATE TABLE IF NOT EXISTS domain.state (
    name text PRIMARY KEY,
    data jsonb NOT NULL
);
CREATE TABLE IF NOT EXISTS domain.requests (
    ticket_id text PRIMARY KEY,
    data jsonb NOT NULL
);
CREATE TABLE IF NOT EXISTS knowledge (
    document_id text NOT NULL,
    version integer NOT NULL,
    data jsonb NOT NULL,
    PRIMARY KEY (document_id, version)
);
CREATE TABLE IF NOT EXISTS conversations (
    dialog_id text PRIMARY KEY,
    messages jsonb NOT NULL
);
ALTER TABLE domain.requests ADD COLUMN IF NOT EXISTS idempotency_key text;
ALTER TABLE domain.requests ADD COLUMN IF NOT EXISTS faulted boolean NOT NULL DEFAULT false;
CREATE UNIQUE INDEX IF NOT EXISTS ticket_write_key ON domain.requests ((data->>'user_id'), idempotency_key);
CREATE TABLE IF NOT EXISTS chunks (
    document_id text NOT NULL,
    version integer NOT NULL,
    chunk_id integer NOT NULL,
    text text NOT NULL,
    embedding vector(1024) NOT NULL,
    PRIMARY KEY (document_id, chunk_id)
);
CREATE TABLE IF NOT EXISTS agent_dialogs (
    user_id text NOT NULL,
    dialog_id text NOT NULL,
    messages jsonb NOT NULL DEFAULT '[]',
    PRIMARY KEY (user_id, dialog_id)
);
CREATE TABLE IF NOT EXISTS memory_facts (
    user_id text NOT NULL,
    key text NOT NULL,
    value text NOT NULL,
    version integer NOT NULL DEFAULT 1,
    deleted boolean NOT NULL DEFAULT false,
    embedding vector(1024) NOT NULL,
    PRIMARY KEY (user_id, key)
);
CREATE TABLE IF NOT EXISTS ticket_proposals (
    proposal_id uuid PRIMARY KEY,
    user_id text NOT NULL,
    dialog_id text NOT NULL,
    body jsonb NOT NULL,
    active boolean NOT NULL DEFAULT true,
    confirmed boolean NOT NULL DEFAULT false
);
CREATE TABLE IF NOT EXISTS agent_requests (
    request_id uuid PRIMARY KEY,
    user_id text NOT NULL,
    dialog_id text NOT NULL,
    state text NOT NULL,
    trace jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
