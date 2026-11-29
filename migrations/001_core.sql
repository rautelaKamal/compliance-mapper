-- Core schema, exactly as in docs/CONTRACTS.md section 2.
-- Applied once by compliance_mapper/db.py (recorded in schema_migrations).

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE topics (
    cre_id          text PRIMARY KEY,
    name            text NOT NULL,
    description     text,
    parent_cre_ids  text[] NOT NULL DEFAULT '{}'
);

CREATE TABLE standard_sections (
    standard_name   text NOT NULL,
    section_id      text NOT NULL,
    section_text    text NOT NULL,
    hyperlink       text,
    text_search     tsvector GENERATED ALWAYS AS (to_tsvector('english', section_text)) STORED,
    PRIMARY KEY (standard_name, section_id)
);

CREATE TABLE section_topic_links (
    standard_name   text NOT NULL,
    section_id      text NOT NULL,
    cre_id          text NOT NULL REFERENCES topics (cre_id),
    link_type       text NOT NULL,
    PRIMARY KEY (standard_name, section_id, cre_id, link_type),
    FOREIGN KEY (standard_name, section_id) REFERENCES standard_sections (standard_name, section_id)
);

-- One row per (topic, text variant, model). variant = 'exclude:<standard_name>'.
CREATE TABLE topic_embeddings (
    cre_id          text NOT NULL REFERENCES topics (cre_id),
    variant         text NOT NULL,
    model           text NOT NULL,
    topic_text      text NOT NULL,
    text_search     tsvector GENERATED ALWAYS AS (to_tsvector('english', topic_text)) STORED,
    embedding       vector(1024) NOT NULL,
    PRIMARY KEY (cre_id, variant, model)
);
CREATE INDEX topic_embeddings_hnsw ON topic_embeddings USING hnsw (embedding vector_cosine_ops);
CREATE INDEX topic_embeddings_fts ON topic_embeddings USING gin (text_search);
CREATE INDEX standard_sections_fts ON standard_sections USING gin (text_search);
