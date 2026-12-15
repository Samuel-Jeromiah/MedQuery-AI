-- MedQuery-AI schema (PostgreSQL)
-- Normalized: articles, journals, authors, mesh_terms, 2 junction tables, and an ETL run log.
-- Safe to run again: every statement is IF NOT EXISTS, and the ALTER TABLE block
-- upgrades a database created by the first version of this file.
-- src/etl.py runs this file at the start of every load.

CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE TABLE IF NOT EXISTS journals (
    id      SERIAL PRIMARY KEY,
    name    TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS authors (
    id          SERIAL PRIMARY KEY,
    full_name   TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS mesh_terms (
    id      SERIAL PRIMARY KEY,
    term    TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS articles (
    pmid        BIGINT PRIMARY KEY,
    title       TEXT NOT NULL,
    abstract    TEXT,
    year        INTEGER,
    journal_id  INTEGER REFERENCES journals(id) ON DELETE SET NULL,
    kind        TEXT,
    pub_types   TEXT[],
    pub_date    DATE,
    doi         TEXT,
    pmc_id      TEXT,
    keywords    TEXT[],
    language    TEXT,
    record_hash TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS article_authors (
    article_id  BIGINT NOT NULL REFERENCES articles(pmid) ON DELETE CASCADE,
    author_id   INTEGER NOT NULL REFERENCES authors(id) ON DELETE CASCADE,
    position    INTEGER NOT NULL,
    affiliation TEXT,
    PRIMARY KEY (article_id, author_id)
);

CREATE TABLE IF NOT EXISTS article_mesh (
    article_id  BIGINT NOT NULL REFERENCES articles(pmid) ON DELETE CASCADE,
    mesh_id     INTEGER NOT NULL REFERENCES mesh_terms(id) ON DELETE CASCADE,
    is_major    BOOLEAN NOT NULL DEFAULT FALSE,
    PRIMARY KEY (article_id, mesh_id)
);

-- Upgrade a database made before these columns existed (no-ops on a fresh one)
ALTER TABLE articles ADD COLUMN IF NOT EXISTS kind TEXT;
ALTER TABLE articles ADD COLUMN IF NOT EXISTS pub_types TEXT[];
ALTER TABLE articles ADD COLUMN IF NOT EXISTS pub_date DATE;
ALTER TABLE articles ADD COLUMN IF NOT EXISTS doi TEXT;
ALTER TABLE articles ADD COLUMN IF NOT EXISTS pmc_id TEXT;
ALTER TABLE articles ADD COLUMN IF NOT EXISTS keywords TEXT[];
ALTER TABLE articles ADD COLUMN IF NOT EXISTS language TEXT;
ALTER TABLE articles ADD COLUMN IF NOT EXISTS record_hash TEXT;
ALTER TABLE articles ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ NOT NULL DEFAULT now();
ALTER TABLE articles ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ NOT NULL DEFAULT now();
ALTER TABLE article_authors ADD COLUMN IF NOT EXISTS affiliation TEXT;
ALTER TABLE article_mesh ADD COLUMN IF NOT EXISTS is_major BOOLEAN NOT NULL DEFAULT FALSE;

-- One row per run of src/etl.py
CREATE TABLE IF NOT EXISTS etl_runs (
    id            BIGSERIAL PRIMARY KEY,
    started_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at   TIMESTAMPTZ,
    status        TEXT NOT NULL DEFAULT 'running',
    topic         TEXT,
    mode          TEXT,
    found         INTEGER,
    fetched       INTEGER,
    inserted      INTEGER,
    updated       INTEGER,
    unchanged     INTEGER,
    skipped       INTEGER,
    failed_chunks INTEGER,
    error         TEXT
);

CREATE INDEX IF NOT EXISTS idx_articles_year ON articles(year);
CREATE INDEX IF NOT EXISTS idx_articles_journal ON articles(journal_id);
CREATE INDEX IF NOT EXISTS idx_articles_title_trgm ON articles USING gin (title gin_trgm_ops);
CREATE INDEX IF NOT EXISTS idx_articles_kind ON articles(kind);
CREATE INDEX IF NOT EXISTS idx_articles_pub_date ON articles(pub_date);

COMMENT ON COLUMN articles.kind IS 'research, review, editorial or correction, worked out from pub_types';
COMMENT ON COLUMN articles.pub_types IS 'PubMed publication types, such as Journal Article or Review';
COMMENT ON COLUMN articles.pub_date IS 'Publication date. Month and day are set to 1 when PubMed gives only part of the date';
COMMENT ON COLUMN articles.pmc_id IS 'PubMed Central ID, present when a free full text exists';
COMMENT ON COLUMN articles.language IS 'Language code, such as eng';
COMMENT ON COLUMN articles.record_hash IS 'Fingerprint of the loaded record. The ETL rewrites a row only when this changes';
COMMENT ON COLUMN article_authors.affiliation IS 'Where the author works, as listed on this article, without email addresses';
COMMENT ON COLUMN article_mesh.is_major IS 'True when the MeSH term is a main topic of the article';
COMMENT ON TABLE etl_runs IS 'One row per run of src/etl.py, with counts, status and errors';

-- Grants (run after tables exist; requires the two roles from setup_db.sql).
-- src/etl.py skips these when those local roles don't exist, as on Neon.
GRANT USAGE ON SCHEMA public TO pubmed_user, pubmed_readonly;
GRANT ALL ON ALL TABLES IN SCHEMA public TO pubmed_user;
GRANT ALL ON ALL SEQUENCES IN SCHEMA public TO pubmed_user;
GRANT SELECT ON journals, authors, mesh_terms, articles, article_authors, article_mesh TO pubmed_readonly;
