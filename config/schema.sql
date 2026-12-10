-- File: config/schema.sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS users (
    id SERIAL PRIMARY KEY,
    email TEXT UNIQUE NOT NULL,
    full_name TEXT NOT NULL,
    roll_number TEXT NOT NULL DEFAULT '',
    initials TEXT NOT NULL DEFAULT 'ST',
    role TEXT NOT NULL DEFAULT 'Student',
    organization TEXT NOT NULL DEFAULT 'College Student Portal',
    auth_method TEXT NOT NULL DEFAULT 'College Gmail (bcrypt)',
    password_hash TEXT NOT NULL,
    failed_attempts INTEGER NOT NULL DEFAULT 0 CHECK (failed_attempts >= 0),
    locked_until TIMESTAMPTZ,
    current_streak INTEGER NOT NULL DEFAULT 0,
    longest_streak INTEGER NOT NULL DEFAULT 0,
    last_active_date DATE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_login TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS user_preferences (
    user_id INTEGER PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
    selected_topics JSONB NOT NULL DEFAULT '[]'::jsonb,
    keywords JSONB NOT NULL DEFAULT '[]'::jsonb,
    feeds JSONB NOT NULL DEFAULT '[]'::jsonb,
    articles_per_feed INTEGER NOT NULL DEFAULT 22,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS bookmarks (
    id SERIAL PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    link TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'Publisher',
    published TEXT NOT NULL DEFAULT 'Recent',
    summary TEXT NOT NULL DEFAULT '',
    saved_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (user_id, link)
);

CREATE TABLE IF NOT EXISTS reading_activity (
    id SERIAL PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    article_link TEXT NOT NULL,
    article_title TEXT NOT NULL,
    read_date DATE NOT NULL DEFAULT CURRENT_DATE,
    read_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (user_id, article_link, read_date)
);

CREATE TABLE IF NOT EXISTS articles (
    id SERIAL PRIMARY KEY,
    link TEXT UNIQUE NOT NULL,
    title TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT 'Publisher',
    published TEXT NOT NULL DEFAULT 'Recent',
    sentiment TEXT NOT NULL DEFAULT '🔵 Core Industry & Tech Update',
    read_time TEXT NOT NULL DEFAULT '1 min read',
    trend_score INTEGER NOT NULL DEFAULT 0,
    search_tsv TSVECTOR GENERATED ALWAYS AS (
        to_tsvector('english', coalesce(title, '') || ' ' || coalesce(summary, ''))
    ) STORED,
    embedding VECTOR(768),
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_users_email ON users (email);
CREATE INDEX IF NOT EXISTS idx_bookmarks_user_saved ON bookmarks (user_id, saved_at DESC);
CREATE INDEX IF NOT EXISTS idx_reading_activity_user_date ON reading_activity (user_id, read_date DESC);
CREATE INDEX IF NOT EXISTS idx_articles_tsv ON articles USING GIN (search_tsv);
CREATE INDEX IF NOT EXISTS idx_articles_embedding_hnsw
    ON articles USING hnsw (embedding vector_cosine_ops);