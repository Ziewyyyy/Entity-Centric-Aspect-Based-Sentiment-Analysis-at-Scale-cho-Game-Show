-- PostgreSQL schema for Entity-Centric ABSA enriched comments

CREATE TABLE IF NOT EXISTS enriched_comments (
    comment_id TEXT PRIMARY KEY,
    video_id TEXT NOT NULL,
    author TEXT,
    published_at TIMESTAMPTZ NOT NULL,
    raw_text TEXT,
    cleaned_text TEXT NOT NULL,
    entities_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    opinions_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    relations_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    window_start TIMESTAMPTZ,
    window_end TIMESTAMPTZ,
    processed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    kafka_topic TEXT,
    kafka_partition INTEGER,
    kafka_offset BIGINT,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_enriched_comments_video_id
    ON enriched_comments (video_id);

CREATE INDEX IF NOT EXISTS idx_enriched_comments_published_at
    ON enriched_comments (published_at DESC);

CREATE TABLE IF NOT EXISTS absa_aspects (
    id BIGSERIAL PRIMARY KEY,
    record_key TEXT NOT NULL UNIQUE,
    comment_id TEXT NOT NULL REFERENCES enriched_comments(comment_id) ON DELETE CASCADE,
    video_id TEXT NOT NULL,
    published_at TIMESTAMPTZ NOT NULL,
    entity TEXT NOT NULL,
    entity_type TEXT NOT NULL,
    entity_start INTEGER,
    entity_end INTEGER,
    aspect TEXT NOT NULL,
    aspect_confidence DOUBLE PRECISION,
    opinion_span TEXT NOT NULL,
    opinion_start INTEGER,
    opinion_end INTEGER,
    sentiment TEXT NOT NULL,
    sentiment_confidence DOUBLE PRECISION,
    relation_confidence DOUBLE PRECISION,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_absa_aspects_comment_id
    ON absa_aspects (comment_id);

CREATE INDEX IF NOT EXISTS idx_absa_aspects_entity_aspect
    ON absa_aspects (entity, aspect, sentiment);

CREATE INDEX IF NOT EXISTS idx_absa_aspects_video_id
    ON absa_aspects (video_id);

CREATE OR REPLACE VIEW absa_summary_by_entity AS
SELECT
    entity,
    entity_type,
    aspect,
    sentiment,
    COUNT(*) AS total_mentions
FROM absa_aspects
GROUP BY entity, entity_type, aspect, sentiment;
