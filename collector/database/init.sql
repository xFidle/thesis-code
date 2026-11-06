CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS fetches (
    id         TEXT PRIMARY KEY,
    set_id     TEXT NOT NULL,
    fetcher    TEXT NOT NULL,
    added      INTEGER NOT NULL,
    discarded  INTEGER NOT NULL,
    fetched_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS photos (
    id               TEXT PRIMARY KEY,
    seq              BIGINT GENERATED ALWAYS AS IDENTITY,
    fetch_id         TEXT NOT NULL REFERENCES fetches (id),
    set_id           TEXT NOT NULL,
    phash            BIGINT NOT NULL,
    clip_label       TEXT NOT NULL,
    clip_embedding   VECTOR(512) NOT NULL,
    fetcher          TEXT NOT NULL,
    source_url       TEXT NOT NULL,
    photo_url        TEXT NOT NULL,
    decision         TEXT,
    submodel         SMALLINT,
    discarded        BOOLEAN NOT NULL DEFAULT FALSE,
    discarded_reason TEXT,

    CONSTRAINT unique_photo UNIQUE (set_id, photo_url),
    CONSTRAINT valid_submodel CHECK (
        submodel IS NULL OR (submodel >= 0 AND decision = 'ACCEPTED')
    ),
    CONSTRAINT valid_clip_label CHECK (
        clip_label IN ('ASSEMBLED_SET', 'BOX', 'INSTRUCTIONS', 'MINIFIGURE', 'PARTS', 'SCREENSHOT')
    ),
    CONSTRAINT valid_fetcher CHECK (
        fetcher IN ('EBAY_US', 'EBAY_GB', 'EBAY_DE', 'YOUTUBE')
    ),
    CONSTRAINT valid_decision CHECK (
        decision IN ('ACCEPTED', 'REJECTED', 'YOLO')
    ),
    CONSTRAINT valid_discarded_reason CHECK (
        discarded_reason IN ('PHASH', 'URL', 'CLIP')
    ),
    CONSTRAINT valid_discarded_combination CHECK (
        (discarded IS FALSE AND discarded_reason IS NULL) OR (discarded IS TRUE AND discarded_reason IS NOT NULL)
    )
);

CREATE INDEX IF NOT EXISTS fetches_by_set ON fetches (set_id, fetcher);
CREATE INDEX IF NOT EXISTS photos_by_set ON photos (set_id);
CREATE INDEX IF NOT EXISTS photos_by_id_and_decison ON photos (id, decision);
