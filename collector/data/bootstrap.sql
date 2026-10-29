CREATE TABLE IF NOT EXISTS fetches (
    id         TEXT PRIMARY KEY,
    set_id     TEXT NOT NULL,
    fetcher    TEXT NOT NULL,
    added      INTEGER NOT NULL,
    discarded  INTEGER NOT NULL,
    fetched_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS photos (
    id         TEXT PRIMARY KEY,
    fetch_id   TEXT NOT NULL REFERENCES fetches (id),
    set_id     TEXT NOT NULL,
    phash      INTEGER NOT NULL,
    fetcher    TEXT NOT NULL,
    source_url TEXT NOT NULL,
    photo_url  TEXT NOT NULL,
    decision   TEXT,
    discarded  INTEGER NOT NULL DEFAULT 0,
    CONSTRAINT unique_photo UNIQUE (set_id, photo_url),
    CONSTRAINT valid_fetcher CHECK (fetcher IN ('EBAY_US', 'EBAY_GB', 'EBAY_DE', 'YOUTUBE')),
    CONSTRAINT valid_decision CHECK (decision IN ('accepted', 'rejected'))
);

CREATE INDEX IF NOT EXISTS fetches_by_set ON fetches (set_id, fetcher);
CREATE INDEX IF NOT EXISTS photos_by_set ON photos (set_id);
CREATE INDEX IF NOT EXISTS photos_by_id_and_decison ON photos (id, decision);

