CREATE TABLE IF NOT EXISTS photos (
    id         TEXT PRIMARY KEY,
    set_id     TEXT NOT NULL,
    phash      INTEGER NOT NULL,
    source     TEXT NOT NULL,
    source_url TEXT NOT NULL,
    photo_url  TEXT NOT NULL,
    decision   TEXT,
    discarded  INTEGER NOT NULL DEFAULT 0,
    fetched_at TEXT NOT NULL,

    CONSTRAINT unique_photo UNIQUE (set_id, photo_url)
    CONSTRAINT valid_source CHECK (source IN ('EBAY')),
    CONSTRAINT valid_decision CHECK (decision IN ('accepted', 'rejected'))
);

