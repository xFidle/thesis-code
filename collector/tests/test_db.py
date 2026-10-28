import datetime
import uuid
from collections.abc import AsyncGenerator
from typing import Protocol

import aiosqlite
import pytest
from pydantic import HttpUrl

from collector.contract import Decision, Fetch, FetchTransaction, Photo, Source
from collector.db import (
    DatabaseConfig,
    count_decisions,
    create_database_connection,
    fetch_counts,
    photos_for_set,
    record_fetch,
    set_decision,
)
from collector.phash import PHash

SET_ID = "1234"
INIT_SCRIPT = """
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
        source     TEXT NOT NULL,
        source_url TEXT NOT NULL,
        photo_url  TEXT NOT NULL,
        decision   TEXT,
        discarded  INTEGER NOT NULL DEFAULT 0,
        CONSTRAINT unique_photo UNIQUE (set_id, photo_url),
        CONSTRAINT valid_source CHECK (source IN ('EBAY', 'YOUTUBE')),
        CONSTRAINT valid_decision CHECK (decision IN ('accepted', 'rejected'))
    );
"""


# ========
# fixtures
# ========
class DatabaseConfigFactory(Protocol):
    def __call__(self, path: str = ..., init_script: str = ...) -> DatabaseConfig: ...


class FetchFactory(Protocol):
    def __call__(
        self,
        added: int,
        discarded: int,
        id: str = ...,
        set_id: str = ...,
        source: Source = ...,
        fetched_at: datetime.datetime = ...,
    ) -> Fetch: ...


class PhotoFactory(Protocol):
    def __call__(
        self,
        fetch_id: str,
        id: str = ...,
        set_id: str = ...,
        source: Source = ...,
        phash: PHash = ...,
        decision: Decision | None = ...,
    ) -> Photo: ...


@pytest.fixture
def database_config() -> DatabaseConfigFactory:
    def _make(path: str = ":memory:", init_script: str = INIT_SCRIPT) -> DatabaseConfig:
        return DatabaseConfig(path=path, init_script=init_script)

    return _make


@pytest.fixture
def fetch() -> FetchFactory:
    default_uuid = str(uuid.uuid4())
    default_fetched_at = datetime.datetime.now(tz=datetime.UTC)

    def _make(
        added: int,
        discarded: int,
        id: str = default_uuid,
        set_id: str = SET_ID,
        source: Source = Source.EBAY,
        fetched_at: datetime.datetime = default_fetched_at,
    ) -> Fetch:
        return Fetch(
            id=id,
            set_id=set_id,
            fetcher=source,
            added=added,
            discarded=discarded,
            fetched_at=fetched_at,
        )

    return _make


@pytest.fixture
def photo() -> PhotoFactory:
    default_uuid = str(uuid.uuid4())
    default_phash = PHash(0)

    def _make(
        fetch_id: str,
        id: str = default_uuid,
        set_id: str = SET_ID,
        source: Source = Source.EBAY,
        phash: PHash = default_phash,
        decision: Decision | None = None,
    ):
        return Photo(
            id=id,
            fetch_id=fetch_id,
            set_id=set_id,
            phash=phash,
            source=source,
            decision=decision,
            source_url=HttpUrl("https://www.example.com/listing"),
            photo_url=HttpUrl(f"https://www.example.com/{id}.png"),
        )

    return _make


@pytest.fixture
async def empty_db(database_config: DatabaseConfigFactory) -> AsyncGenerator[aiosqlite.Connection]:
    async with create_database_connection(database_config()) as conn:
        yield conn


# Used in `record_fetch` test as well to test whether insertions work as intented.
@pytest.fixture
async def filled_db(
    database_config: DatabaseConfigFactory, fetch: FetchFactory, photo: PhotoFactory
) -> AsyncGenerator[aiosqlite.Connection]:
    async with create_database_connection(database_config()) as conn:
        fetch1 = "f1"
        fetched_at1 = datetime.datetime.now(tz=datetime.UTC) - datetime.timedelta(minutes=5)
        transaction1 = FetchTransaction(
            fetch=fetch(id=fetch1, set_id=SET_ID, source=Source.EBAY, added=4, discarded=0, fetched_at=fetched_at1),
            photos=[
                photo(fetch_id=fetch1, id="p1", set_id=SET_ID, source=Source.EBAY, decision=Decision.ACCEPTED),
                photo(fetch_id=fetch1, id="p2", set_id=SET_ID, source=Source.EBAY, decision=Decision.REJECTED),
            ],
        )
        await record_fetch(conn, transaction1)

        fetch2 = "f2"
        fetched_at2 = datetime.datetime.now(tz=datetime.UTC) - datetime.timedelta(minutes=10)
        transaction2 = FetchTransaction(
            fetch=fetch(id=fetch2, set_id=SET_ID, source=Source.YOUTUBE, added=4, discarded=0, fetched_at=fetched_at2),
            photos=[
                photo(fetch_id=fetch2, id="p3", set_id=SET_ID, source=Source.YOUTUBE, decision=Decision.ACCEPTED),
                photo(fetch_id=fetch2, id="p4", set_id=SET_ID, source=Source.YOUTUBE, decision=Decision.REJECTED),
            ],
        )
        await record_fetch(conn, transaction2)

        yield conn


# ==============
# `record_fetch`
# ==============
async def test_record_fetch(filled_db: aiosqlite.Connection) -> None:
    async with filled_db.execute("SELECT p.id, f.fetcher FROM photos p JOIN fetches f ON p.fetch_id = f.id") as cursor:
        assert {r["id"]: r["fetcher"] for r in await cursor.fetchall()} == {
            "p1": "EBAY",
            "p2": "EBAY",
            "p3": "YOUTUBE",
            "p4": "YOUTUBE",
        }


# ==============
# `fetch_counts`
# ==============
async def test_fetch_counts_empty(empty_db: aiosqlite.Connection) -> None:
    cnt = await fetch_counts(empty_db, SET_ID)
    assert cnt == {}


async def test_fetch_counts_filled(filled_db: aiosqlite.Connection) -> None:
    cnt = await fetch_counts(filled_db, SET_ID)
    assert all(cnt[source] == 1 for source in [Source.EBAY, Source.YOUTUBE])


async def test_fetch_counts_ignores_other_sets(filled_db: aiosqlite.Connection, fetch: FetchFactory) -> None:
    await record_fetch(
        filled_db,
        FetchTransaction(fetch=fetch(id="f3", set_id="9999", source=Source.EBAY, added=0, discarded=0), photos=[]),
    )
    assert await fetch_counts(filled_db, SET_ID) == {Source.EBAY: 1, Source.YOUTUBE: 1}


async def test_fetch_counts_counts_repeated_fetcher(filled_db: aiosqlite.Connection, fetch: FetchFactory) -> None:
    await record_fetch(
        filled_db,
        FetchTransaction(fetch=fetch(id="f3", set_id=SET_ID, source=Source.EBAY, added=0, discarded=0), photos=[]),
    )
    assert await fetch_counts(filled_db, SET_ID) == {Source.EBAY: 2, Source.YOUTUBE: 1}


# ================
# `photos_for_set`
# ================
async def test_photos_for_set_empty(empty_db: aiosqlite.Connection) -> None:
    photos = await photos_for_set(empty_db, SET_ID)
    assert not photos


async def test_photos_for_set_roundtrip(
    empty_db: aiosqlite.Connection, fetch: FetchFactory, photo: PhotoFactory
) -> None:
    photo_model = photo(fetch_id="f1", id="p1", set_id=SET_ID, source=Source.EBAY, decision=Decision.ACCEPTED)
    await record_fetch(
        empty_db,
        FetchTransaction(
            fetch=fetch(id="f1", set_id=SET_ID, source=Source.EBAY, added=0, discarded=0),
            photos=[photo_model],
        ),
    )
    photos = await photos_for_set(empty_db, SET_ID)
    assert len(photos) == 1
    assert photo_model.model_dump() == photos[0].model_dump()


async def test_photos_for_set(filled_db: aiosqlite.Connection) -> None:
    photos = await photos_for_set(filled_db, SET_ID)
    assert {p.id for p in photos} == {"p1", "p2", "p3", "p4"}
    assert {p.id for p in photos if p.source == Source.EBAY} == {"p1", "p2"}
    assert {p.id for p in photos if p.source == Source.YOUTUBE} == {"p3", "p4"}


async def test_photos_for_set_ordered_by_fetched_at(filled_db: aiosqlite.Connection) -> None:
    photos = await photos_for_set(filled_db, SET_ID)
    # In filled_db 'p1' and 'p2' are inserted later, so they should be after 'p3' and 'p4'.
    assert {p.id for p in photos[0:2]} == {"p3", "p4"}
    assert {p.id for p in photos[2:4]} == {"p1", "p2"}


# ==============
# `set_decision`
# ==============
async def test_set_decision_empty(empty_db: aiosqlite.Connection) -> None:
    with pytest.raises(RuntimeError):
        for decision in [Decision.ACCEPTED, Decision.REJECTED, None]:
            _ = await set_decision(empty_db, "p1", decision)


async def test_set_decision(filled_db: aiosqlite.Connection) -> None:
    async with filled_db.execute("SELECT id FROM photos WHERE id = 'p1'") as cursor:
        rows = await cursor.fetchall()
    photo_id = next(iter(rows))["id"]

    for decision in [Decision.ACCEPTED, Decision.REJECTED, None]:
        photo = await set_decision(filled_db, photo_id, decision)
        assert photo.decision == decision


# =================
# `count_decisions`
# =================
async def test_count_decisions_empty(empty_db: aiosqlite.Connection) -> None:
    for decision in [Decision.ACCEPTED, Decision.REJECTED, None]:
        cnt = await count_decisions(empty_db, SET_ID, decision)
        assert cnt == 0


async def test_count_decisions_filled(filled_db: aiosqlite.Connection) -> None:
    for decision in [Decision.ACCEPTED, Decision.REJECTED]:
        cnt = await count_decisions(filled_db, SET_ID, decision)
        assert cnt == 2
    assert (await count_decisions(filled_db, SET_ID, None)) == 0


async def test_count_decisions_unknown_set_returns_zero(filled_db: aiosqlite.Connection) -> None:
    for decision in [Decision.ACCEPTED, Decision.REJECTED, None]:
        cnt = await count_decisions(filled_db, "4567", decision)
        assert cnt == 0
