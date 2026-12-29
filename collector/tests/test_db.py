import datetime
import uuid
from collections.abc import AsyncGenerator, Generator
from pathlib import Path

import psycopg
import pytest
from pydantic import HttpUrl
from sqlalchemy import AsyncAdaptedQueuePool, delete, select
from sqlalchemy.exc import IntegrityError
from testcontainers.community.postgres import PostgresContainer

from collector.clip import Label
from collector.contract import Decision, Fetch, FetchTransaction, Photo
from collector.db import (
    POOL_SIZE,
    Connection,
    DatabaseConfig,
    FetchRow,
    PhotoRow,
    count_decisions,
    create_database_connection,
    fetch_counts,
    photos_for_set,
    record_fetch,
    set_decision,
)
from collector.phash import PHash

SET_ID = "1234"
BOOTSTRAP_SQL = Path(__file__).parents[1] / "database" / "init.sql"


# =======
# helpers
# =======


def fetch(
    added: int,
    discarded: int,
    id: str | None = None,
    set_id: str = SET_ID,
    fetcher: str = "EBAY_US",
    fetched_at: datetime.datetime | None = None,
) -> Fetch:
    id = id or str(uuid.uuid4())
    fetched_at = fetched_at or datetime.datetime.now(tz=datetime.UTC)
    return Fetch(
        id=id,
        set_id=set_id,
        fetcher=fetcher,
        added=added,
        discarded=discarded,
        fetched_at=fetched_at,
    )


def photo(
    fetch_id: str,
    id: str | None = None,
    set_id: str = SET_ID,
    fetcher: str = "EBAY_US",
    phash: int = 0,
    clip_label: Label = Label.ASSEMBLED_SET,
    clip_embedding: list[float] = [0] * 512,
    decision: Decision | None = None,
) -> Photo:
    id = id or str(uuid.uuid4())
    return Photo(
        id=id,
        fetch_id=fetch_id,
        set_id=set_id,
        phash=PHash(phash),
        clip_label=clip_label,
        clip_embedding=clip_embedding,
        fetcher=fetcher,
        decision=decision,
        source_url=HttpUrl("https://www.example.com/listing"),
        photo_url=HttpUrl(f"https://www.example.com/{id}.png"),
    )


# ========
# fixtures
# ========
@pytest.fixture(scope="session")
def database_config() -> Generator[DatabaseConfig]:
    with PostgresContainer("pgvector/pgvector:pg18", driver=None) as container:
        url = container.get_connection_url()
        with psycopg.connect(url, autocommit=True) as conn:
            _ = conn.execute(BOOTSTRAP_SQL.read_text().encode())
        yield DatabaseConfig(url=url)


@pytest.fixture
async def empty_db(database_config: DatabaseConfig) -> AsyncGenerator[Connection]:
    async with create_database_connection(database_config) as conn:
        async with conn.begin() as session:
            _ = await session.execute(delete(PhotoRow))
            _ = await session.execute(delete(FetchRow))
        yield conn


# Used in `record_fetch` test as well to test whether insertions work as intented.
@pytest.fixture
async def filled_db(empty_db: Connection) -> AsyncGenerator[Connection]:
    fetch1 = "f1"
    fetched_at1 = datetime.datetime.now(tz=datetime.UTC) - datetime.timedelta(minutes=5)
    transaction1 = FetchTransaction(
        fetch=fetch(id=fetch1, set_id=SET_ID, fetcher="EBAY_US", added=4, discarded=0, fetched_at=fetched_at1),
        photos=[
            photo(fetch_id=fetch1, id="p1", set_id=SET_ID, fetcher="EBAY_US", decision=Decision.ACCEPTED),
            photo(fetch_id=fetch1, id="p2", set_id=SET_ID, fetcher="EBAY_US", decision=Decision.REJECTED),
        ],
    )
    await record_fetch(empty_db, transaction1)

    fetch2 = "f2"
    fetched_at2 = datetime.datetime.now(tz=datetime.UTC) - datetime.timedelta(minutes=10)
    transaction2 = FetchTransaction(
        fetch=fetch(id=fetch2, set_id=SET_ID, fetcher="YOUTUBE", added=4, discarded=0, fetched_at=fetched_at2),
        photos=[
            photo(fetch_id=fetch2, id="p3", set_id=SET_ID, fetcher="YOUTUBE", decision=Decision.ACCEPTED),
            photo(fetch_id=fetch2, id="p4", set_id=SET_ID, fetcher="YOUTUBE", decision=Decision.REJECTED),
        ],
    )
    await record_fetch(empty_db, transaction2)

    yield empty_db


# ============================
# `create_database_connection`
# ============================
async def test_create_database_connection_fills_pool(database_config: DatabaseConfig) -> None:
    async with create_database_connection(database_config) as conn, conn() as session:
        pool = session.get_bind().engine.pool
        assert isinstance(pool, AsyncAdaptedQueuePool)
        assert pool.checkedin() == POOL_SIZE


# ==============
# `record_fetch`
# ==============
async def test_record_fetch(filled_db: Connection) -> None:
    stmt = select(PhotoRow.id, FetchRow.fetcher).join(FetchRow, PhotoRow.fetch_id == FetchRow.id)
    async with filled_db() as session:
        rows = (await session.execute(stmt)).all()
    assert {photo_id: fetcher for photo_id, fetcher in rows} == {
        "p1": "EBAY_US",
        "p2": "EBAY_US",
        "p3": "YOUTUBE",
        "p4": "YOUTUBE",
    }


# ==============
# `fetch_counts`
# ==============
async def test_fetch_counts_empty(empty_db: Connection) -> None:
    cnt = await fetch_counts(empty_db, SET_ID)
    assert cnt == {}


async def test_fetch_counts_filled(filled_db: Connection) -> None:
    cnt = await fetch_counts(filled_db, SET_ID)
    assert all(cnt[source] == 1 for source in ["EBAY_US", "YOUTUBE"])


async def test_fetch_counts_ignores_other_sets(filled_db: Connection) -> None:
    await record_fetch(
        filled_db,
        FetchTransaction(fetch=fetch(id="f3", set_id="9999", fetcher="EBAY_US", added=0, discarded=0), photos=[]),
    )
    assert await fetch_counts(filled_db, SET_ID) == {"EBAY_US": 1, "YOUTUBE": 1}


async def test_fetch_counts_counts_repeated_fetcher(filled_db: Connection) -> None:
    await record_fetch(
        filled_db,
        FetchTransaction(fetch=fetch(id="f3", set_id=SET_ID, fetcher="EBAY_US", added=0, discarded=0), photos=[]),
    )
    assert await fetch_counts(filled_db, SET_ID) == {"EBAY_US": 2, "YOUTUBE": 1}


# ================
# `photos_for_set`
# ================
async def test_photos_for_set_empty(empty_db: Connection) -> None:
    photos = await photos_for_set(empty_db, SET_ID)
    assert not photos


async def test_photos_for_set_roundtrip(empty_db: Connection) -> None:
    photo_model = photo(fetch_id="f1", id="p1", set_id=SET_ID, fetcher="EBAY_US", decision=Decision.ACCEPTED)
    await record_fetch(
        empty_db,
        FetchTransaction(
            fetch=fetch(id="f1", set_id=SET_ID, fetcher="EBAY_US", added=0, discarded=0),
            photos=[photo_model],
        ),
    )
    photos = await photos_for_set(empty_db, SET_ID)
    assert len(photos) == 1
    assert photo_model.model_dump() == photos[0].model_dump()


async def test_photos_for_set(filled_db: Connection) -> None:
    photos = await photos_for_set(filled_db, SET_ID)
    assert {p.id for p in photos} == {"p1", "p2", "p3", "p4"}
    assert {p.id for p in photos if p.fetcher == "EBAY_US"} == {"p1", "p2"}
    assert {p.id for p in photos if p.fetcher == "YOUTUBE"} == {"p3", "p4"}


async def test_photos_for_set_ordered_by_fetched_at(filled_db: Connection) -> None:
    photos = await photos_for_set(filled_db, SET_ID)
    # In filled_db 'p1' and 'p2' are inserted later, so they should be after 'p3' and 'p4'.
    assert {p.id for p in photos[0:2]} == {"p3", "p4"}
    assert {p.id for p in photos[2:4]} == {"p1", "p2"}


# ==============
# `set_decision`
# ==============
async def test_set_decision_empty(empty_db: Connection) -> None:
    with pytest.raises(RuntimeError):
        for decision in [Decision.ACCEPTED, Decision.REJECTED, None]:
            _ = await set_decision(empty_db, "p1", decision)


async def test_set_decision(filled_db: Connection) -> None:
    async with filled_db() as session:
        photo_id = (await session.scalars(select(PhotoRow.id).where(PhotoRow.id == "p1"))).one()

    for decision in [Decision.ACCEPTED, Decision.REJECTED, None]:
        photo = await set_decision(filled_db, photo_id, decision)
        assert photo.decision == decision


async def test_set_decision_submodel_roundtrip(filled_db: Connection) -> None:
    photo = await set_decision(filled_db, "p1", Decision.ACCEPTED, submodel=1)
    assert photo.submodel == 1
    assert next(p for p in await photos_for_set(filled_db, SET_ID) if p.id == "p1").submodel == 1

    photo = await set_decision(filled_db, "p1", None)
    assert photo.decision is None
    assert photo.submodel is None


async def test_set_decision_submodel_only_when_accepted(filled_db: Connection) -> None:
    with pytest.raises(IntegrityError) as exc_info:
        _ = await set_decision(filled_db, "p1", Decision.REJECTED, submodel=0)
    assert isinstance(exc_info.value.orig, psycopg.errors.CheckViolation)


# =================
# `count_decisions`
# =================
async def test_count_decisions_empty(empty_db: Connection) -> None:
    for decision in [Decision.ACCEPTED, Decision.REJECTED, None]:
        cnt = await count_decisions(empty_db, SET_ID, decision)
        assert cnt == 0


async def test_count_decisions_filled(filled_db: Connection) -> None:
    for decision in [Decision.ACCEPTED, Decision.REJECTED]:
        cnt = await count_decisions(filled_db, SET_ID, decision)
        assert cnt == 2
    assert (await count_decisions(filled_db, SET_ID, None)) == 0


async def test_count_decisions_unknown_set_returns_zero(filled_db: Connection) -> None:
    for decision in [Decision.ACCEPTED, Decision.REJECTED, None]:
        cnt = await count_decisions(filled_db, "4567", decision)
        assert cnt == 0
