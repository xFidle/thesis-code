import datetime
import uuid
from collections.abc import AsyncGenerator, Generator
from pathlib import Path

import psycopg
import pytest
from pydantic import HttpUrl
from testcontainers.community.postgres import PostgresContainer

from collector.clip import Label
from collector.contract import Decision, DiscardedReason, Fetch, FetchTransaction, Photo
from collector.db import (
    Connection,
    DatabaseConfig,
    count_decisions,
    create_database_connection,
    decide_undecided,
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
        _ = await conn.execute("TRUNCATE photos, fetches RESTART IDENTITY CASCADE")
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


# ==============
# `record_fetch`
# ==============
async def test_record_fetch(filled_db: Connection) -> None:
    cursor = await filled_db.execute("SELECT p.id, f.fetcher FROM photos p JOIN fetches f ON p.fetch_id = f.id")
    assert {r["id"]: r["fetcher"] for r in await cursor.fetchall()} == {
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
    cursor = await filled_db.execute("SELECT id FROM photos WHERE id = 'p1'")
    rows = await cursor.fetchall()
    photo_id = next(iter(rows))["id"]

    for decision in [Decision.ACCEPTED, Decision.REJECTED, None]:
        photo = await set_decision(filled_db, photo_id, decision)
        assert photo.decision == decision


# ==================
# `decide_undecided`
# ==================
async def test_decide_undecided_empty(empty_db: Connection) -> None:
    assert await decide_undecided(empty_db, SET_ID, Decision.ACCEPTED) == []


async def test_decide_undecided(filled_db: Connection) -> None:
    await record_fetch(
        filled_db,
        FetchTransaction(
            fetch=fetch(id="f3", set_id=SET_ID, fetcher="EBAY_US", added=2, discarded=1),
            photos=[
                photo(fetch_id="f3", id="p5"),
                photo(fetch_id="f3", id="p6"),
                photo(fetch_id="f3", id="p7").model_copy(
                    update={"discarded": True, "discarded_reason": DiscardedReason.PHASH}
                ),
            ],
        ),
    )
    photos = await decide_undecided(filled_db, SET_ID, Decision.REJECTED)
    assert {p.id for p in photos} == {"p5", "p6"}
    assert all(p.decision == Decision.REJECTED for p in photos)
    assert await count_decisions(filled_db, SET_ID, Decision.ACCEPTED) == 2
    assert await count_decisions(filled_db, SET_ID, Decision.REJECTED) == 4
    assert await decide_undecided(filled_db, SET_ID, Decision.ACCEPTED) == []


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
