from __future__ import annotations

import os
import sqlite3
from collections import Counter
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

import aiosqlite
from pydantic import BaseModel

from collector.contract import Decision, FetchTransaction, Photo


class DatabaseConfig(BaseModel):
    path: str
    init_script: str

    @classmethod
    def load_from_env(cls) -> DatabaseConfig:
        path = os.environ["COLLECTOR_DB_PATH"]
        init_script = Path(os.environ["COLLECTOR_DB_INIT_SCRIPT"]).read_text()
        return DatabaseConfig(path=path, init_script=init_script)


@asynccontextmanager
async def create_database_connection(cfg: DatabaseConfig) -> AsyncGenerator[aiosqlite.Connection]:
    Path(cfg.path).parent.mkdir(exist_ok=True, parents=True)
    conn = await aiosqlite.connect(cfg.path)
    conn.row_factory = sqlite3.Row
    await conn.execute("PRAGMA foreign_keys = ON")
    await conn.executescript(cfg.init_script)
    try:
        yield conn
    finally:
        await conn.close()


async def record_fetch(conn: aiosqlite.Connection, transaction: FetchTransaction) -> None:
    async with conn.execute(
        """
        INSERT INTO fetches 
            (id, set_id, fetcher, added, discarded, fetched_at) 
        VALUES (:id, :set_id, :fetcher, :added, :discarded, :fetched_at)
        """,
        transaction.fetch.model_dump(mode="json"),
    ) as cursor:
        _ = await cursor.fetchall()

    await conn.executemany(
        """
        INSERT OR IGNORE INTO photos
            (id, fetch_id, set_id, source, phash, source_url, photo_url, decision, discarded)
        VALUES (:id, :fetch_id, :set_id, :source, :phash, :source_url, :photo_url, :decision, :discarded)
        """,
        [p.model_dump(mode="json", context="db") for p in transaction.photos],
    )
    await conn.commit()


async def fetch_counts(conn: aiosqlite.Connection, set_id: str) -> Counter[str]:
    async with conn.execute(
        "SELECT fetcher, count(*) FROM fetches WHERE set_id = ? GROUP BY fetcher",
        (set_id,),
    ) as cursor:
        rows = await cursor.fetchall()
    return Counter({row[0]: row[1] for row in rows})


async def photos_for_set(conn: aiosqlite.Connection, set_id: str) -> list[Photo]:
    async with conn.execute(
        """
        SELECT p.id, p.set_id, p.fetch_id, p.phash, p.source, p.source_url, p.photo_url, p.decision, p.discarded
        FROM photos p JOIN fetches f ON p.fetch_id = f.id
        WHERE p.set_id = ? ORDER by f.fetched_at, p.rowid
        """,
        (set_id,),
    ) as cursor:
        rows = await cursor.fetchall()
    return [Photo.model_validate(dict(row)) for row in rows]


async def set_decision(conn: aiosqlite.Connection, photo_id: str, decision: Decision | None) -> Photo:
    async with conn.execute(
        "UPDATE photos SET decision = ? WHERE id = ? RETURNING *",
        (decision, photo_id),
    ) as cursor:
        row = await cursor.fetchall()
    await conn.commit()
    return Photo.model_validate(dict(next(iter(row))))


async def count_decisions(conn: aiosqlite.Connection, set_id: str, decision: Decision | None) -> int:
    async with conn.execute(
        "SELECT count(*) FROM photos WHERE set_id = ? AND decision = ?",
        (set_id, decision),
    ) as cursor:
        row = await cursor.fetchall()
    return next(iter(row))[0]
