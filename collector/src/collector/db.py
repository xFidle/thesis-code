from __future__ import annotations

import os
import sqlite3
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

import aiosqlite
from pydantic import BaseModel

from collector.contract import Decision, Photo


class DatabaseConfig(BaseModel):
    path: Path
    init_script: Path

    @classmethod
    def load_from_env(cls) -> DatabaseConfig:
        path = Path(os.environ["COLLECTOR_DB_PATH"])
        init_script = Path(os.environ["COLLECTOR_DB_INIT_SCRIPT"])
        return DatabaseConfig(path=path, init_script=init_script)


@asynccontextmanager
async def create_database_connection(cfg: DatabaseConfig) -> AsyncGenerator[aiosqlite.Connection]:
    cfg.path.parent.mkdir(exist_ok=True, parents=True)
    conn = await aiosqlite.connect(cfg.path)
    conn.row_factory = sqlite3.Row
    await conn.executescript(cfg.init_script.read_text())

    try:
        yield conn
    finally:
        await conn.close()


async def insert_photos(conn: aiosqlite.Connection, photos: list[Photo]) -> None:
    await conn.executemany(
        """
        INSERT OR IGNORE INTO photos
            (id, set_id, source, phash, source_url, photo_url, decision, discarded, fetched_at)
        VALUES (:id, :set_id, :source, :phash, :source_url, :photo_url, :decision, :discarded, :fetched_at)
        """,
        [p.model_dump(mode="json", context="db") for p in photos],
    )
    await conn.commit()


async def photos_for_set(conn: aiosqlite.Connection, set_id: str) -> list[Photo]:
    async with conn.execute(
        "SELECT * FROM photos WHERE set_id = ? ORDER BY fetched_at",
        (set_id,),
    ) as cursor:
        rows = await cursor.fetchall()
    return [Photo.model_validate(dict(row)) for row in rows]


async def set_decisions(conn: aiosqlite.Connection, decisions: dict[str, Decision | None]) -> list[Photo]:
    photos: list[Photo] = []
    for photo_id, decision in decisions.items():
        async with conn.execute(
            "UPDATE photos SET decision = ? WHERE id = ? RETURNING *",
            (decision, photo_id),
        ) as cursor:
            row = await cursor.fetchone()
        if row is not None:
            photos.append(Photo.model_validate(dict(row)))

    await conn.commit()
    return photos


async def count_decisions(conn: aiosqlite.Connection, set_id: str, decision: Decision) -> int:
    async with conn.execute(
        "SELECT count(*) FROM photos WHERE set_id = ? AND decision = ?",
        (set_id, decision),
    ) as cursor:
        row = await cursor.fetchone()
    return row[0] if row is not None else 0
