from __future__ import annotations

import sqlite3
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

import aiosqlite
from pydantic_settings import BaseSettings, SettingsConfigDict

from collector.contract import Photo


class DatabaseConfig(BaseSettings):
    path: Path
    init_script: Path
    model_config = SettingsConfigDict(env_prefix="COLLECTOR_DB_", env_file=".env", extra="ignore")

    @classmethod
    def load_from_env(cls) -> DatabaseConfig:
        return DatabaseConfig()  # pyright: ignore[reportCallIssue]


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
            (id, set_id, source, thumbnail_url, photo_url, phash, fetched_at, downloaded_at)
        VALUES (:id, :set_id, :source, :thumbnail_url, :photo_url, :phash, :fetched_at, :downloaded_at)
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
