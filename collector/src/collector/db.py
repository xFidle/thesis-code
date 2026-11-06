from __future__ import annotations

import os
from collections import Counter
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import psycopg
from psycopg.rows import DictRow, dict_row
from pydantic import BaseModel

from collector.contract import Decision, FetchTransaction, Photo

type Connection = psycopg.AsyncConnection[DictRow]


class DatabaseConfig(BaseModel):
    url: str

    @classmethod
    def load_from_env(cls) -> DatabaseConfig:
        return DatabaseConfig(url=os.environ["COLLECTOR_DB_URL"])


@asynccontextmanager
async def create_database_connection(cfg: DatabaseConfig) -> AsyncGenerator[Connection]:
    conn = await psycopg.AsyncConnection[DictRow].connect(cfg.url, autocommit=True, row_factory=dict_row)
    try:
        yield conn
    finally:
        await conn.close()


async def record_fetch(conn: Connection, transaction: FetchTransaction) -> None:
    f = transaction.fetch.model_dump(mode="json")
    async with conn.transaction():
        await conn.execute(
            t"""
            INSERT INTO fetches (
                id,
                set_id,
                fetcher,
                added,
                discarded,
                fetched_at
            )
            VALUES (
                {f["id"]},
                {f["set_id"]},
                {f["fetcher"]},
                {f["added"]},
                {f["discarded"]},
                {f["fetched_at"]}
            )
            """
        )
        for p in (photo.model_dump(mode="json", context="db") for photo in transaction.photos):
            await conn.execute(
                t"""
                INSERT INTO photos (
                    id,
                    fetch_id,
                    set_id,
                    fetcher,
                    phash,
                    clip_label,
                    clip_embedding,
                    source_url,
                    photo_url,
                    decision,
                    submodel,
                    discarded,
                    discarded_reason
                )
                VALUES (
                    {p["id"]},
                    {p["fetch_id"]},
                    {p["set_id"]},
                    {p["fetcher"]},
                    {p["phash"]},
                    {p["clip_label"]},
                    {p["clip_embedding"]}::vector,
                    {p["source_url"]},
                    {p["photo_url"]},
                    {p["decision"]},
                    {p["submodel"]},
                    {p["discarded"]},
                    {p["discarded_reason"]}
                )
                """
            )


async def fetch_counts(conn: Connection, set_id: str) -> Counter[str]:
    cur = await conn.execute(
        t"SELECT fetcher, count(*) AS n FROM fetches WHERE set_id = {set_id} GROUP BY fetcher",
    )
    rows = await cur.fetchall()
    return Counter({row["fetcher"]: row["n"] for row in rows})


async def photos_for_set(conn: Connection, set_id: str) -> list[Photo]:
    cur = await conn.execute(
        t"""
        SELECT
            p.id,
            p.set_id,
            p.fetch_id,
            p.phash,
            p.clip_label,
            p.clip_embedding::real[] AS clip_embedding,
            p.fetcher,
            p.source_url,
            p.photo_url,
            p.decision,
            p.submodel,
            p.discarded,
            p.discarded_reason
        FROM photos p JOIN fetches f ON p.fetch_id = f.id
        WHERE p.set_id = {set_id} ORDER BY f.fetched_at, p.seq
        """
    )
    rows = await cur.fetchall()
    return [Photo.model_validate(row) for row in rows]


async def set_decision(
    conn: Connection, photo_id: str, decision: Decision | None, submodel: int | None = None
) -> Photo:
    cur = await conn.execute(
        t"""
        UPDATE photos SET decision = {decision}, submodel = {submodel} WHERE id = {photo_id}
        RETURNING
            id,
            set_id,
            fetch_id,
            phash,
            clip_label,
            clip_embedding::real[] AS clip_embedding,
            fetcher,
            source_url,
            photo_url,
            decision,
            submodel,
            discarded,
            discarded_reason
        """,
    )
    row = await cur.fetchall()
    return Photo.model_validate(next(iter(row)))


async def count_decisions(conn: Connection, set_id: str, decision: Decision | None) -> int:
    cur = await conn.execute(
        t"SELECT count(*) AS n FROM photos WHERE set_id = {set_id} AND decision = {decision}",
    )
    row = await cur.fetchall()
    return next(iter(row))["n"]
