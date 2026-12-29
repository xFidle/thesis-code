from __future__ import annotations

import os
from collections import Counter
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import datetime

from pgvector.sqlalchemy import Vector
from pydantic import BaseModel
from sqlalchemy import BigInteger, DateTime, ForeignKey, Identity, SmallInteger, String, func, literal, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from collector.contract import Decision, FetchTransaction, Photo

type Connection = async_sessionmaker[AsyncSession]


class Base(DeclarativeBase):
    """Maps tables created by database/init.sql script, which also owns constraints and indexes."""


class FetchRow(Base):
    __tablename__ = "fetches"

    id: Mapped[str] = mapped_column(primary_key=True)
    set_id: Mapped[str]
    fetcher: Mapped[str]
    added: Mapped[int]
    discarded: Mapped[int]
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class PhotoRow(Base):
    __tablename__ = "photos"

    id: Mapped[str] = mapped_column(primary_key=True)
    seq: Mapped[int] = mapped_column(BigInteger, Identity(always=True))
    fetch_id: Mapped[str] = mapped_column(ForeignKey(FetchRow.id))
    set_id: Mapped[str]
    phash: Mapped[int] = mapped_column(BigInteger)
    clip_label: Mapped[str]
    clip_embedding: Mapped[list[float]] = mapped_column(Vector(512))
    fetcher: Mapped[str]
    source_url: Mapped[str]
    photo_url: Mapped[str]
    decision: Mapped[str | None]
    submodel: Mapped[int | None] = mapped_column(SmallInteger)
    discarded: Mapped[bool]
    discarded_reason: Mapped[str | None]


class DatabaseConfig(BaseModel):
    url: str

    @classmethod
    def load_from_env(cls) -> DatabaseConfig:
        return DatabaseConfig(url=os.environ["COLLECTOR_DB_URL"])


@asynccontextmanager
async def create_database_connection(cfg: DatabaseConfig) -> AsyncGenerator[Connection]:
    engine = create_async_engine(cfg.url)
    try:
        yield async_sessionmaker(engine, expire_on_commit=False)
    finally:
        await engine.dispose()


async def record_fetch(conn: Connection, transaction: FetchTransaction) -> None:
    async with conn.begin() as session:
        session.add(FetchRow(**transaction.fetch.model_dump()))
        await session.flush()
        session.add_all(PhotoRow(**photo.model_dump(mode="json", context="db")) for photo in transaction.photos)


async def fetch_counts(conn: Connection, set_id: str) -> Counter[str]:
    stmt = select(FetchRow.fetcher, func.count()).where(FetchRow.set_id == set_id).group_by(FetchRow.fetcher)
    async with conn() as session:
        rows = (await session.execute(stmt)).all()
    return Counter({fetcher: n for fetcher, n in rows})


async def photos_for_set(conn: Connection, set_id: str) -> list[Photo]:
    stmt = (
        select(PhotoRow)
        .join(FetchRow, PhotoRow.fetch_id == FetchRow.id)
        .where(PhotoRow.set_id == set_id)
        .order_by(FetchRow.fetched_at, PhotoRow.seq)
    )
    async with conn() as session:
        rows = (await session.scalars(stmt)).all()
    return [Photo.model_validate(row, from_attributes=True) for row in rows]


async def set_decision(
    conn: Connection, photo_id: str, decision: Decision | None, submodel: int | None = None
) -> Photo:
    stmt = (
        update(PhotoRow).where(PhotoRow.id == photo_id).values(decision=decision, submodel=submodel).returning(PhotoRow)
    )
    async with conn.begin() as session:
        rows = (await session.scalars(stmt)).all()
    return Photo.model_validate(next(iter(rows)), from_attributes=True)


async def count_decisions(conn: Connection, set_id: str, decision: Decision | None) -> int:
    stmt = (
        select(func.count())
        .select_from(PhotoRow)
        .where(PhotoRow.set_id == set_id, PhotoRow.decision == literal(decision, String))
    )
    async with conn() as session:
        return (await session.scalars(stmt)).one()
