from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum

import numpy as np
import numpy.typing as npt
from pgvector.sqlalchemy import Vector  # pyright: ignore[reportMissingTypeStubs]
from sqlalchemy import Enum, Identity, func, select, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Source(StrEnum):
    REAL = "REAL"
    RENDER = "RENDER"
    UPLOADED = "UPLOADED"


class Base(DeclarativeBase):
    pass


class ImageEmbedding(Base):
    __tablename__ = "images"

    id: Mapped[int] = mapped_column(Identity(), primary_key=True)
    label: Mapped[str | None]
    source: Mapped[Source] = mapped_column(Enum(Source))
    uri: Mapped[str] = mapped_column(unique=True)
    embedding: Mapped[npt.NDArray[np.float32]] = mapped_column(Vector(512))


async def init_db(engine: AsyncEngine) -> None:
    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.create_all)


async def nearest_set(
    session: AsyncSession, embedding: npt.NDArray[np.float32], k: int, n: int = 50, scale: float = 1.0
) -> Sequence[tuple[str, float, float]]:
    # TODO: lookup for better methods
    distance = ImageEmbedding.embedding.cosine_distance(embedding)
    top_closest = (
        select(ImageEmbedding, (1 - distance).label("similarity"))
        .where(ImageEmbedding.label.is_not(None))
        .order_by(distance)
        .limit(n)
        .subquery()
    )
    grouped = (
        select(top_closest.c.label, func.avg(top_closest.c.similarity).label("similarity"))
        .group_by(top_closest.c.label)
        .subquery()
    )
    score = func.exp(grouped.c.similarity * scale) / func.sum(func.exp(grouped.c.similarity * scale)).over()
    stmt = select(grouped.c.label, grouped.c.similarity, score).order_by(score.desc()).limit(k)
    result = await session.execute(stmt)
    return [(label, sim, score) for label, sim, score in result]
