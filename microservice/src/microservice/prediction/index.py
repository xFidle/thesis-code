from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from microservice.database import ImageEmbedding, Source

type Embedding = npt.NDArray[np.float32]


def set_number(label: str) -> str:
    return f"{label.partition('_')[0]}-1"


@dataclass(frozen=True)
class Prediction:
    set_no: str
    label: str
    similarity: float


class ImageIndex(Protocol):
    async def nearest(self, embedding: Embedding, k: int) -> list[Prediction]: ...
    async def add_upload(self, installation_id: uuid.UUID, uri: str, embedding: Embedding) -> ImageEmbedding: ...
    async def set_label(self, id: uuid.UUID, label: str) -> ImageEmbedding: ...


@dataclass(frozen=True)
class PostgresImageIndex:
    sessions: async_sessionmaker[AsyncSession]

    async def nearest(self, embedding: Embedding, k: int) -> list[Prediction]:
        similarity = func.max(1 - ImageEmbedding.embedding.cosine_distance(embedding)).label("similarity")
        stmt = (
            select(ImageEmbedding.label, similarity)
            .where(ImageEmbedding.label.is_not(None))
            .group_by(ImageEmbedding.label)
            .order_by(similarity.desc())
            .limit(k)
        )
        async with self.sessions() as session:
            result = await session.execute(stmt)
        return [Prediction(set_no=set_number(label), label=label, similarity=sim) for label, sim in result if label is not None]

    async def add_upload(self, installation_id: uuid.UUID, uri: str, embedding: Embedding) -> ImageEmbedding:
        async with self.sessions() as session, session.begin():
            img = ImageEmbedding(
                id=uuid.uuid4(),
                installation_id=installation_id,
                label=None,
                source=Source.UPLOADED,
                uri=uri,
                embedding=embedding,
            )
            session.add(img)
            return img

    async def set_label(self, id: uuid.UUID, label: str) -> ImageEmbedding:
        async with self.sessions() as session, session.begin():
            stmt = (
                update(ImageEmbedding)
                .where(ImageEmbedding.id == id, ImageEmbedding.label.is_(None))
                .values(label=label)
                .returning(ImageEmbedding)
            )
            return (await session.execute(stmt)).scalar_one()
