from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass
from functools import cached_property
from typing import Protocol

import numpy as np
import numpy.typing as npt
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from microservice.database import ImageEmbedding, ImageSource, ImageType

type Embedding = npt.NDArray[np.float32]


class IndexError(RuntimeError):
    pass


def set_number(label: str) -> str:
    return f"{label.partition('_')[0]}-1"


@dataclass(frozen=True)
class Quantiles:
    q10: float
    q25: float


@dataclass(frozen=True)
class Prediction:
    set_no: str
    label: str
    similarity: float
    uri: str


class ImageIndex(Protocol):
    async def nearest(self, embedding: Embedding, alpha: float = 0.05) -> list[Prediction]: ...
    async def upload(self, installation_id: uuid.UUID, uri: str, embedding: Embedding) -> ImageEmbedding: ...
    async def set_label(self, id: uuid.UUID, label: str) -> ImageEmbedding: ...

    @cached_property
    def quantiles(self) -> asyncio.Task[Quantiles]: ...


@dataclass(frozen=True)
class PostgresImageIndex:
    sessions: async_sessionmaker[AsyncSession]

    async def nearest(self, embedding: Embedding, alpha: float = 0.05) -> list[Prediction]:
        async with self.sessions() as session:
            stmt = select(ImageEmbedding.calibration_score).where(ImageEmbedding.type == ImageType.CALIBRATION)
            calibrated = np.array([s for s in await session.scalars(stmt) if s is not None])

            if not np.isfinite(calibrated).all():
                raise IndexError("Every calibrated image must have a valid calibration score.")

            n = len(calibrated)
            if n == 0:
                raise IndexError("No calibration images found.")

            k = int(np.ceil((n + 1) * (1 - alpha)))
            quantile = np.sort(calibrated)[k - 1]

            distance = ImageEmbedding.embedding.cosine_distance(embedding)
            stmt = (
                select(ImageEmbedding.label, ImageEmbedding.uri, distance)
                .where(
                    ImageEmbedding.label.is_not(None),
                    ImageEmbedding.type == ImageType.GALLERY,
                    ImageEmbedding.source != ImageSource.UPLOADED,
                )
                .distinct(ImageEmbedding.label)
                .order_by(ImageEmbedding.label, distance)
            )
            result = (await session.execute(stmt)).all()

        if not result:
            return []

        nearest_distance = max(min(dist for _, _, dist in result), 1e-6)
        predictions = [
            Prediction(set_no=set_number(label), label=label, similarity=1 - dist, uri=uri)
            for label, uri, dist in result
            if label is not None and dist / nearest_distance <= quantile
        ]
        predictions.sort(key=lambda p: p.similarity, reverse=True)
        return predictions

    async def upload(self, installation_id: uuid.UUID, uri: str, embedding: Embedding) -> ImageEmbedding:
        async with self.sessions() as session, session.begin():
            img = ImageEmbedding(
                id=uuid.uuid4(),
                installation_id=installation_id,
                label=None,
                source=ImageSource.UPLOADED,
                type=ImageType.GALLERY,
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

    @cached_property
    def quantiles(self) -> asyncio.Task[Quantiles]:
        return asyncio.create_task(self._calculate_quantiles())

    async def _calculate_quantiles(self) -> Quantiles:
        async with self.sessions() as session:
            stmt = select(ImageEmbedding.calibration_similarity).where(ImageEmbedding.type == ImageType.CALIBRATION)
            calibrated = np.array([s for s in await session.scalars(stmt) if s is not None])
            q = np.quantile(calibrated, [0.10, 0.25])
            return Quantiles(q10=q[0], q25=q[1])
