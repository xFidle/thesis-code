from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, Self

import numpy as np
import numpy.typing as npt
from pgvector.sqlalchemy import Vector
from sqlalchemy import Integer, cast, column, func, select, update, values
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from microservice.database import ImageEmbedding, ImageSource, ImageType

type Embedding = npt.NDArray[np.float32]


class IndexError(RuntimeError):
    pass


def set_number(label: str) -> str:
    return f"{label.partition('_')[0]}-1"


@dataclass(frozen=True)
class UploadBody:
    uri: str | None
    embedding: Embedding


@dataclass(frozen=True)
class Quantiles:
    q10: float
    q25: float


@dataclass(frozen=True)
class Prediction:
    set_no: str
    label: str
    similarity: float
    uri: str | None


@dataclass(frozen=True)
class Calibration:
    scores: npt.NDArray[np.float64]
    similarities: npt.NDArray[np.float64]

    @classmethod
    async def load(cls, sessions: async_sessionmaker[AsyncSession]) -> Self:
        async with sessions() as session:
            stmt = select(ImageEmbedding.calibration_score, ImageEmbedding.calibration_similarity).where(
                ImageEmbedding.type == ImageType.CALIBRATION
            )
            rows = (await session.execute(stmt)).all()

        scores = np.array([s for s, _ in rows if s is not None], dtype=np.float64)
        if not np.isfinite(scores).all():
            raise IndexError("Every calibrated image must have a valid calibration score.")
        if len(scores) == 0:
            raise IndexError("No calibration images found.")

        similarities = np.array([s for _, s in rows if s is not None], dtype=np.float64)
        return cls(scores=np.sort(scores), similarities=similarities)

    def threshold(self, alpha: float) -> float:
        n = len(self.scores)
        k = int(np.ceil((n + 1) * (1 - alpha)))
        if k > n:
            return float("inf")
        return float(self.scores[k - 1])

    @property
    def quantiles(self) -> Quantiles:
        q10, q25 = np.quantile(self.similarities, [0.10, 0.25])
        return Quantiles(q10=float(q10), q25=float(q25))


class ImageIndex(Protocol):
    @property
    def calibration(self) -> Calibration: ...

    async def nearest(self, embeddings: Sequence[Embedding], alpha: float) -> list[list[Prediction]]: ...
    async def upload(self, installation_id: uuid.UUID, entries: list[UploadBody]) -> list[ImageEmbedding]: ...
    async def set_label(self, installation_id: uuid.UUID, id: uuid.UUID, label: str) -> ImageEmbedding | None: ...


@dataclass(frozen=True)
class PostgresImageIndex:
    sessions: async_sessionmaker[AsyncSession]
    calibration: Calibration

    async def nearest(self, embeddings: Sequence[Embedding], alpha: float) -> list[list[Prediction]]:
        async with self.sessions() as session:
            query_embeddings = values(
                column("id", Integer),
                column("embedding", Vector(512)),
                name="query",
            ).data([(i, embedding) for i, embedding in enumerate(embeddings)])

            distance = ImageEmbedding.embedding.cosine_distance(cast(query_embeddings.c.embedding, Vector(512)))
            group_min_distance = func.min(distance).over(partition_by=(query_embeddings.c.id))
            query_stmt = (
                select(query_embeddings.c.id, ImageEmbedding.label, ImageEmbedding.uri, distance, group_min_distance)
                .select_from(query_embeddings.join(ImageEmbedding, ImageEmbedding.type == ImageType.GALLERY))
                .where(
                    ImageEmbedding.label.is_not(None),
                    ImageEmbedding.source != ImageSource.UPLOADED,
                )
                .distinct(ImageEmbedding.label, query_embeddings.c.id)
                .order_by(ImageEmbedding.label, query_embeddings.c.id, distance)
            )
            result = (await session.execute(query_stmt)).all()

        predictions: list[list[Prediction]] = [[] for _ in range(len(embeddings))]
        for row in result:
            id, label, uri, dist, min_dist = row
            if label is not None and dist / min_dist <= self.calibration.threshold(alpha):
                predictions[int(id)].append(Prediction(set_no=set_number(label), label=label, similarity=1 - dist, uri=uri))

        for p in predictions:
            p.sort(key=lambda x: x.similarity, reverse=True)
        return predictions

    async def upload(self, installation_id: uuid.UUID, entries: Sequence[UploadBody]) -> list[ImageEmbedding]:
        async with self.sessions() as session, session.begin():
            imgs = [
                ImageEmbedding(
                    id=uuid.uuid4(),
                    installation_id=installation_id,
                    label=None,
                    source=ImageSource.UPLOADED,
                    type=ImageType.GALLERY,
                    uri=e.uri,
                    embedding=e.embedding,
                )
                for e in entries
            ]
            session.add_all(imgs)
            return imgs

    async def set_label(self, installation_id: uuid.UUID, id: uuid.UUID, label: str) -> ImageEmbedding | None:
        """Label an unlabelled image of given installation. Returns `None` if there is no such image."""
        async with self.sessions() as session, session.begin():
            stmt = (
                update(ImageEmbedding)
                .where(
                    ImageEmbedding.id == id,
                    ImageEmbedding.installation_id == installation_id,
                    ImageEmbedding.label.is_(None),
                )
                .values(label=label)
                .returning(ImageEmbedding)
            )
            return (await session.execute(stmt)).scalar_one_or_none()
