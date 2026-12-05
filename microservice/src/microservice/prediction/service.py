from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from microservice.database import ImageEmbedding, Source
from microservice.prediction.model import EmbeddingModel
from microservice.storage import Storage

type Embedding = npt.NDArray[np.float32]


@dataclass(frozen=True)
class Prediction:
    label: str
    similarity: float
    probability: float


@dataclass(frozen=True)
class PredictionService:
    model: EmbeddingModel
    storage: Storage
    neighbours: int = 50
    scale: float = 1.0

    async def embed(self, image: bytes) -> Embedding:
        (embedding,) = await asyncio.to_thread(self.model.embed, [image])
        return embedding

    async def predict(self, session: AsyncSession, embedding: Embedding, k: int) -> list[Prediction]:
        # TODO: lookup for better methods
        distance = ImageEmbedding.embedding.cosine_distance(embedding)
        top_closest = (
            select(ImageEmbedding, (1 - distance).label("similarity"))
            .where(ImageEmbedding.label.is_not(None))
            .order_by(distance)
            .limit(self.neighbours)
            .subquery()
        )
        grouped = (
            select(top_closest.c.label, func.avg(top_closest.c.similarity).label("similarity"))
            .group_by(top_closest.c.label)
            .subquery()
        )
        scaled = func.exp(grouped.c.similarity * self.scale)
        score = scaled / func.sum(scaled).over()
        stmt = select(grouped.c.label, grouped.c.similarity, score).order_by(score.desc()).limit(k)
        result = await session.execute(stmt)
        return [Prediction(label=label, similarity=sim, probability=prob) for label, sim, prob in result]

    async def save_upload(self, session: AsyncSession, image: bytes, ext: str, embedding: Embedding) -> None:
        key = await self.storage.put(image, ext)
        session.add(ImageEmbedding(id=uuid.uuid4(), label=None, source=Source.UPLOADED, uri=key, embedding=embedding))
