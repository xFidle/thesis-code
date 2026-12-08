from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from microservice.bricklink import BricklinkClient, ItemInfo
from microservice.database import ImageEmbedding, Source
from microservice.prediction.model import EmbeddingModel, InferenceError
from microservice.storage import Storage

type Embedding = npt.NDArray[np.float32]


@dataclass(frozen=True)
class Prediction:
    label: str
    similarity: float


@dataclass(frozen=True)
class PredictionService:
    model: EmbeddingModel
    storage: Storage
    sessions: async_sessionmaker[AsyncSession]
    bricklink: BricklinkClient | None = None

    async def embed(self, image: bytes) -> Embedding:
        (embedding,) = await asyncio.to_thread(self.model.embed, [image])
        return embedding

    async def predict(self, embedding: Embedding, k: int) -> list[Prediction]:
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
        return [Prediction(label=label, similarity=sim) for label, sim in result if label is not None]

    async def enrich(self, labels: list[str]) -> list[ItemInfo | None]:
        if self.bricklink is None:
            return [None] * len(labels)
        return await asyncio.gather(*(self.bricklink.get_info(f"{label.partition('_')[0]}-1") for label in labels))

    async def save_upload(self, installation_id: uuid.UUID, image: bytes, ext: str, embedding: Embedding) -> ImageEmbedding:
        key = await self.storage.put(image, ext)
        async with self.sessions() as session, session.begin():
            img = ImageEmbedding(
                id=uuid.uuid4(),
                installation_id=installation_id,
                label=None,
                source=Source.UPLOADED,
                uri=key,
                embedding=embedding,
            )
            session.add(img)
            return img

    async def add_label(self, id: uuid.UUID, label: str) -> ImageEmbedding:
        async with self.sessions() as session, session.begin():
            update_stmt = (
                update(ImageEmbedding)
                .where(ImageEmbedding.id == id, ImageEmbedding.label.is_(None))
                .values(label=label)
                .returning(ImageEmbedding)
            )
            return (await session.execute(update_stmt)).scalar_one()

    async def check(self) -> bool:
        try:
            image = cv2.imencode(".png", np.zeros((256, 256, 3), dtype=np.uint8))[1].tobytes()
            _ = await self.embed(image)
            return True
        except InferenceError:
            return False
