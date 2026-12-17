from __future__ import annotations

import asyncio
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from microservice.database import ImageEmbedding
from microservice.prediction.index import Embedding, ImageIndex, Prediction
from microservice.storage import Storage


class Embedder(Protocol):
    def embed(self, images: Sequence[bytes]) -> Embedding: ...


@dataclass(frozen=True)
class PredictionResult:
    upload: ImageEmbedding
    predictions: list[Prediction]


@dataclass(frozen=True)
class PredictionService:
    model: Embedder
    index: ImageIndex
    storage: Storage

    async def predict(self, installation_id: uuid.UUID, image: bytes, ext: str) -> PredictionResult:
        (embedding,) = await asyncio.to_thread(self.model.embed, [image])
        predictions = await self.index.nearest(embedding)
        dest = Path(f"uploads/{uuid.uuid4().hex}{ext}")
        uri = await self.storage.put(dest, image)
        upload = await self.index.upload(installation_id, uri, embedding)
        return PredictionResult(upload, predictions)

    async def add_label(self, id: uuid.UUID, label: str) -> ImageEmbedding:
        return await self.index.set_label(id, label)
