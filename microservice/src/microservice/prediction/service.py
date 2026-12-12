from __future__ import annotations

import asyncio
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from microservice.bricklink import ItemInfo
from microservice.database import ImageEmbedding
from microservice.prediction.index import Embedding, ImageIndex, Prediction
from microservice.storage import Storage


class Embedder(Protocol):
    def embed(self, images: Sequence[bytes]) -> Embedding: ...


class SetCatalog(Protocol):
    async def get_info(self, no: str) -> ItemInfo | None: ...


def set_number(label: str) -> str:
    return f"{label.partition('_')[0]}-1"


@dataclass(frozen=True)
class Match:
    prediction: Prediction
    bricklink: ItemInfo | None


@dataclass(frozen=True)
class PredictionResult:
    upload: ImageEmbedding
    matches: list[Match]


@dataclass(frozen=True)
class PredictionService:
    model: Embedder
    index: ImageIndex
    storage: Storage
    catalog: SetCatalog | None = None

    async def predict(self, installation_id: uuid.UUID, image: bytes, ext: str, k: int) -> PredictionResult:
        (embedding,) = await asyncio.to_thread(self.model.embed, [image])
        predictions = await self.index.nearest(embedding, k)
        infos = await self._lookup([p.label for p in predictions])
        uri = await self.storage.put(image, ext)
        upload = await self.index.add_upload(installation_id, uri, embedding)
        return PredictionResult(upload, [Match(p, info) for p, info in zip(predictions, infos, strict=True)])

    async def _lookup(self, labels: list[str]) -> list[ItemInfo | None]:
        if self.catalog is None:
            return [None] * len(labels)
        return await asyncio.gather(*(self.catalog.get_info(set_number(label)) for label in labels))
