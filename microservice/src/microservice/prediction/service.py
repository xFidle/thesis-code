from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import httpx

from microservice.database import ImageEmbedding
from microservice.prediction.index import Embedding, ImageIndex, Prediction, UploadBody
from microservice.storage import Storage

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    def embed(self, images: Sequence[bytes]) -> Embedding: ...


@dataclass(frozen=True)
class SinglePredictionResult:
    upload: ImageEmbedding
    predictions: list[Prediction]


@dataclass(frozen=True)
class PredictionService:
    model: Embedder
    index: ImageIndex
    storage: Storage

    alpha: float = 0.05

    async def predict(self, installation_id: uuid.UUID, images: list[bytes], ext: list[str]) -> list[SinglePredictionResult]:
        assert len(images) == len(ext)
        n = len(images)

        embeddings = [e for e in await asyncio.to_thread(self.model.embed, images)]
        predictions = await self.index.nearest(embeddings, alpha=self.alpha)

        async def _safe_put(uri: Path, img: bytes) -> str | None:
            try:
                result = await self.storage.put(uri, img)
                logger.info("Uploaded new image to fileserver: %s", result)
                return result
            except httpx.HTTPError as e:
                logger.warning("Failed to upload image %s: %s", uri, e)
                return None

        async with asyncio.TaskGroup() as tg:
            tasks = [tg.create_task(_safe_put(Path(f"uploads/{uuid.uuid4().hex}{ext[i]}"), images[i])) for i in range(n)]
        uris = [task.result() for task in tasks]

        uploads = await self.index.upload(installation_id, [UploadBody(uris[i], embeddings[i]) for i in range(n)])
        logger.info("Inserted %d requested images for installation %s", len(uploads), installation_id)
        return [SinglePredictionResult(u, p) for u, p in zip(uploads, predictions, strict=True)]
