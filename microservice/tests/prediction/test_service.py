import asyncio
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
import pytest

from microservice.database import ImageEmbedding, ImageSource, ImageType
from microservice.prediction import PredictionService
from microservice.prediction.index import Embedding, Prediction, Quantiles
from microservice.prediction.model import InvalidImageError
from microservice.storage import Storage

INSTALLATION = uuid.uuid4()
EMBEDDING = np.array([1.0, 0.0], dtype=np.float32)
PREDICTIONS = [
    Prediction("4501-1", "4501_2", 0.9, "gallery/real/4501_2/0.jpg"),
    Prediction("4483", "4483", 0.8, "gallery/real/4483/0.jpg"),
]


class FakeModel:
    def __init__(self) -> None:
        self.decodable = True

    def embed(self, images: Sequence[bytes]) -> Embedding:
        if not self.decodable:
            raise InvalidImageError
        return np.stack([EMBEDDING] * len(images))


@dataclass
class FakeIndex:
    predictions: list[Prediction]
    uploads: list[ImageEmbedding] = field(default_factory=list[ImageEmbedding])

    async def nearest(self, embedding: Embedding, alpha: float = 0.01) -> list[Prediction]:
        return self.predictions

    async def upload(self, installation_id: uuid.UUID, uri: str, embedding: Embedding) -> ImageEmbedding:
        upload = ImageEmbedding(
            id=uuid.uuid4(),
            installation_id=installation_id,
            label=None,
            source=ImageSource.UPLOADED,
            type=ImageType.GALLERY,
            uri=uri,
            embedding=embedding,
        )
        self.uploads.append(upload)
        return upload

    async def set_label(self, id: uuid.UUID, label: str) -> ImageEmbedding:
        (upload,) = (u for u in self.uploads if u.id == id)
        upload.label = label
        return upload

    @cached_property
    def quantiles(self) -> asyncio.Task[Quantiles]:
        return asyncio.create_task(self._quantiles())

    async def _quantiles(self) -> Quantiles:
        return Quantiles(q10=0.0, q25=0.0)


class FakeStorage(Storage):
    def __init__(self) -> None:
        self.puts: list[tuple[str, bytes]] = []

    async def check(self) -> bool:
        return True

    async def aclose(self) -> None:
        pass

    def uri(self, dest: Path) -> str:
        return str(dest)

    async def put(self, dest: Path, data: bytes) -> str:
        self.puts.append((self.uri(dest), data))
        return self.uri(dest)

    async def get(self, src: Path) -> bytes:
        raise NotImplementedError


@pytest.fixture
def model() -> FakeModel:
    return FakeModel()


@pytest.fixture
def index() -> FakeIndex:
    return FakeIndex(PREDICTIONS)


@pytest.fixture
def storage() -> FakeStorage:
    return FakeStorage()


@pytest.fixture
def service(model: FakeModel, index: FakeIndex, storage: FakeStorage) -> PredictionService:
    return PredictionService(model, index, storage)


async def test_predict_returns_nearest_predictions(service: PredictionService) -> None:
    result = await service.predict(INSTALLATION, b"image", ".jpg")
    assert result.predictions == PREDICTIONS


async def test_predict_stores_image_and_indexes_its_embedding(
    service: PredictionService, index: FakeIndex, storage: FakeStorage
) -> None:
    result = await service.predict(INSTALLATION, b"image", ".jpg")
    ((key, data),) = storage.puts
    assert key.startswith("uploads/") and key.endswith(".jpg")
    assert data == b"image"
    assert index.uploads == [result.upload]
    assert (result.upload.installation_id, result.upload.uri) == (INSTALLATION, key)
    np.testing.assert_array_equal(result.upload.embedding, EMBEDDING)


async def test_predict_rejects_undecodable_image_without_storing(
    service: PredictionService, model: FakeModel, index: FakeIndex, storage: FakeStorage
) -> None:
    model.decodable = False
    with pytest.raises(InvalidImageError):
        await service.predict(INSTALLATION, b"image", ".jpg")
    assert storage.puts == []
    assert index.uploads == []
