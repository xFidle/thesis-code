import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pytest

from microservice.database import ImageEmbedding, Source
from microservice.prediction import PredictionService
from microservice.prediction.index import Embedding, Prediction
from microservice.prediction.model import InvalidImageError
from microservice.storage import Storage

INSTALLATION = uuid.uuid4()
EMBEDDING = np.array([1.0, 0.0], dtype=np.float32)
PREDICTIONS = [Prediction("4501-1", "4501_2", 0.9), Prediction("4483", "4483", 0.8)]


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

    async def nearest(self, embedding: Embedding, k: int) -> list[Prediction]:
        return self.predictions[:k]

    async def add_upload(self, installation_id: uuid.UUID, uri: str, embedding: Embedding) -> ImageEmbedding:
        upload = ImageEmbedding(
            installation_id=installation_id, label=None, source=Source.UPLOADED, uri=uri, embedding=embedding
        )
        self.uploads.append(upload)
        return upload

    async def set_label(self, id: uuid.UUID, label: str) -> ImageEmbedding:
        raise NotImplementedError


class FakeStorage(Storage):
    def __init__(self) -> None:
        self.puts: list[tuple[str, bytes]] = []

    async def put(self, data: bytes, ext: str) -> str:
        key = f"uploads/{len(self.puts)}{ext}"
        self.puts.append((key, data))
        return key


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
    result = await service.predict(INSTALLATION, b"image", ".jpg", k=5)
    assert result.predictions == PREDICTIONS


async def test_predict_limits_predictions_to_k(service: PredictionService) -> None:
    result = await service.predict(INSTALLATION, b"image", ".jpg", k=1)
    assert result.predictions == PREDICTIONS[:1]


async def test_predict_stores_image_and_indexes_its_embedding(
    service: PredictionService, index: FakeIndex, storage: FakeStorage
) -> None:
    result = await service.predict(INSTALLATION, b"image", ".jpg", k=5)
    ((key, data),) = storage.puts
    assert (key, data) == ("uploads/0.jpg", b"image")
    assert index.uploads == [result.upload]
    assert (result.upload.installation_id, result.upload.uri) == (INSTALLATION, key)
    np.testing.assert_array_equal(result.upload.embedding, EMBEDDING)


async def test_predict_rejects_undecodable_image_without_storing(
    service: PredictionService, model: FakeModel, index: FakeIndex, storage: FakeStorage
) -> None:
    model.decodable = False
    with pytest.raises(InvalidImageError):
        await service.predict(INSTALLATION, b"image", ".jpg", k=5)
    assert storage.puts == []
    assert index.uploads == []
