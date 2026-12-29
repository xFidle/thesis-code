import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import numpy as np
import pytest

from microservice.database import ImageEmbedding, ImageSource, ImageType
from microservice.prediction import Calibration, PredictionService
from microservice.prediction.index import Embedding, Prediction, UploadBody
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
    calibration: Calibration = field(default_factory=lambda: Calibration(np.array([1.0]), np.array([0.5])))

    async def nearest(self, embeddings: Sequence[Embedding], alpha: float = 0.05) -> list[list[Prediction]]:
        return [self.predictions for _ in embeddings]

    async def upload(self, installation_id: uuid.UUID, entries: list[UploadBody]) -> list[ImageEmbedding]:
        uploads = [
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
        self.uploads.extend(uploads)
        return uploads

    async def set_label(self, installation_id: uuid.UUID, id: uuid.UUID, label: str) -> ImageEmbedding | None:
        for upload in self.uploads:
            if (upload.installation_id, upload.id, upload.label) == (installation_id, id, None):
                upload.label = label
                return upload
        return None


class FakeStorage(Storage):
    def __init__(self) -> None:
        self.puts: list[tuple[str, bytes]] = []
        self.reachable = True

    async def check(self) -> bool:
        return True

    async def aclose(self) -> None:
        pass

    def uri(self, dest: Path) -> str:
        return str(dest)

    async def put(self, dest: Path, data: bytes) -> str:
        if not self.reachable:
            raise httpx.ConnectError("connection refused")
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


async def test_predict_returns_nearest_predictions_per_image(service: PredictionService) -> None:
    results = await service.predict(INSTALLATION, [b"a", b"b"], [".jpg", ".png"])
    assert [r.predictions for r in results] == [PREDICTIONS, PREDICTIONS]


async def test_predict_stores_images_and_indexes_their_embeddings(
    service: PredictionService, index: FakeIndex, storage: FakeStorage
) -> None:
    results = await service.predict(INSTALLATION, [b"a", b"b"], [".jpg", ".png"])
    assert [data for _, data in storage.puts] == [b"a", b"b"]
    assert [key.rsplit(".", 1)[1] for key, _ in storage.puts] == ["jpg", "png"]
    assert all(key.startswith("uploads/") for key, _ in storage.puts)
    assert index.uploads == [r.upload for r in results]
    assert [(r.upload.installation_id, r.upload.uri) for r in results] == [(INSTALLATION, key) for key, _ in storage.puts]
    np.testing.assert_array_equal(results[0].upload.embedding, EMBEDDING)


async def test_predict_indexes_image_without_uri_when_storage_fails(
    service: PredictionService, index: FakeIndex, storage: FakeStorage
) -> None:
    storage.reachable = False
    (result,) = await service.predict(INSTALLATION, [b"a"], [".jpg"])
    assert result.upload.uri is None
    assert index.uploads == [result.upload]


async def test_predict_rejects_undecodable_image_without_storing(
    service: PredictionService, model: FakeModel, index: FakeIndex, storage: FakeStorage
) -> None:
    model.decodable = False
    with pytest.raises(InvalidImageError):
        await service.predict(INSTALLATION, [b"image"], [".jpg"])
    assert storage.puts == []
    assert index.uploads == []
