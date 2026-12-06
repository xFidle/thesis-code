import uuid
from datetime import UTC, datetime

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from microservice.database import ImageEmbedding, Installation, Source
from microservice.prediction import PredictionService
from tests.helpers import FakeModel, FakeStorage, unit


@pytest.fixture
def storage() -> FakeStorage:
    return FakeStorage()


@pytest.fixture
def service(sessions: async_sessionmaker[AsyncSession], storage: FakeStorage) -> PredictionService:
    return PredictionService(FakeModel(unit(1, 0)), storage, sessions)  # pyright: ignore[reportArgumentType]


@pytest.fixture
async def labelled(session: AsyncSession) -> None:
    session.add_all(
        ImageEmbedding(label=label, source=Source.REAL, uri=uri, embedding=emb)
        for label, uri, emb in [
            ("a", "a1", unit(1, 0.1)),
            ("a", "a2", unit(0, 1)),  # pulls the mean of "a" below "b", the best match must win
            ("b", "b1", unit(1, 1)),
            (None, "unlabelled", unit(1, 0)),  # exact match, must be ignored
        ]
    )
    await session.commit()


@pytest.mark.parametrize("k", [1, 2, 5])
@pytest.mark.usefixtures("labelled")
async def test_predict_ranks_labels_by_best_matching_image(service: PredictionService, k: int) -> None:
    predictions = await service.predict(unit(1, 0), k)
    assert [p.label for p in predictions] == ["a", "b"][:k]
    assert predictions[0].similarity == pytest.approx(0.995, abs=1e-3)


async def test_embed_returns_single_embedding(service: PredictionService) -> None:
    embedding = await service.embed(b"image")
    assert embedding.shape == (512,)


async def test_save_upload_stores_image_and_unlabelled_embedding(
    session: AsyncSession, service: PredictionService, storage: FakeStorage
) -> None:
    installation = Installation(id=uuid.uuid4(), created_at=datetime.now(UTC))
    session.add(installation)
    await session.commit()

    await service.save_upload(installation.id, b"image", ".jpg", unit(1, 0))

    ((key, data),) = storage.puts
    row = await session.scalar(select(ImageEmbedding).where(ImageEmbedding.uri == key))
    assert data == b"image"
    assert row is not None
    assert (row.installation_id, row.label, row.source) == (installation.id, None, Source.UPLOADED)
