import uuid
from datetime import UTC, datetime

import numpy as np
import numpy.typing as npt
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from microservice.database import ImageEmbedding, ImageSource, ImageType, Installation
from microservice.prediction import Calibration, PostgresImageIndex
from microservice.prediction.index import UploadBody


def unit(*xs: float) -> npt.NDArray[np.float32]:
    v = np.zeros(512, dtype=np.float32)
    v[: len(xs)] = xs
    return v / np.linalg.norm(v)


def gallery(label: str | None, uri: str, embedding: npt.NDArray[np.float32]) -> ImageEmbedding:
    return ImageEmbedding(label=label, source=ImageSource.REAL, type=ImageType.GALLERY, uri=uri, embedding=embedding)


def calibration(uri: str, score: float, label: str = "d") -> ImageEmbedding:
    return ImageEmbedding(
        label=label,
        source=ImageSource.REAL,
        type=ImageType.CALIBRATION,
        uri=uri,
        calibration_score=score,
        embedding=unit(1, 0),
    )


@pytest.fixture
async def index(sessions: async_sessionmaker[AsyncSession], calibrated: None) -> PostgresImageIndex:
    return PostgresImageIndex(sessions, await Calibration.load(sessions))


@pytest.fixture
async def installation(session: AsyncSession) -> Installation:
    installation = Installation(id=uuid.uuid4(), created_at=datetime.now(UTC))
    session.add(installation)
    await session.commit()
    return installation


@pytest.fixture
async def labelled(session: AsyncSession) -> None:
    # Distance ratios to the best match for query unit(1, 0): a = 1, b ≈ 59, c ≈ 202.
    session.add_all(
        [
            gallery("a", "a1", unit(1, 0.1)),
            gallery("a", "a2", unit(0, 1)),
            gallery("b", "b1", unit(1, 1)),
            gallery("c", "c1", unit(0, 0, 1)),
            gallery(None, "unlabelled", unit(1, 0)),
        ]
    )
    await session.commit()


@pytest.fixture
async def calibrated(session: AsyncSession) -> None:
    session.add_all([calibration("cal1", 1.0), calibration("cal2", 100.0), calibration("cal3", 1000.0)])
    await session.commit()


@pytest.mark.parametrize(
    ("alpha", "expected"),
    [(0.75, {"a"}), (0.5, {"a", "b"}), (0.25, {"a", "b", "c"})],
)
@pytest.mark.usefixtures("labelled")
async def test_nearest_returns_labels_within_calibrated_quantile(
    index: PostgresImageIndex, alpha: float, expected: set[str]
) -> None:
    (predictions,) = await index.nearest([unit(1, 0)], alpha)
    assert {p.label for p in predictions} == expected


@pytest.mark.usefixtures("labelled")
async def test_nearest_scores_label_by_its_best_matching_image(index: PostgresImageIndex) -> None:
    ((prediction,),) = await index.nearest([unit(1, 0)], 0.75)
    assert (prediction.set_no, prediction.label, prediction.uri) == ("a-1", "a", "a1")
    assert prediction.similarity == pytest.approx(0.995, abs=1e-3)


@pytest.mark.usefixtures("labelled")
async def test_nearest_ranks_each_query_independently(index: PostgresImageIndex) -> None:
    first, second = await index.nearest([unit(1, 0), unit(0, 0.1, 1)], 0.75)
    assert [p.label for p in first] == ["a"]
    assert [p.label for p in second] == ["c"]


async def test_nearest_returns_nothing_without_gallery(index: PostgresImageIndex) -> None:
    assert await index.nearest([unit(1, 0)], 0.5) == [[]]


async def test_calibration_requires_calibration_images(sessions: async_sessionmaker[AsyncSession]) -> None:
    with pytest.raises(RuntimeError, match="No calibration images"):
        await Calibration.load(sessions)


async def test_upload_stores_unlabelled_gallery_embedding_of_installation(
    index: PostgresImageIndex, installation: Installation, session: AsyncSession
) -> None:
    await index.upload(installation.id, [UploadBody("uploads/x.jpg", unit(1, 0))])
    row = await session.scalar(select(ImageEmbedding).where(ImageEmbedding.uri == "uploads/x.jpg"))
    assert row is not None
    assert (row.installation_id, row.label, row.source, row.type) == (
        installation.id,
        None,
        ImageSource.UPLOADED,
        ImageType.GALLERY,
    )


async def test_set_label_labels_upload(index: PostgresImageIndex, installation: Installation) -> None:
    (upload,) = await index.upload(installation.id, [UploadBody("uploads/x.jpg", unit(1, 0))])
    labelled = await index.set_label(installation.id, upload.id, "4483")
    assert labelled is not None
    assert (labelled.id, labelled.label) == (upload.id, "4483")


async def test_set_label_refuses_to_relabel(index: PostgresImageIndex, installation: Installation) -> None:
    (upload,) = await index.upload(installation.id, [UploadBody("uploads/x.jpg", unit(1, 0))])
    await index.set_label(installation.id, upload.id, "4483")
    assert await index.set_label(installation.id, upload.id, "4501") is None


async def test_set_label_ignores_unknown_image(index: PostgresImageIndex, installation: Installation) -> None:
    assert await index.set_label(installation.id, uuid.uuid4(), "4483") is None


async def test_set_label_ignores_image_of_other_installation(
    index: PostgresImageIndex, installation: Installation, session: AsyncSession
) -> None:
    (upload,) = await index.upload(installation.id, [UploadBody("uploads/x.jpg", unit(1, 0))])
    assert await index.set_label(uuid.uuid4(), upload.id, "4483") is None
    assert await session.scalar(select(ImageEmbedding.label).where(ImageEmbedding.id == upload.id)) is None
