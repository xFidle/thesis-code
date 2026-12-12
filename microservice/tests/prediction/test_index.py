import uuid
from datetime import UTC, datetime

import numpy as np
import numpy.typing as npt
import pytest
from sqlalchemy import select
from sqlalchemy.exc import NoResultFound
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from microservice.database import ImageEmbedding, Installation, Source
from microservice.prediction import PostgresImageIndex


def unit(*xs: float) -> npt.NDArray[np.float32]:
    v = np.zeros(512, dtype=np.float32)
    v[: len(xs)] = xs
    return v / np.linalg.norm(v)


@pytest.fixture
def index(sessions: async_sessionmaker[AsyncSession]) -> PostgresImageIndex:
    return PostgresImageIndex(sessions)


@pytest.fixture
async def installation(session: AsyncSession) -> Installation:
    installation = Installation(id=uuid.uuid4(), created_at=datetime.now(UTC))
    session.add(installation)
    await session.commit()
    return installation


@pytest.fixture
async def labelled(session: AsyncSession) -> None:
    session.add_all(
        ImageEmbedding(label=label, source=Source.REAL, uri=uri, embedding=emb)
        for label, uri, emb in [
            ("a", "a1", unit(1, 0.1)),
            ("a", "a2", unit(0, 1)),
            ("b", "b1", unit(1, 1)),
            (None, "unlabelled", unit(1, 0)),
        ]
    )
    await session.commit()


@pytest.mark.parametrize("k", [1, 2, 5])
@pytest.mark.usefixtures("labelled")
async def test_nearest_ranks_labels_by_best_matching_image(index: PostgresImageIndex, k: int) -> None:
    predictions = await index.nearest(unit(1, 0), k)
    assert [p.label for p in predictions] == ["a", "b"][:k]
    assert predictions[0].similarity == pytest.approx(0.995, abs=1e-3)


async def test_add_upload_stores_unlabelled_embedding_of_installation(
    index: PostgresImageIndex, installation: Installation, session: AsyncSession
) -> None:
    await index.add_upload(installation.id, "uploads/x.jpg", unit(1, 0))
    row = await session.scalar(select(ImageEmbedding).where(ImageEmbedding.uri == "uploads/x.jpg"))
    assert row is not None
    assert (row.installation_id, row.label, row.source) == (installation.id, None, Source.UPLOADED)


async def test_set_label_labels_upload(index: PostgresImageIndex, installation: Installation) -> None:
    upload = await index.add_upload(installation.id, "uploads/x.jpg", unit(1, 0))
    labelled = await index.set_label(upload.id, "4483")
    assert (labelled.id, labelled.label) == (upload.id, "4483")


async def test_set_label_refuses_to_relabel(index: PostgresImageIndex, installation: Installation) -> None:
    upload = await index.add_upload(installation.id, "uploads/x.jpg", unit(1, 0))
    await index.set_label(upload.id, "4483")
    with pytest.raises(NoResultFound):
        await index.set_label(upload.id, "4501")
