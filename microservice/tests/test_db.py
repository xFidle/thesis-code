from collections.abc import AsyncGenerator, Iterator

import numpy as np
import numpy.typing as npt
import pytest
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from testcontainers.community.postgres import PostgresContainer

from microservice.db import ImageEmbedding, Source, init_db, nearest_set


@pytest.fixture(scope="session")
def postgres_url() -> Iterator[str]:
    with PostgresContainer("pgvector/pgvector:pg18", driver="psycopg") as pg:
        yield pg.get_connection_url()


@pytest.fixture
async def session(postgres_url: str) -> AsyncGenerator[AsyncSession]:
    engine = create_async_engine(postgres_url)
    await init_db(engine)
    async with engine.connect() as conn, conn.begin() as tx:
        yield AsyncSession(conn, join_transaction_mode="create_savepoint")
        await tx.rollback()
    await engine.dispose()


def _unit(*xs: float) -> npt.NDArray[np.float32]:
    v = np.zeros(512, dtype=np.float32)
    v[: len(xs)] = xs
    return v / np.linalg.norm(v)


@pytest.mark.parametrize("k", [1, 2, 5])
async def test_nearest_set_ranks_labels_by_mean_similarity(session: AsyncSession, k: int) -> None:
    session.add_all(
        ImageEmbedding(label=label, source=Source.REAL, uri=uri, embedding=emb)
        for label, uri, emb in [
            ("a", "a1", _unit(1, 0.1)),
            ("a", "a2", _unit(0, 1)),
            ("b", "b1", _unit(1, 1)),
            (None, "unlabelled", _unit(1, 0)),  # exact match, must be ignored
        ]
    )
    await session.flush()
    matches = await nearest_set(session, _unit(1, 0), k=k)
    labels, _, _ = zip(*matches, strict=True)
    assert labels == ("b", "a")[:k]
