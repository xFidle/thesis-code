from collections.abc import AsyncGenerator, Iterator

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from testcontainers.community.postgres import PostgresContainer

from microservice.db import init_db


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
