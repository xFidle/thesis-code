from collections.abc import AsyncGenerator, Iterator

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from testcontainers.community.postgres import PostgresContainer
from testcontainers.community.redis import RedisContainer

from microservice.database import init_db


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        if {"postgres_url", "redis_url"} & set(getattr(item, "fixturenames", ())):
            item.add_marker(pytest.mark.integration)


@pytest.fixture(scope="session")
def postgres_url() -> Iterator[str]:
    with PostgresContainer("pgvector/pgvector:pg18", driver="psycopg") as pg:
        yield pg.get_connection_url()


@pytest.fixture(scope="session")
def redis_url() -> Iterator[str]:
    with RedisContainer("redis:8-alpine") as container:
        yield f"redis://{container.get_container_host_ip()}:{container.get_exposed_port(6379)}/0"


@pytest.fixture
async def sessions(postgres_url: str) -> AsyncGenerator[async_sessionmaker[AsyncSession]]:
    """Session factory bound to one connection whose outer transaction is rolled back after the test."""
    engine = create_async_engine(postgres_url)
    await init_db(engine)
    async with engine.connect() as conn, conn.begin() as tx:
        yield async_sessionmaker(conn, expire_on_commit=False, join_transaction_mode="create_savepoint")
        await tx.rollback()
    await engine.dispose()


@pytest.fixture
async def session(sessions: async_sessionmaker[AsyncSession]) -> AsyncGenerator[AsyncSession]:
    async with sessions() as session:
        yield session
