from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine

from microservice.database.schema import Base, ImageEmbedding, ImageSource, ImageType, Installation, RefreshToken


async def init_db(engine: AsyncEngine) -> None:
    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.create_all)


async def check_db(engine: AsyncEngine) -> bool:
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
            return True
    except SQLAlchemyError, OSError:
        return False


__all__ = [
    "ImageEmbedding",
    "ImageSource",
    "ImageType",
    "Installation",
    "RefreshToken",
    "check_db",
    "init_db",
]
