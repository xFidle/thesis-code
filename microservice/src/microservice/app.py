from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Literal

import httpx
from fastapi import FastAPI
from pydantic import BaseModel
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine

from microservice.auth import JWTAuthService
from microservice.auth import router as auth_router
from microservice.bricklink import BricklinkClient
from microservice.bricklink import router as bricklink_router
from microservice.cache import InMemoryCache, PydanticCache, cache_from_settings
from microservice.database import check_db, init_db
from microservice.limiter import limiter
from microservice.prediction import EmbeddingModel, PostgresImageIndex, PredictionService, TransformationConfig
from microservice.prediction import router as prediction_router
from microservice.settings import Settings
from microservice.storage import HttpStorage


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    settings = Settings()
    model = await asyncio.to_thread(EmbeddingModel.load, settings.model.uri, TransformationConfig())
    engine = create_async_engine(settings.database.url)
    await init_db(engine)

    async with AsyncExitStack() as stack:
        storage_client = await stack.enter_async_context(httpx.AsyncClient(base_url=settings.storage.url))
        storage = HttpStorage(storage_client)

        cache: PydanticCache = InMemoryCache()
        if settings.cache.enabled:
            cache = await stack.enter_async_context(cache_from_settings(settings.cache))

        bricklink: BricklinkClient | None = None
        if settings.bricklink.enabled:
            bricklink = await stack.enter_async_context(BricklinkClient.from_settings(settings.bricklink, cache))

        sessions = async_sessionmaker(engine, expire_on_commit=False)
        index = PostgresImageIndex(sessions)

        app.state.engine = engine
        app.state.cache = cache
        app.state.bricklink = bricklink
        app.state.model = model
        app.state.image_index = index
        app.state.prediction_service = PredictionService(model, index, storage)
        app.state.auth_service = JWTAuthService.from_settings(settings.auth, sessions)
        app.state.limiter = limiter

        yield
    await engine.dispose()


class HealthStatus(BaseModel):
    model: Literal["ok", "degraded"]
    database: Literal["ok", "degraded"]
    cache: Literal["ok", "degraded", "disabled"]
    bricklink: Literal["ok", "degraded", "disabled"]


def create_app() -> FastAPI:
    app = FastAPI(title="microservice", lifespan=lifespan)

    @app.get("/health")
    async def health() -> HealthStatus:
        engine: AsyncEngine = app.state.engine
        model: EmbeddingModel = app.state.model
        cache: PydanticCache | None = app.state.cache
        bricklink: BricklinkClient | None = app.state.bricklink

        is_model_healthy = await asyncio.to_thread(model.check)
        is_postgres_healthy = await check_db(engine)
        is_cache_healthy = True
        is_bricklink_healthy = True

        if cache is not None:
            is_cache_healthy = await cache.check()
        if bricklink is not None:
            is_bricklink_healthy = await bricklink.check()

        return HealthStatus(
            model="ok" if is_model_healthy else "degraded",
            database="ok" if is_postgres_healthy else "degraded",
            cache="disabled" if cache is None else ("ok" if is_cache_healthy else "degraded"),
            bricklink="disabled" if bricklink is None else ("ok" if is_bricklink_healthy else "degraded"),
        )

    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)  # pyright: ignore[reportArgumentType]
    app.include_router(auth_router)
    app.include_router(prediction_router)
    app.include_router(bricklink_router)
    return app


app = create_app()
