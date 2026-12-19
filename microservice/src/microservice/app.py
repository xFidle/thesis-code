from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine

from microservice.auth import JWTAuthService
from microservice.auth import router as auth_router
from microservice.bricklink import BricklinkClient
from microservice.bricklink import router as bricklink_router
from microservice.cache import PydanticCache, cache_from_settings
from microservice.database import check_db, init_db
from microservice.limiter import limiter
from microservice.prediction import (
    Calibration,
    EmbeddingModel,
    PostgresImageIndex,
    PredictionService,
    TransformationConfig,
)
from microservice.prediction import router as prediction_router
from microservice.settings import Settings
from microservice.storage import Storage, storage_from_settings


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    settings = Settings()
    model = await asyncio.to_thread(EmbeddingModel.load, settings.model.uri, TransformationConfig())
    engine = create_async_engine(settings.database.url)
    await init_db(engine)

    async with AsyncExitStack() as stack:
        storage = await stack.enter_async_context(storage_from_settings(settings.storage))

        cache: PydanticCache | None = None
        bricklink: BricklinkClient | None = None
        if settings.bricklink.enabled:
            cache = await stack.enter_async_context(cache_from_settings(settings.cache))
            bricklink = await stack.enter_async_context(BricklinkClient.from_settings(settings.bricklink, cache))

        sessions = async_sessionmaker(engine, expire_on_commit=False)
        index = PostgresImageIndex(sessions, await Calibration.load(sessions))

        app.state.engine = engine
        app.state.storage = storage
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
    storage: Literal["ok", "degraded"]
    cache: Literal["ok", "degraded", "disabled"]
    bricklink: Literal["ok", "degraded", "disabled"]


def create_app() -> FastAPI:
    app = FastAPI(title="microservice", lifespan=lifespan)

    @app.get("/health")
    async def health() -> HealthStatus:
        engine: AsyncEngine = app.state.engine
        model: EmbeddingModel = app.state.model
        storage: Storage = app.state.storage
        cache: PydanticCache | None = app.state.cache
        bricklink: BricklinkClient | None = app.state.bricklink

        is_model_healthy, is_postgres_healthy, is_storage_healthy = await asyncio.gather(
            asyncio.to_thread(model.check),
            check_db(engine),
            storage.check(),
        )
        is_cache_healthy = True
        is_bricklink_healthy = True

        if cache is not None:
            is_cache_healthy = await cache.check()
        if bricklink is not None:
            is_bricklink_healthy = await bricklink.check()

        return HealthStatus(
            model="ok" if is_model_healthy else "degraded",
            database="ok" if is_postgres_healthy else "degraded",
            storage="ok" if is_storage_healthy else "degraded",
            cache="disabled" if cache is None else ("ok" if is_cache_healthy else "degraded"),
            bricklink="disabled" if bricklink is None else ("ok" if is_bricklink_healthy else "degraded"),
        )

    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)  # pyright: ignore[reportArgumentType]
    app.include_router(auth_router)
    app.include_router(prediction_router)
    app.include_router(bricklink_router)
    return app


app = create_app()
