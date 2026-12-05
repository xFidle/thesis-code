from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from microservice.auth import JWTAuthService, TokenIssuer
from microservice.auth import router as auth_router
from microservice.database import init_db
from microservice.prediction import EmbeddingModel, PredictionService, TransformationConfig
from microservice.prediction import router as prediction_router
from microservice.settings import Settings
from microservice.storage import HttpStorage


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    settings = Settings()
    model = await asyncio.to_thread(EmbeddingModel.load, settings.onnx_model_uri, TransformationConfig())
    engine = create_async_engine(settings.postgres_url)
    await init_db(engine)

    async with httpx.AsyncClient(base_url=settings.storage_url) as client:
        app.state.sessions = async_sessionmaker(engine, expire_on_commit=True)
        app.state.prediction_service = PredictionService(model, HttpStorage(client))
        app.state.auth_service = JWTAuthService(TokenIssuer.from_settings(settings))
        yield
    await engine.dispose()


def create_app() -> FastAPI:
    app = FastAPI(title="microservice", lifespan=lifespan)

    # TODO: add real checks
    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    app.include_router(auth_router)
    app.include_router(prediction_router)
    return app


app = create_app()
