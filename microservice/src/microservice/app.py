from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from microservice import api
from microservice.db import init_db
from microservice.model import EmbeddingModel, TransformationConfig
from microservice.settings import Settings
from microservice.storage import HttpStorage


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    settings = Settings()
    engine = create_async_engine(settings.postgres_url)
    await init_db(engine)
    async with httpx.AsyncClient(base_url=settings.storage_url) as client:
        app.state.model = await asyncio.to_thread(EmbeddingModel.load, settings.onnx_model_uri, TransformationConfig())
        app.state.sessions = async_sessionmaker(engine, expire_on_commit=False)
        app.state.storage = HttpStorage(client)
        yield
    await engine.dispose()


def create_app() -> FastAPI:
    app = FastAPI(title="microservice", lifespan=lifespan)
    app.include_router(api.router)
    return app


app = create_app()
