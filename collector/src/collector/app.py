from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from collector import api
from collector.contract import Source
from collector.db import DatabaseConfig, create_database_connection
from collector.ebay import EbayCredentials, EbayFetcher
from collector.ebay.fetcher import EbaySearchConfig
from collector.request import ClientConfig, NetworkClient, RetriesConfig, create_httpx_client


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    client_cfg = ClientConfig.load_from_toml()
    database_cfg = DatabaseConfig.load_from_env()
    async with (
        create_httpx_client(client_cfg) as client,
        create_database_connection(database_cfg) as db,
    ):
        retries_cfg = RetriesConfig.load_from_toml()
        ebay_cfg = EbaySearchConfig.load_from_toml()
        ebay_creds = EbayCredentials.load_from_env()

        nc = NetworkClient(retries_cfg, client)
        app.state.fetchers = {Source.EBAY: await EbayFetcher.create(nc, ebay_creds, ebay_cfg)}
        app.state.db = db
        yield


def create_app() -> FastAPI:
    app = FastAPI(title="collector", lifespan=lifespan)
    app.include_router(api.router, prefix="/api")
    app.mount("/", StaticFiles(directory="web", html=True), name="web")
    return app


app = create_app()
