from __future__ import annotations

import tomllib
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel

from collector import api
from collector.api import SetsConfig
from collector.db import DatabaseConfig, create_database_connection
from collector.ebay import EbayCredentials, EbayFetcher
from collector.ebay.config import EbayConfig, EbayMarketplace
from collector.rebrickable import RebrickableClient, RebrickableCredentials
from collector.request import ClientConfig, NetworkClient, RetriesConfig, create_httpx_client


class AppConfig(BaseModel):
    client: ClientConfig
    retries: RetriesConfig


class FetcherConfig(BaseModel):
    ebay: EbayConfig


class CollectorConfig(BaseModel):
    app: AppConfig
    fetcher: FetcherConfig

    @classmethod
    def load_from_toml(cls, cfg_file: Path) -> CollectorConfig:
        with open(cfg_file, "rb") as file_handle:
            return CollectorConfig.model_validate(tomllib.load(file_handle))


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    config_file, sets_file = Path("config.toml"), Path("sets.toml")
    cfg = CollectorConfig.load_from_toml(config_file)
    database_cfg = DatabaseConfig.load_from_env()
    async with (
        create_httpx_client(cfg.app.client) as client,
        create_database_connection(database_cfg) as db,
    ):
        sets_cfg = SetsConfig.load_from_toml(sets_file)
        rebrickable_creds = RebrickableCredentials.load_from_env()
        ebay_creds = EbayCredentials.load_from_env()

        nc = NetworkClient(cfg.app.retries, client)
        rebrickable_client = RebrickableClient(nc, rebrickable_creds)
        fetchers = [
            await EbayFetcher.create(nc, ebay_creds, marketplace, cfg.fetcher.ebay.search)
            for marketplace in EbayMarketplace
        ]
        app.state.fetchers = {f.name: f for f in fetchers}
        app.state.db = db
        app.state.sets = sets_cfg.sets
        app.state.rebrickable_client = rebrickable_client
        yield


def create_app() -> FastAPI:
    app = FastAPI(title="collector", lifespan=lifespan)
    app.include_router(api.router)
    return app


load_dotenv()
app = create_app()
