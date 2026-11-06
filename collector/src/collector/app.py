from __future__ import annotations

import tomllib
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel
from starlette.staticfiles import StaticFiles

from collector import api
from collector.api import SetsConfig
from collector.clip import ClipConfig, ClipModel
from collector.db import DatabaseConfig, create_database_connection
from collector.ebay import EbayCredentials, EbayFetcher
from collector.ebay.config import EbayConfig
from collector.rebrickable import RebrickableClient, RebrickableCredentials
from collector.request import ClientConfig, NetworkClient, RetriesConfig, create_httpx_client
from collector.youtube.config import YoutubeConfig
from collector.youtube.fetcher import YoutubeFetcher


class AppConfig(BaseModel):
    client: ClientConfig
    retries: RetriesConfig


class CollectorConfig(BaseModel):
    app: AppConfig
    ebay: EbayConfig
    youtube: YoutubeConfig
    clip: ClipConfig

    @classmethod
    def load_from_toml(cls, cfg_file: Path) -> CollectorConfig:
        with open(cfg_file, "rb") as file_handle:
            return CollectorConfig.model_validate(tomllib.load(file_handle))


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    config_file, sets_file = Path("config.toml"), Path("sets.toml")
    collector_cfg = CollectorConfig.load_from_toml(config_file)
    sets_cfg = SetsConfig.load_from_toml(sets_file)
    database_cfg = DatabaseConfig.load_from_env()
    async with (
        create_httpx_client(collector_cfg.app.client) as client,
        create_database_connection(database_cfg) as db,
    ):
        nc = NetworkClient(collector_cfg.app.retries, client)

        rebrickable_creds = RebrickableCredentials.load_from_env()
        rebrickable_client = RebrickableClient(nc, rebrickable_creds)

        ebay_creds = EbayCredentials.load_from_env()
        ebay_fetchers = [
            await EbayFetcher.create(nc, ebay_creds, search_cfg, marketplace_cfg)
            for search_cfg, marketplace_cfg in collector_cfg.ebay.per_marketplace()
        ]

        frames_dir = Path("data") / "frames"
        youtube_fetcher = YoutubeFetcher.create(
            collector_cfg.youtube.search,
            collector_cfg.youtube.download,
            collector_cfg.youtube.sampling,
            frames_dir,
        )

        clip = ClipModel(collector_cfg.clip)

        app.state.network_client = nc
        app.state.nc = nc
        app.state.fetchers = {f.name: f for f in [*ebay_fetchers, youtube_fetcher]}
        app.state.db = db
        app.state.sets = sets_cfg.sets
        app.state.rebrickable_client = rebrickable_client
        app.state.clip = clip
        yield


def create_app() -> FastAPI:
    app = FastAPI(title="collector", lifespan=lifespan)
    app.include_router(api.router)
    app.mount("/data/frames", StaticFiles(directory=Path("data") / "frames"))
    app.mount("/static", StaticFiles(directory=Path("web") / "static"))
    return app


load_dotenv()
app = create_app()
