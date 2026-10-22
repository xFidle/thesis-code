from __future__ import annotations

import asyncio
import functools
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from http import HTTPStatus
from typing import Concatenate

import httpx
from pydantic import Field, HttpUrl
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict, TomlConfigSettingsSource


class ClientConfig(BaseSettings):
    http2: bool
    max_connections: int = Field(gt=0)
    max_keepalive_connections: int = Field(gt=0)
    timeout: float = Field(gt=0.0)
    model_config = SettingsConfigDict(toml_file="config.toml", toml_table_header=("app", "client"))

    @classmethod
    def load_from_toml(cls) -> ClientConfig:
        return ClientConfig()  # pyright: ignore[reportCallIssue]

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (TomlConfigSettingsSource(settings_cls),)


def create_httpx_client(cfg: ClientConfig) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        http2=cfg.http2,
        limits=httpx.Limits(
            max_connections=cfg.max_connections,
            max_keepalive_connections=cfg.max_keepalive_connections,
        ),
        timeout=cfg.timeout,
    )


class RetriesConfig(BaseSettings):
    max_attempts: int = Field(gt=0, lt=10)
    retry_interval: float = Field(gt=0.0, lt=30.0)
    retrybale_codes: set[HTTPStatus]
    model_config = SettingsConfigDict(toml_file="config.toml", toml_table_header=("app", "retries"))

    @classmethod
    def load_from_toml(cls) -> RetriesConfig:
        return RetriesConfig()  # pyright: ignore[reportCallIssue]

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (TomlConfigSettingsSource(settings_cls),)


@dataclass
class NetworkClient:
    cfg: RetriesConfig
    client: httpx.AsyncClient


def with_retries[S: NetworkClient, **P, R](
    func: Callable[Concatenate[NetworkClient, P], Awaitable[R]],
) -> Callable[Concatenate[NetworkClient, P], Awaitable[R]]:
    @functools.wraps(func)
    async def inner(nc: NetworkClient, *args: P.args, **kwargs: P.kwargs) -> R:
        cfg = nc.cfg
        for attempt in range(1, cfg.max_attempts + 1):
            try:
                response = await func(nc, *args, **kwargs)
                return response
            except httpx.HTTPStatusError as error:
                if error.response.status_code not in cfg.retrybale_codes or attempt == cfg.max_attempts:
                    raise
            except httpx.TransportError:
                if attempt == cfg.max_attempts:
                    raise

            await asyncio.sleep(cfg.retry_interval * 2 ** (attempt - 1))

        raise httpx.HTTPError("Retries limit exceeded")

    return inner


async def download_image(nc: NetworkClient, url: HttpUrl) -> bytes:
    response = await nc.client.get(str(url))
    response.raise_for_status()
    return response.content
