from __future__ import annotations

import asyncio
import functools
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from http import HTTPStatus
from typing import Concatenate, Protocol

import httpx
from pydantic import BaseModel, Field, HttpUrl


class ClientConfig(BaseModel):
    """Config defining how `httpx.AsyncClient` should handle connections."""

    http2: bool
    max_connections: int = Field(gt=0)
    max_keepalive_connections: int = Field(gt=0)
    timeout: float = Field(gt=0.0)


def create_httpx_client(cfg: ClientConfig) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        http2=cfg.http2,
        limits=httpx.Limits(
            max_connections=cfg.max_connections,
            max_keepalive_connections=cfg.max_keepalive_connections,
        ),
        timeout=cfg.timeout,
    )


class RetriesConfig(BaseModel):
    """Config defining what http status codes should be considered as retryable and how to handle retries."""

    max_attempts: int = Field(gt=0, lt=10)
    retry_interval: float = Field(gt=0.0, lt=30.0)
    retryable_codes: set[HTTPStatus]


class HasRetriesConfig(Protocol):
    """Used in `with_retries` to retrieve config used for retries policy."""

    def config(self) -> RetriesConfig: ...


@dataclass(frozen=True)
class NetworkClient:
    """
    Shared network client that holds both `RetriesConfig` and `httpx.AsyncClient`.
    Used across application to perform http requests.
    """

    cfg: RetriesConfig
    client: httpx.AsyncClient

    def config(self) -> RetriesConfig:
        return self.cfg


def with_retries[S: HasRetriesConfig, **P, R](
    func: Callable[Concatenate[S, P], Awaitable[R]],
) -> Callable[Concatenate[S, P], Awaitable[R]]:
    """Applies retries to http requests performed by `NetworkClient`."""

    @functools.wraps(func)
    async def inner(nc: S, *args: P.args, **kwargs: P.kwargs) -> R:
        cfg = nc.config()
        for attempt in range(1, cfg.max_attempts + 1):
            try:
                response = await func(nc, *args, **kwargs)
                return response
            except httpx.HTTPStatusError as error:
                if error.response.status_code not in cfg.retryable_codes or attempt == cfg.max_attempts:
                    raise
            except httpx.TransportError:
                if attempt == cfg.max_attempts:
                    raise

            await asyncio.sleep(cfg.retry_interval * 2 ** (attempt - 1))

        raise httpx.HTTPError("Retries limit exceeded")

    return inner


async def download_image(nc: NetworkClient, url: HttpUrl) -> bytes:
    """ "Downloads image from provided url and returns raw bytes array as response."""
    response = await nc.client.get(str(url))
    response.raise_for_status()
    return response.content
