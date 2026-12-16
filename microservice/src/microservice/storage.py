from __future__ import annotations

from abc import ABC, abstractmethod
from types import TracebackType
from typing import Self
from uuid import uuid4

import httpx

from microservice.settings import StorageScheme, StorageSettings


class Storage(ABC):
    @abstractmethod
    async def put(self, data: bytes, ext: str) -> str: ...
    @abstractmethod
    async def aclose(self) -> None: ...
    @abstractmethod
    async def check(self) -> bool: ...

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        await self.aclose()


class HttpStorage(Storage):
    def __init__(self, client: httpx.AsyncClient) -> None:
        self.client = client

    async def put(self, data: bytes, ext: str) -> str:
        key = f"uploads/{uuid4().hex}{ext}"
        response = await self.client.put(f"/{key}", content=data)
        response.raise_for_status()
        return key

    async def aclose(self) -> None:
        await self.client.aclose()

    async def check(self) -> bool:
        try:
            response = await self.client.get("/health")
        except httpx.HTTPError:
            return False
        return response.is_success


def storage_from_settings(s: StorageSettings) -> Storage:
    match s.url_scheme:
        case StorageScheme.HTTP:
            client = httpx.AsyncClient(base_url=s.url)
            return HttpStorage(client)
