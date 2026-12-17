from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from types import TracebackType
from typing import Self

import httpx

from microservice.settings import StorageScheme, StorageSettings


class Storage(ABC):
    @abstractmethod
    def uri(self, dest: Path) -> str: ...
    @abstractmethod
    async def put(self, dest: Path, data: bytes) -> str: ...
    @abstractmethod
    async def get(self, src: Path) -> bytes: ...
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
    def __init__(self, client: httpx.AsyncClient, public_path: str) -> None:
        self.client = client
        self.public_path = public_path

    def uri(self, dest: Path) -> str:
        return f"{self.public_path}/{dest.as_posix()}"

    async def put(self, dest: Path, data: bytes) -> str:
        response = await self.client.put(f"/{dest}", content=data)
        response.raise_for_status()
        return self.uri(dest)

    async def get(self, src: Path) -> bytes:
        response = await self.client.get(f"/{src}")
        response.raise_for_status()
        return response.content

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
            return HttpStorage(client, s.public_path)
