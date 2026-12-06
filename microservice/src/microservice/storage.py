from __future__ import annotations

from abc import ABC, abstractmethod
from uuid import uuid4

import httpx2 as httpx


class Storage(ABC):
    @abstractmethod
    async def put(self, data: bytes, ext: str) -> str: ...


class HttpStorage(Storage):
    def __init__(self, client: httpx.AsyncClient) -> None:
        self.client = client

    async def put(self, data: bytes, ext: str) -> str:
        key = f"uploads/{uuid4().hex}{ext}"
        response = await self.client.put(f"/{key}", content=data)
        response.raise_for_status()
        return key
