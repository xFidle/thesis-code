import uuid
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, Field, HttpUrl

from collector.phash import PHash


class Source(StrEnum):
    EBAY = "ebay"


class Photo(BaseModel, frozen=True):
    set_id: str
    source: Source
    thumbnail_url: HttpUrl
    photo_url: HttpUrl
    phash: PHash
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    fetched_at: datetime = Field(default_factory=lambda: datetime.now(tz=UTC))
    downloaded_at: datetime | None = Field(default=None)


class Fetcher(ABC):
    @abstractmethod
    async def fetch(self, set_id: str, already_fetched: list[Photo], n: int) -> list[Photo]: ...
