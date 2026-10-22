from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, Field, HttpUrl

from collector.phash import PHash


class Source(StrEnum):
    FLICKR = "flickr"
    EBAY = "ebay"
    GOOGLE = "google"
    BING = "bing"

    @property
    def label(self) -> str:
        return {
            Source.FLICKR: "Flickr",
            Source.EBAY: "eBay",
            Source.GOOGLE: "Google Images",
            Source.BING: "Bing",
        }[self]


class Decision(StrEnum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"


class Photo(BaseModel, frozen=True):
    set_id: str
    source: Source
    thumbnail_url: HttpUrl
    photo_url: HttpUrl
    phash: PHash
    decision: Decision | None = Field(default=None)
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    fetched_at: datetime = Field(default_factory=lambda: datetime.now(tz=UTC))


class Fetcher(ABC):
    @abstractmethod
    async def fetch(self, set_id: str, already_fetched: list[Photo], n: int) -> list[Photo]: ...
