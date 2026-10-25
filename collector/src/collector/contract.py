from __future__ import annotations

import logging
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import ClassVar

from pydantic import BaseModel, Field, HttpUrl

from collector.phash import PHash, is_near_duplicate

logger = logging.getLogger(__name__)


class Source(StrEnum):
    EBAY = "EBAY"


class Decision(StrEnum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"


class CandidatePhoto(BaseModel, frozen=True):
    set_id: str
    data: bytes
    source: Source
    source_url: HttpUrl
    photo_url: HttpUrl

    def to_photo(self, phash: PHash, discarded: bool = False) -> Photo:
        return Photo(
            set_id=self.set_id,
            phash=phash,
            source=self.source,
            source_url=self.source_url,
            photo_url=self.photo_url,
            discarded=discarded,
        )


@dataclass
class Fetcher(ABC):
    SOURCE: ClassVar[Source]

    _calls_per_set: int

    @abstractmethod
    async def fetch(self, set_id: str) -> list[CandidatePhoto]: ...

    @property
    @abstractmethod
    def name(self) -> str: ...

    def is_exhausted(self, calls: int) -> bool:
        return calls >= self._calls_per_set


class Photo(BaseModel, frozen=True):
    set_id: str
    phash: PHash
    source: Source
    source_url: HttpUrl
    photo_url: HttpUrl

    decision: Decision | None = Field(default=None)
    discarded: bool = Field(default=False)
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    fetched_at: datetime = Field(default_factory=lambda: datetime.now(tz=UTC))


async def dedup(candidates: list[CandidatePhoto], already_fetched: list[Photo]) -> tuple[list[Photo], list[Photo]]:
    urls = {p.photo_url for p in already_fetched}
    hashes = {p.phash for p in already_fetched}

    results: list[Photo] = []
    discarded: list[Photo] = []
    for candidate in candidates:
        url = candidate.photo_url
        if candidate.photo_url in urls:
            logger.info(f"Skipped {url} because its URL is already present in fetched examples.")
            continue

        phash = PHash.from_image(candidate.data)
        duplicate = any(is_near_duplicate(phash, k) for k in hashes)
        photo = candidate.to_photo(phash, discarded=duplicate)

        if not duplicate:
            results.append(photo)
        else:
            logger.info(f"Discarded {url} because its PHash is already present in fetched examples.")
            discarded.append(photo)
        urls.add(url)
        hashes.add(phash)

    return results, discarded
