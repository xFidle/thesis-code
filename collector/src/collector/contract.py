from __future__ import annotations

import logging
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import ClassVar

from PIL.Image import Image
from pydantic import BaseModel, Field, HttpUrl

from collector.clip import ClipModel, Label
from collector.phash import PHash, is_near_duplicate

logger = logging.getLogger(__name__)


class ExhaustedError(RuntimeError): ...


class Source(StrEnum):
    EBAY = "EBAY"
    YOUTUBE = "YOUTUBE"


class Decision(StrEnum):
    ACCEPTED = "ACCEPTED"
    REJECTED = "REJECTED"
    YOLO = "YOLO"


class DiscardedReason(StrEnum):
    PHASH = "PHASH"
    CLIP = "CLIP"


class CandidatePhoto(BaseModel, frozen=True, arbitrary_types_allowed=True):
    """Fetched photo not yet saved to database. Needs deduplication process to be conducted."""

    set_id: str
    fetch_id: str
    image: Image
    fetcher: str
    source_url: HttpUrl
    photo_url: HttpUrl

    def to_photo(
        self,
        phash: PHash,
        clip_label: Label,
        clip_embedding: list[float],
        discarded: bool = False,
        discarded_reason: DiscardedReason | None = None,
    ) -> Photo:
        return Photo(
            set_id=self.set_id,
            submodel=None,
            fetch_id=self.fetch_id,
            phash=phash,
            clip_label=clip_label,
            clip_embedding=clip_embedding,
            fetcher=self.fetcher,
            source_url=self.source_url,
            photo_url=self.photo_url,
            discarded=discarded,
            discarded_reason=discarded_reason,
        )


@dataclass
class Fetcher(ABC):
    """
    Base class for different fetchers that download images from the web.
    The concrete implementations are `eBay` and `youtube`.
    """

    SOURCE: ClassVar[Source]

    _calls_per_set: int

    @abstractmethod
    async def fetch(self, set_id: str, fetch_id: str, call: int) -> list[CandidatePhoto]:
        """
        Contract every fetcher implements: download batch of images from given source for given set_id.
        Cleaning up photos and selecting representative ones does not belong to its responsibilities
        (this process must be handled manually).
        """
        ...

    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    def calls_per_set(self) -> int:
        return self._calls_per_set

    def is_exhausted(self, calls: int) -> bool:
        """Checks if fetcher was called more times that its limit allows."""
        return calls >= self._calls_per_set


class Fetch(BaseModel, frozen=True):
    """Model describing metadata about fetched photos batch."""

    set_id: str
    fetcher: str
    added: int
    discarded: int

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    fetched_at: datetime = Field(default_factory=lambda: datetime.now(tz=UTC))


class Photo(BaseModel, frozen=True):
    """Fetched photo. Model represents one that will eventually land to database."""

    set_id: str
    fetch_id: str
    phash: PHash
    clip_label: Label
    clip_embedding: list[float]
    fetcher: str
    source_url: HttpUrl
    photo_url: HttpUrl

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    decision: Decision | None = None
    submodel: int | None = None
    discarded: bool = False
    discarded_reason: DiscardedReason | None = None

    @property
    def source(self) -> Source:
        return Source(self.fetcher.split("_")[0])


@dataclass
class FetchTransaction:
    fetch: Fetch
    photos: list[Photo]


def dedup(
    candidates: list[CandidatePhoto], already_fetched: list[Photo], clip: ClipModel
) -> tuple[list[Photo], list[Photo]]:
    """
    Drop images that are already in the dataset. An image is a duplicate if its photo URL is already stored,
    or if its perceptual hash is within the near-duplicate threshold of a stored photo's hash.
    """
    urls = {p.photo_url for p in already_fetched}
    hashes = {p.phash for p in already_fetched}

    results: list[Photo] = []
    discarded: list[Photo] = []
    for candidate in candidates:
        if candidate.photo_url in urls:
            logger.info(f"Skipped {candidate.photo_url} because its URL is already present in fetched examples.")
            continue
        urls.add(candidate.photo_url)

        phash = PHash.from_image(candidate.image)
        pred = clip.forward(candidate.image)

        if is_duplicate := any(is_near_duplicate(phash, k) for k in hashes):
            photo = candidate.to_photo(
                discarded=is_duplicate,
                discarded_reason=DiscardedReason.PHASH,
                phash=phash,
                clip_label=pred.label,
                clip_embedding=pred.embedding,
            )
            logger.info(f"Discarded {candidate.photo_url} because its PHash is already present in fetched examples.")
            discarded.append(photo)
            continue
        hashes.add(phash)

        if not pred.is_assembled_set:
            photo = candidate.to_photo(
                discarded=True,
                discarded_reason=DiscardedReason.CLIP,
                phash=phash,
                clip_label=pred.label,
                clip_embedding=pred.embedding,
            )
            logger.info(
                f"Discarded {candidate.photo_url}: P({Label.ASSEMBLED_SET})="
                f"{pred.probas.get(Label.ASSEMBLED_SET, 0.0):.2f}, most likely {pred.label} ({pred.probas[pred.label]:.2f})"
            )
            discarded.append(photo)
            continue

        photo = candidate.to_photo(
            discarded=False,
            discarded_reason=None,
            phash=phash,
            clip_label=pred.label,
            clip_embedding=pred.embedding,
        )
        results.append(photo)

    return results, discarded
