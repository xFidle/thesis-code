from __future__ import annotations

import io

import imagehash
from PIL import Image
from pydantic import RootModel, SerializationInfo, field_validator, model_serializer


class PHash(RootModel[int], frozen=True):
    """
    Represents perceptual hash stored in SQLite database.
    Needs manual conversions as SQLite does not support unsigned integers.
    """

    @field_validator("root")
    @classmethod
    def _from_int64(cls, value: int) -> int:
        return value + (1 << 64) if value < 0 else value

    def _to_int64(self) -> int:
        return self.root - (1 << 64) if self.root >= (1 << 63) else self.root

    @model_serializer
    def serialize(self, info: SerializationInfo) -> int:
        return self._to_int64() if info.context == "db" else self.root

    @classmethod
    def from_image(cls, data: bytes) -> PHash:
        with Image.open(io.BytesIO(data)) as img:
            img = int(str(imagehash.phash(img)), 16)
            return cls(img)


def is_near_duplicate(h: PHash, k: PHash, threshold: int = 12) -> bool:
    """Performs check that decides whether Hamming distance between two perceptual hashes is less or equal than provided threshold."""
    return (h.root ^ k.root).bit_count() <= threshold
