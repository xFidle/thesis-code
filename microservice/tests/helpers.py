from collections.abc import Sequence
from datetime import timedelta
from uuid import uuid4

import numpy as np
import numpy.typing as npt
from pydantic import SecretStr

from microservice.auth import TokenIssuer
from microservice.prediction.model import InvalidImageError
from microservice.storage import Storage

ISSUER = TokenIssuer(SecretStr("s" * 64), "HS256", access_ttl=timedelta(minutes=15), refresh_ttl=timedelta(days=30))


def unit(*xs: float) -> npt.NDArray[np.float32]:
    v = np.zeros(512, dtype=np.float32)
    v[: len(xs)] = xs
    return v / np.linalg.norm(v)


class FakeModel:
    def __init__(self, embedding: npt.NDArray[np.float32] | None) -> None:
        self.embedding = embedding

    def embed(self, images: Sequence[bytes]) -> npt.NDArray[np.float32]:
        if self.embedding is None:
            raise InvalidImageError(0)
        return np.stack([self.embedding] * len(images))


class FakeStorage(Storage):
    def __init__(self) -> None:
        self.puts: list[tuple[str, bytes]] = []

    async def put(self, data: bytes, ext: str) -> str:
        key = f"uploads/{uuid4().hex}{ext}"
        self.puts.append((key, data))
        return key
