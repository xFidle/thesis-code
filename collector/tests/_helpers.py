from http import HTTPStatus

import cv2
import httpx
import numpy as np

from collector.request import RetriesConfig


def retries_config(
    max_attempts: int = 3, retry_interval: float = 3.0, retryable_codes: set[HTTPStatus] | None = None
) -> RetriesConfig:
    return RetriesConfig(
        max_attempts=max_attempts,
        retry_interval=retry_interval,
        retryable_codes=retryable_codes or {HTTPStatus.INTERNAL_SERVER_ERROR},
    )


def http_error(
    code: HTTPStatus = HTTPStatus.INTERNAL_SERVER_ERROR,
    method: str = "GET",
    endpoint: str = "https://example.com/api/v1",
) -> httpx.HTTPStatusError:
    request = httpx.Request(method, endpoint)
    response = httpx.Response(code, request=request)
    return httpx.HTTPStatusError(str(code), request=request, response=response)


def image(seed: int = 67, size: int = 100, format: str = "PNG") -> bytes:
    w, h = size, size
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)
    arr = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    _, encoded = cv2.imencode(f".{format.lower()}", arr)
    return encoded.tobytes()
