from http import HTTPStatus
from typing import Protocol

import httpx

from collector.request import RetriesConfig


class HTTPErrorFactory(Protocol):
    def __call__(self, code: HTTPStatus = ..., method: str = ..., endpoint: str = ...) -> httpx.HTTPStatusError: ...


class RetriesConfigFactory(Protocol):
    def __call__(
        self, max_attempts: int = ..., retry_interval: float = ..., retryable_codes: set[HTTPStatus] | None = ...
    ) -> RetriesConfig: ...
