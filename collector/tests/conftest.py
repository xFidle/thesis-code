from http import HTTPStatus

import httpx
import pytest

from collector.request import ClientConfig, RetriesConfig, create_httpx_client
from tests._types import HTTPErrorFactory, RetriesConfigFactory


@pytest.fixture
def retries_config() -> RetriesConfigFactory:
    default_retryable_codes: set[HTTPStatus] = {HTTPStatus.INTERNAL_SERVER_ERROR}

    def _make(
        max_attempts: int = 3, retry_interval: float = 3.0, retryable_codes: set[HTTPStatus] | None = None
    ) -> RetriesConfig:
        return RetriesConfig(
            max_attempts=max_attempts,
            retry_interval=retry_interval,
            retryable_codes=retryable_codes or default_retryable_codes,
        )

    return _make


@pytest.fixture
def http_error() -> HTTPErrorFactory:

    def _make(
        code: HTTPStatus = HTTPStatus.INTERNAL_SERVER_ERROR,
        method: str = "GET",
        endpoint: str = "https://example.com/api/v1",
    ) -> httpx.HTTPStatusError:
        request = httpx.Request(method, endpoint)
        response = httpx.Response(code, request=request)
        return httpx.HTTPStatusError(str(code), request=request, response=response)

    return _make


@pytest.fixture
def httpx_client() -> httpx.AsyncClient:
    cfg = ClientConfig(
        http2=True,
        max_connections=32,
        max_keepalive_connections=32,
        timeout=10,
    )
    return create_httpx_client(cfg)
