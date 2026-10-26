from dataclasses import dataclass
from http import HTTPStatus
from typing import Protocol
from unittest.mock import AsyncMock, call

import httpx
import pytest
from pytest_mock import MockerFixture

from collector.request import RetriesConfig, with_retries


# ========
# fixtures
# ========
@dataclass(frozen=True)
class StubClient:
    cfg: RetriesConfig

    def config(self) -> RetriesConfig:
        return self.cfg


class RetriesConfigFactory(Protocol):
    def __call__(
        self, max_attempts: int = ..., retry_interval: float = ..., retryable_codes: set[HTTPStatus] | None = ...
    ) -> RetriesConfig: ...


class HTTPErrorFactory(Protocol):
    def __call__(self, code: HTTPStatus = ..., method: str = ..., endpoint: str = ...) -> httpx.HTTPStatusError: ...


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


@pytest.fixture(autouse=True)
def sleeper(mocker: MockerFixture) -> AsyncMock:
    return mocker.patch("asyncio.sleep", new_callable=AsyncMock)


# ==============
# `with_retries`
# ==============
@pytest.mark.parametrize(
    ("code"),
    [
        (HTTPStatus.INTERNAL_SERVER_ERROR),
        (HTTPStatus.NOT_FOUND),
    ],
    ids=["retry", "non_retry"],
)
async def test_with_retries_only_retries_retryable_codes(
    code: HTTPStatus,
    mocker: MockerFixture,
    http_error: HTTPErrorFactory,
    retries_config: RetriesConfigFactory,
) -> None:
    cfg = retries_config()
    should_retry = code in cfg.retryable_codes

    func = mocker.AsyncMock(side_effect=http_error(code))
    with pytest.raises(httpx.HTTPStatusError):
        await with_retries(func)(StubClient(cfg))

    attempts = cfg.max_attempts if should_retry else 1
    assert func.call_count == attempts


async def test_with_retries_follows_backoff_schedule(
    mocker: MockerFixture,
    sleeper: AsyncMock,
    http_error: HTTPErrorFactory,
    retries_config: RetriesConfigFactory,
) -> None:
    cfg = retries_config(retry_interval=1.0, max_attempts=5)

    func = mocker.AsyncMock(side_effect=http_error())
    with pytest.raises(httpx.HTTPStatusError):
        await with_retries(func)(StubClient(cfg))

    assert sleeper.await_count == 4
    assert sleeper.await_args_list == [call(1.0), call(2.0), call(4.0), call(8.0)]


@pytest.mark.parametrize(
    ("success"),
    [1, 2, 3],
    ids=["first", "second", "third"],
)
async def test_with_retries_success_after_nth_try(
    success: int,
    mocker: MockerFixture,
    http_error: HTTPErrorFactory,
    retries_config: RetriesConfigFactory,
) -> None:
    cfg = retries_config()
    side_effect: list[httpx.HTTPStatusError | str] = [http_error()] * (cfg.max_attempts - 1)
    side_effect.insert(success - 1, "ok")

    func = mocker.AsyncMock(side_effect=side_effect)
    response = await with_retries(func)(StubClient(cfg))

    assert response == "ok"
    assert func.call_count == success
