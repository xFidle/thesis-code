from collections.abc import AsyncGenerator, Callable
from http import HTTPStatus
from typing import Any, Protocol

import httpx
import pytest
from pydantic import BaseModel, SecretStr
from pytest_httpx import HTTPXMock
from redis.asyncio import Redis

from microservice.bricklink import BricklinkClient, ItemInfo
from microservice.cache import InMemoryCache, RedisCache
from microservice.settings import BricklinkSettings

SETTINGS = BricklinkSettings(
    base_url="https://bricklink.test",
    consumer_key=SecretStr("consumer-key"),
    consumer_secret=SecretStr("consumer-secret"),
    token_value=SecretStr("token-value"),
    token_secret=SecretStr("token-secret"),
)

NO = "3305-1"
SET_URL = f"https://bricklink.test/items/SET/{NO}"
INSTRUCTION_URL = f"https://bricklink.test/items/INSTRUCTION/{NO}"
PRICE_URL = f"https://bricklink.test/items/SET/{NO}/price?guide_type=sold&new_or_used=U&currency_code=USD"


class Serve(Protocol):
    def __call__(self, *, without: str | None = None) -> None: ...


def envelope(code: int, message: str, data: BaseModel | None = None) -> dict[str, Any]:
    meta = {"code": code, "message": message, "description": ""}
    return {"meta": meta, "data": data.model_dump(mode="json") if data else {}}


@pytest.fixture
def info(item_info: Callable[[str], ItemInfo]) -> ItemInfo:
    return item_info(NO)


@pytest.fixture
def serve(httpx_mock: HTTPXMock, info: ItemInfo) -> Serve:
    def register(*, without: str | None = None) -> None:
        for url, data in [(SET_URL, info.set), (INSTRUCTION_URL, info.instruction), (PRICE_URL, info.price)]:
            if url != without:
                httpx_mock.add_response(url=url, json=envelope(HTTPStatus.OK, "OK", data))

    return register


@pytest.fixture
async def bricklink() -> AsyncGenerator[BricklinkClient]:
    async with BricklinkClient.from_settings(SETTINGS, None) as client:
        yield client


async def test_get_info_combines_set_instruction_and_price_guide(
    bricklink: BricklinkClient, serve: Serve, info: ItemInfo
) -> None:
    serve()
    assert await bricklink.get_info(NO) == info


async def test_requests_are_oauth_signed(bricklink: BricklinkClient, serve: Serve, httpx_mock: HTTPXMock) -> None:
    serve()
    await bricklink.get_info(NO)
    assert all('oauth_consumer_key="consumer-key"' in r.headers["Authorization"] for r in httpx_mock.get_requests())


@pytest.mark.parametrize("failing", [SET_URL, INSTRUCTION_URL, PRICE_URL], ids=["set", "instruction", "price"])
async def test_get_info_gives_none_when_any_lookup_fails(
    bricklink: BricklinkClient, serve: Serve, httpx_mock: HTTPXMock, failing: str
) -> None:
    serve(without=failing)
    httpx_mock.add_response(
        url=failing, status_code=HTTPStatus.INTERNAL_SERVER_ERROR, json=envelope(HTTPStatus.INTERNAL_SERVER_ERROR, "ERROR")
    )
    assert await bricklink.get_info(NO) is None


@pytest.mark.parametrize(
    "failure",
    [
        {"status_code": HTTPStatus.NOT_FOUND, "json": envelope(HTTPStatus.NOT_FOUND, "RESOURCE_NOT_FOUND")},
        {"status_code": HTTPStatus.BAD_REQUEST, "json": envelope(HTTPStatus.BAD_REQUEST, "INVALID_URI")},
        {"status_code": HTTPStatus.BAD_GATEWAY, "text": "<html>Bad Gateway</html>"},
    ],
    ids=["http-error", "meta-error", "non-json"],
)
async def test_get_info_gives_none_on_error_response(
    bricklink: BricklinkClient, serve: Serve, httpx_mock: HTTPXMock, failure: dict[str, Any]
) -> None:
    serve(without=INSTRUCTION_URL)
    httpx_mock.add_response(url=INSTRUCTION_URL, **failure)
    assert await bricklink.get_info(NO) is None


async def test_get_info_gives_none_when_bricklink_is_unreachable(bricklink: BricklinkClient, httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_exception(httpx.ConnectError("connection refused"), is_reusable=True)
    assert await bricklink.get_info(NO) is None


async def test_get_info_is_cached_but_failures_are_not(serve: Serve, httpx_mock: HTTPXMock, info: ItemInfo) -> None:
    serve(without=INSTRUCTION_URL)
    httpx_mock.add_response(
        url=INSTRUCTION_URL, status_code=HTTPStatus.BAD_REQUEST, json=envelope(HTTPStatus.BAD_REQUEST, "ERROR")
    )
    httpx_mock.add_response(url=INSTRUCTION_URL, json=envelope(HTTPStatus.OK, "OK", info.instruction))

    async with BricklinkClient.from_settings(SETTINGS, InMemoryCache()) as bricklink:
        assert await bricklink.get_info(NO) is None
        assert await bricklink.get_info(NO) == info
        assert await bricklink.get_info(NO) == info


async def test_unreachable_redis_falls_through_to_bricklink(serve: Serve, info: ItemInfo) -> None:
    serve()
    async with (
        RedisCache(Redis(host="127.0.0.1", port=1, socket_connect_timeout=0.1)) as broken,
        BricklinkClient.from_settings(SETTINGS, broken) as bricklink,
    ):
        assert await bricklink.get_info(NO) == info
