from collections.abc import AsyncGenerator, Callable
from dataclasses import asdict
from decimal import Decimal
from http import HTTPStatus
from typing import Any, Protocol

import httpx
import pytest
from pydantic import BaseModel, SecretStr
from pytest_httpx import HTTPXMock
from pytest_mock import MockerFixture, MockType
from redis.asyncio import Redis

from microservice.bricklink import BricklinkClient, BricklinkError, SetDetails, SetInfo
from microservice.bricklink.models import SubsetsList
from microservice.cache import InMemoryCache, RedisCache
from microservice.settings import BricklinkSettings

SETTINGS = BricklinkSettings(
    api_url="https://bricklink.test",
    image_url="https://img.bricklink.test",
    consumer_key=SecretStr("consumer-key"),
    consumer_secret=SecretStr("consumer-secret"),
    token_value=SecretStr("token-value"),
    token_secret=SecretStr("token-secret"),
)

NO = "3305-1"
SET_URL = f"https://bricklink.test/items/SET/{NO}"
BOX_URL = f"https://bricklink.test/items/ORIGINAL_BOX/{NO}"
SOLD_URL = f"https://bricklink.test/items/SET/{NO}/price?guide_type=sold&new_or_used=U&currency_code=USD"
STOCK_URL = f"https://bricklink.test/items/SET/{NO}/price?guide_type=stock&new_or_used=U&currency_code=USD"
SUBSETS_URL = f"https://bricklink.test/items/SET/{NO}/subsets"
IMAGE_URL = f"https://img.bricklink.test/SL/{NO}.jpg"


class Serve(Protocol):
    def __call__(self, *, without: str | None = None) -> None: ...


def envelope(code: int, message: str, data: BaseModel | None = None) -> dict[str, Any]:
    meta = {"code": code, "message": message, "description": ""}
    return {"meta": meta, "data": data.model_dump(mode="json") if data is not None else {}}


@pytest.fixture
def info(set_info: Callable[[str], SetInfo]) -> SetInfo:
    return set_info(NO)


@pytest.fixture
def details(info: SetInfo) -> SetDetails:
    stock = info.sold.model_copy(update={"min_price": Decimal("15.0000"), "total_quantity": 3})
    subsets = SubsetsList.model_validate(
        [
            {
                "entries": [
                    {
                        "item": {"no": "3001", "name": "Brick 2 x 4", "type": "PART"},
                        "quantity": 6,
                        "extra_quantity": 0,
                        "is_alternate": False,
                        "is_counterpart": False,
                    }
                ]
            },
            {
                "entries": [
                    {
                        "item": {"no": "cty0001", "name": "Police Officer", "type": "MINIFIG"},
                        "quantity": 1,
                        "extra_quantity": 0,
                        "is_alternate": False,
                        "is_counterpart": False,
                    }
                ]
            },
        ]
    )
    return SetDetails(**asdict(info), stock=stock, subsets=subsets)


@pytest.fixture
def serve(httpx_mock: HTTPXMock, info: SetInfo) -> Serve:
    def register(*, without: str | None = None) -> None:
        for url, data in [(SET_URL, info.set), (BOX_URL, info.box), (SOLD_URL, info.sold)]:
            if url != without:
                httpx_mock.add_response(url=url, json=envelope(HTTPStatus.OK, "OK", data))

    return register


@pytest.fixture(autouse=True)
def new_session(mocker: MockerFixture) -> MockType:
    return mocker.patch("microservice.bricklink.client.new_session")


@pytest.fixture
def remove(mocker: MockerFixture) -> MockType:
    def cutout(data: bytes, session: object) -> bytes:
        return b"cutout:" + data

    return mocker.patch("microservice.bricklink.client.remove", side_effect=cutout)


@pytest.fixture
async def bricklink() -> AsyncGenerator[BricklinkClient]:
    async with BricklinkClient.from_settings(SETTINGS, InMemoryCache()) as client:
        yield client


def test_rembg_session_uses_configured_model(new_session: MockType) -> None:
    BricklinkClient.from_settings(SETTINGS.model_copy(update={"rembg_model": "isnet-general-use"}), InMemoryCache())
    new_session.assert_called_once_with("isnet-general-use")


async def test_get_info_combines_set_box_and_price_guide(bricklink: BricklinkClient, serve: Serve, info: SetInfo) -> None:
    serve()
    assert await bricklink.get_info(NO) == info


async def test_get_details_adds_stock_price_and_subsets(
    bricklink: BricklinkClient, serve: Serve, httpx_mock: HTTPXMock, details: SetDetails
) -> None:
    serve()
    httpx_mock.add_response(url=STOCK_URL, json=envelope(HTTPStatus.OK, "OK", details.stock))
    httpx_mock.add_response(url=SUBSETS_URL, json=envelope(HTTPStatus.OK, "OK", details.subsets))
    assert await bricklink.get_details(NO) == details


async def test_requests_are_oauth_signed(bricklink: BricklinkClient, serve: Serve, httpx_mock: HTTPXMock) -> None:
    serve()
    await bricklink.get_info(NO)
    assert all('oauth_consumer_key="consumer-key"' in r.headers["Authorization"] for r in httpx_mock.get_requests())


@pytest.mark.parametrize("failing", [SET_URL, BOX_URL, SOLD_URL], ids=["set", "box", "price"])
async def test_get_info_raises_when_any_lookup_fails(
    bricklink: BricklinkClient, serve: Serve, httpx_mock: HTTPXMock, failing: str
) -> None:
    serve(without=failing)
    httpx_mock.add_response(
        url=failing, status_code=HTTPStatus.INTERNAL_SERVER_ERROR, json=envelope(HTTPStatus.INTERNAL_SERVER_ERROR, "ERROR")
    )
    with pytest.raises(BricklinkError):
        await bricklink.get_info(NO)


@pytest.mark.parametrize(
    ("failure", "code"),
    [
        ({"status_code": HTTPStatus.NOT_FOUND, "json": envelope(HTTPStatus.NOT_FOUND, "RESOURCE_NOT_FOUND")}, 404),
        ({"status_code": HTTPStatus.BAD_REQUEST, "json": envelope(HTTPStatus.BAD_REQUEST, "INVALID_URI")}, 400),
        ({"status_code": HTTPStatus.BAD_GATEWAY, "text": "<html>Bad Gateway</html>"}, 502),
    ],
    ids=["http-error", "meta-error", "non-json"],
)
async def test_get_info_raises_with_code_on_error_response(
    bricklink: BricklinkClient, serve: Serve, httpx_mock: HTTPXMock, failure: dict[str, Any], code: int
) -> None:
    serve(without=BOX_URL)
    httpx_mock.add_response(url=BOX_URL, **failure)
    with pytest.raises(BricklinkError) as e:
        await bricklink.get_info(NO)
    assert e.value.code == code


async def test_get_item_fetches_single_item(bricklink: BricklinkClient, httpx_mock: HTTPXMock, info: SetInfo) -> None:
    httpx_mock.add_response(url=SET_URL, json=envelope(HTTPStatus.OK, "OK", info.set))
    assert await bricklink.get_item("SET", NO) == info.set


async def test_get_item_raises_when_item_is_missing(bricklink: BricklinkClient, httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(
        url=SET_URL, status_code=HTTPStatus.NOT_FOUND, json=envelope(HTTPStatus.NOT_FOUND, "RESOURCE_NOT_FOUND")
    )
    with pytest.raises(BricklinkError) as e:
        await bricklink.get_item("SET", NO)
    assert e.value.code == HTTPStatus.NOT_FOUND


async def test_get_image_removes_background_once(bricklink: BricklinkClient, httpx_mock: HTTPXMock, remove: MockType) -> None:
    httpx_mock.add_response(url=IMAGE_URL, content=b"jpeg")
    assert (await bricklink.get_image(f"SL/{NO}.jpg")).png == b"cutout:jpeg"
    assert (await bricklink.get_image(f"SL/{NO}.jpg")).png == b"cutout:jpeg"
    remove.assert_called_once()
    assert all("Authorization" not in r.headers for r in httpx_mock.get_requests())


async def test_get_image_raises_when_image_is_missing(
    bricklink: BricklinkClient, httpx_mock: HTTPXMock, remove: MockType
) -> None:
    httpx_mock.add_response(url=IMAGE_URL, status_code=HTTPStatus.NOT_FOUND)
    with pytest.raises(httpx.HTTPStatusError):
        await bricklink.get_image(f"SL/{NO}.jpg")
    remove.assert_not_called()


async def test_get_info_raises_when_bricklink_is_unreachable(bricklink: BricklinkClient, httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_exception(httpx.ConnectError("connection refused"), is_reusable=True)
    with pytest.raises(httpx.ConnectError):
        await bricklink.get_info(NO)


async def test_get_info_is_cached_but_failures_are_not(serve: Serve, httpx_mock: HTTPXMock, info: SetInfo) -> None:
    serve(without=BOX_URL)
    httpx_mock.add_response(url=BOX_URL, status_code=HTTPStatus.BAD_REQUEST, json=envelope(HTTPStatus.BAD_REQUEST, "ERROR"))
    httpx_mock.add_response(url=BOX_URL, json=envelope(HTTPStatus.OK, "OK", info.box))

    async with BricklinkClient.from_settings(SETTINGS, InMemoryCache()) as bricklink:
        with pytest.raises(BricklinkError):
            await bricklink.get_info(NO)
        assert await bricklink.get_info(NO) == info
        assert await bricklink.get_info(NO) == info


async def test_get_details_reuses_items_cached_by_get_info(
    bricklink: BricklinkClient, serve: Serve, httpx_mock: HTTPXMock, details: SetDetails
) -> None:
    serve()
    httpx_mock.add_response(url=STOCK_URL, json=envelope(HTTPStatus.OK, "OK", details.stock))
    httpx_mock.add_response(url=SUBSETS_URL, json=envelope(HTTPStatus.OK, "OK", details.subsets))
    await bricklink.get_info(NO)
    assert await bricklink.get_details(NO) == details
    assert len(httpx_mock.get_requests()) == 5


async def test_unreachable_redis_falls_through_to_bricklink(serve: Serve, info: SetInfo) -> None:
    serve()
    async with (
        RedisCache(Redis(host="127.0.0.1", port=1, socket_connect_timeout=0.1)) as broken,
        BricklinkClient.from_settings(SETTINGS, broken) as bricklink,
    ):
        assert await bricklink.get_info(NO) == info
