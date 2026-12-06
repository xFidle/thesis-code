from datetime import timedelta
from decimal import Decimal
from typing import Any

import httpx2 as httpx
import pytest
from redis.asyncio import Redis

from microservice.bricklink import BricklinkClient, BricklinkError
from microservice.bricklink.client import BricklinkCache
from microservice.cache import InMemoryCache, PydanticCache, RedisCache

BASE_URL = "https://api.bricklink.test/api/store/v1"

# Example resources from the BrickLink API docs (Catalog: Resource Representations).
ITEM: dict[str, Any] = {
    "no": "3305-1",
    "name": "World Team Player",
    "type": "SET",
    "image_url": "http://bltest.ubifun.com/SL/3305-1.jpg",
    "thumbnail_url": "http://bltest.ubifun.com/S/3305-1.gif",
    "weight": "3.92",
    "dim_x": "0.00",
    "dim_y": "0.00",
    "dim_z": "0.00",
    "year_released": 1998,
    "is_obsolete": False,
    "category_id": 473,
}
PRICE_GUIDE: dict[str, Any] = {
    "item": {"no": "7644-1", "type": "SET"},
    "new_or_used": "N",
    "currency_code": "USD",
    "min_price": "96.0440",
    "max_price": "695.9884",
    "avg_price": "162.3401",
    "qty_avg_price": "155.3686",
    "unit_quantity": 298,
    "total_quantity": 359,
    "price_detail": [],
}


def envelope(data: Any, code: int | str = "200", message: str = "OK", description: str = "OK") -> dict[str, Any]:
    return {"meta": {"code": code, "message": message, "description": description}, "data": data}


# answers requests with `responses` in order, repeating the last one
def bricklink(*responses: httpx.Response, cache: PydanticCache | None = None) -> tuple[BricklinkClient, list[httpx.Request]]:
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        response = responses[min(len(requests), len(responses)) - 1]
        return httpx.Response(response.status_code, headers=response.headers, content=response.content)

    http = httpx.AsyncClient(base_url=BASE_URL, transport=httpx.MockTransport(handle))
    ttl = timedelta(days=1)
    return BricklinkClient(http, BricklinkCache(cache, ttl, ttl) if cache is not None else None), requests


async def test_get_set_returns_documented_item() -> None:
    client, requests = bricklink(httpx.Response(200, json=envelope(ITEM)))

    item = await client.get_set("3305-1")

    assert requests[0].url.path == "/api/store/v1/items/SET/3305-1"
    assert (item.no, item.name, item.type, item.year_released, item.category_id) == (
        "3305-1",
        "World Team Player",
        "SET",
        1998,
        473,
    )
    assert item.image_url == "http://bltest.ubifun.com/SL/3305-1.jpg"
    assert item.model_extra is not None and item.model_extra["weight"] == "3.92"


async def test_get_price_guide_returns_decimal_prices() -> None:
    client, _ = bricklink(httpx.Response(200, json=envelope(PRICE_GUIDE)))

    guide = await client.get_price_guide("7644-1")

    assert (guide.item.no, guide.currency_code, guide.unit_quantity, guide.total_quantity) == ("7644-1", "USD", 298, 359)
    assert (guide.min_price, guide.max_price, guide.avg_price, guide.qty_avg_price) == (
        Decimal("96.0440"),
        Decimal("695.9884"),
        Decimal("162.3401"),
        Decimal("155.3686"),
    )


async def test_get_price_guide_asks_for_sold_used_usd() -> None:
    client, requests = bricklink(httpx.Response(200, json=envelope(PRICE_GUIDE)))

    await client.get_price_guide("7644-1")

    assert requests[0].url.path == "/api/store/v1/items/SET/7644-1/price"
    assert dict(requests[0].url.params) == {"guide_type": "sold", "new_or_used": "U", "currency_code": "USD"}


async def test_error_status_raises_with_meta_details() -> None:
    client, _ = bricklink(
        httpx.Response(401, json=envelope({}, code=401, message="BAD_OAUTH_REQUEST", description="SIGNATURE_INVALID"))
    )

    with pytest.raises(BricklinkError) as exc:
        await client.get_set("3305-1")

    assert (exc.value.code, exc.value.message, exc.value.description) == (401, "BAD_OAUTH_REQUEST", "SIGNATURE_INVALID")


@pytest.mark.parametrize(("status", "code"), [(200, "400"), (404, 404), (200, 404)])
async def test_error_meta_code_raises_regardless_of_http_status(status: int, code: int | str) -> None:
    client, _ = bricklink(httpx.Response(status, json=envelope({}, code=code, message="ERROR")))

    with pytest.raises(BricklinkError) as exc:
        await client.get_price_guide("3305-1")

    assert (exc.value.code, exc.value.message) == (int(code), "ERROR")


async def test_non_json_error_falls_back_to_http_status() -> None:
    client, _ = bricklink(httpx.Response(502, text="<html>Bad Gateway</html>"))

    with pytest.raises(BricklinkError) as exc:
        await client.get_set("3305-1")

    assert (exc.value.code, exc.value.message) == (502, "Bad Gateway")


async def test_cached_item_is_served_without_second_request() -> None:
    client, requests = bricklink(httpx.Response(200, json=envelope(ITEM)), cache=InMemoryCache())

    first = await client.get_set("3305-1")
    second = await client.get_set("3305-1")

    assert first == second
    assert len(requests) == 1


async def test_item_and_price_guide_are_cached_independently() -> None:
    client, requests = bricklink(
        httpx.Response(200, json=envelope(ITEM)),
        httpx.Response(200, json=envelope(PRICE_GUIDE)),
        cache=InMemoryCache(),
    )

    item = await client.get_set("7644-1")
    guide = await client.get_price_guide("7644-1")

    assert (await client.get_set("7644-1"), await client.get_price_guide("7644-1")) == (item, guide)
    assert len(requests) == 2


@pytest.mark.parametrize("code", [401, 404, 500])
async def test_errors_are_not_cached(code: int) -> None:
    client, requests = bricklink(
        httpx.Response(code, json=envelope({}, code=code, message="ERROR")),
        httpx.Response(200, json=envelope(ITEM)),
        cache=InMemoryCache(),
    )

    with pytest.raises(BricklinkError):
        await client.get_set("3305-1")
    item = await client.get_set("3305-1")

    assert item.no == "3305-1"
    assert len(requests) == 2


async def test_unreachable_redis_falls_through_to_bricklink() -> None:
    broken = RedisCache(Redis(host="127.0.0.1", port=1, socket_connect_timeout=0.1))
    client, _ = bricklink(httpx.Response(200, json=envelope(ITEM)), cache=broken)

    item = await client.get_set("3305-1")

    assert item.no == "3305-1"
    await broken.aclose()
