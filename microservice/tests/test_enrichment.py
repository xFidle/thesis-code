from typing import Any

import httpx2 as httpx
import pytest

from microservice.bricklink import BricklinkClient, SetInfo
from microservice.bricklink.models import Item, PriceGuide
from microservice.prediction import PredictionService
from tests.helpers import FakeModel, FakeStorage

BASE_URL = "https://api.bricklink.test/api/store/v1"


def item(no: str) -> dict[str, Any]:
    return {"no": no, "name": f"Set {no}", "type": "SET", "category_id": 473}


def price_guide(no: str) -> dict[str, Any]:
    return {
        "item": {"no": no, "type": "SET"},
        "new_or_used": "U",
        "currency_code": "USD",
        "min_price": "10.0000",
        "max_price": "30.0000",
        "avg_price": "20.0000",
        "qty_avg_price": "19.5000",
        "unit_quantity": 12,
        "total_quantity": 14,
    }


# serves the item and price guide of every set in `sets`; `failing` maps a request path to an error status
def bricklink(sets: list[str], failing: dict[str, int] | None = None) -> BricklinkClient:
    def handle(request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/api/store/v1")
        if failing and path in failing:
            code = failing[path]
            return httpx.Response(code, json={"meta": {"code": code, "message": "ERROR", "description": ""}, "data": {}})
        _, _, _, no, *rest = path.split("/")
        if no not in sets:
            meta = {"code": 404, "message": "RESOURCE_NOT_FOUND", "description": ""}
            return httpx.Response(404, json={"meta": meta, "data": {}})
        data = price_guide(no) if rest == ["price"] else item(no)
        return httpx.Response(200, json={"meta": {"code": 200, "message": "OK", "description": "OK"}, "data": data})

    return BricklinkClient(httpx.AsyncClient(base_url=BASE_URL, transport=httpx.MockTransport(handle)))


def service(bricklink: BricklinkClient | None) -> PredictionService:
    return PredictionService(FakeModel(None), FakeStorage(), sessions=None, bricklink=bricklink)  # pyright: ignore[reportArgumentType]


def set_info(no: str) -> SetInfo:
    return SetInfo(item=Item.model_validate(item(no)), price=PriceGuide.model_validate(price_guide(no)))


async def test_enrich_maps_labels_to_bricklink_sets_in_order() -> None:
    infos = await service(bricklink(["4501-1", "4483-1"])).enrich(["4501_2", "4483"])

    assert infos == [set_info("4501-1"), set_info("4483-1")]


@pytest.mark.parametrize("failing_path", ["/items/SET/4501-1", "/items/SET/4501-1/price"])
async def test_enrich_gives_none_unless_both_lookups_succeed(failing_path: str) -> None:
    infos = await service(bricklink(["4501-1", "4483-1"], {failing_path: 500})).enrich(["4501_0", "4483"])

    assert infos == [None, set_info("4483-1")]


async def test_enrich_gives_none_for_set_unknown_to_bricklink() -> None:
    assert await service(bricklink([])).enrich(["4483"]) == [None]


async def test_enrich_gives_none_without_bricklink_client() -> None:
    assert await service(None).enrich(["4501_2", "4483"]) == [None, None]
