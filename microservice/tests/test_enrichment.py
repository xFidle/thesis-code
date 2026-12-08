from typing import Any

import httpx2 as httpx
import pytest

from microservice.bricklink import BricklinkClient, ItemInfo
from microservice.bricklink.models import Item, PriceGuide
from microservice.prediction import PredictionService
from tests.helpers import FakeModel, FakeStorage

BASE_URL = "https://api.bricklink.test/api/store/v1"


def item(item_type: str, no: str) -> dict[str, Any]:
    return {"no": no, "name": f"{item_type} {no}", "type": item_type, "category_id": 473}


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


# serves the set, original box and price guide of every set in `sets`; `failing` maps a request path to an error status
def bricklink(sets: list[str], failing: dict[str, int] | None = None) -> BricklinkClient:
    def handle(request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/api/store/v1")
        if failing and path in failing:
            code = failing[path]
            return httpx.Response(code, json={"meta": {"code": code, "message": "ERROR", "description": ""}, "data": {}})
        _, _, item_type, no, *rest = path.split("/")
        if no not in sets:
            meta = {"code": 404, "message": "RESOURCE_NOT_FOUND", "description": ""}
            return httpx.Response(404, json={"meta": meta, "data": {}})
        data = price_guide(no) if rest == ["price"] else item(item_type, no)
        return httpx.Response(200, json={"meta": {"code": 200, "message": "OK", "description": "OK"}, "data": data})

    return BricklinkClient(httpx.AsyncClient(base_url=BASE_URL, transport=httpx.MockTransport(handle)))


def service(bricklink: BricklinkClient | None) -> PredictionService:
    return PredictionService(FakeModel(None), FakeStorage(), sessions=None, bricklink=bricklink)  # pyright: ignore[reportArgumentType]


def item_info(no: str) -> ItemInfo:
    return ItemInfo(
        set=Item.model_validate(item("SET", no)),
        box=Item.model_validate(item("ORIGINAL_BOX", no)),
        price=PriceGuide.model_validate(price_guide(no)),
    )


async def test_enrich_maps_labels_to_bricklink_sets_in_order() -> None:
    infos = await service(bricklink(["4501-1", "4483-1"])).enrich(["4501_2", "4483"])

    assert infos == [item_info("4501-1"), item_info("4483-1")]


@pytest.mark.parametrize(
    "failing_path", ["/items/SET/4501-1", "/items/ORIGINAL_BOX/4501-1", "/items/SET/4501-1/price"]
)
async def test_enrich_gives_none_unless_all_lookups_succeed(failing_path: str) -> None:
    infos = await service(bricklink(["4501-1", "4483-1"], {failing_path: 500})).enrich(["4501_0", "4483"])

    assert infos == [None, item_info("4483-1")]


async def test_enrich_gives_none_for_set_unknown_to_bricklink() -> None:
    assert await service(bricklink([])).enrich(["4483"]) == [None]


async def test_enrich_gives_none_without_bricklink_client() -> None:
    assert await service(None).enrich(["4501_2", "4483"]) == [None, None]
