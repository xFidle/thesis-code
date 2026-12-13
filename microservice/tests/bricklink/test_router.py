from collections.abc import Callable
from decimal import Decimal

import pytest

from microservice.bricklink import SetDetails, SetInfo
from microservice.bricklink.models import Entry, EntryItem, Subsets, SubsetsList
from microservice.bricklink.router import (
    MinifigResponse,
    PriceResponse,
    PricesResponse,
    SetDetailedResponse,
    SetResponse,
)

NO = "3305-1"
SOLD = PriceResponse(currency_code="USD", avg=Decimal(20), min=Decimal(10), max=Decimal(30), quantity=14)


def entry(no: str, type: str, quantity: int) -> Entry:
    item = EntryItem(no=no, name=no, type=type)
    return Entry(item=item, quantity=quantity, extra_quantity=0, is_alternate=False, is_counterpart=False)


@pytest.fixture
def info(set_info: Callable[[str], SetInfo]) -> SetInfo:
    return set_info(NO)


def test_price_maps_guide(info: SetInfo) -> None:
    assert PriceResponse.from_guide(info.sold) == SOLD


def test_price_is_none_without_sales(info: SetInfo) -> None:
    assert PriceResponse.from_guide(info.sold.model_copy(update={"total_quantity": 0})) is None


def test_minifig_links_to_catalog_and_image() -> None:
    assert MinifigResponse.from_entry(entry("cty0001", "MINIFIG", 2)) == MinifigResponse(
        no="cty0001",
        name="cty0001",
        quantity=2,
        url="https://www.bricklink.com/v2/catalog/catalogitem.page?M=cty0001",
        minifig_image_url="https://img.bricklink.com/ItemImage/MN/0/cty0001.png",
    )


def test_set_prefers_instruction_image_as_box(info: SetInfo) -> None:
    instruction = info.instruction.model_copy(update={"image_url": "https://img/instruction.png"})
    info = SetInfo(set=info.set, instruction=instruction, sold=info.sold)
    assert SetResponse.from_info(info).box_image_url == "https://img/instruction.png"


def test_set_falls_back_to_generated_box_image(info: SetInfo) -> None:
    assert SetResponse.from_info(info).box_image_url == f"https://img.bricklink.com/ItemImage/IN/0/{NO}.png"


def test_detailed_set_counts_parts_and_lists_minifigs(info: SetInfo) -> None:
    subsets = SubsetsList(
        [
            Subsets(entries=[entry("3001", "PART", 6), entry("3002", "PART", 4)]),
            Subsets(entries=[entry("cty0001", "MINIFIG", 2)]),
        ]
    )
    stock = info.sold.model_copy(update={"total_quantity": 0})
    details = SetDetails(set=info.set, instruction=info.instruction, sold=info.sold, stock=stock, subsets=subsets)
    response = SetDetailedResponse.from_details(details)
    assert response.parts == 10
    assert response.price == PricesResponse(stock=None, sold=SOLD)
    assert [m.no for m in response.minifigs] == ["cty0001"]


@pytest.mark.parametrize(
    ("image", "expected"),
    [("https://img/set.png", "https://img/set.png"), (None, f"https://img.bricklink.com/ItemImage/SN/0/{NO}.png")],
    ids=["own", "generated"],
)
def test_detailed_set_image(info: SetInfo, image: str | None, expected: str) -> None:
    details = SetDetails(
        set=info.set.model_copy(update={"image_url": image}),
        instruction=info.instruction,
        sold=info.sold,
        stock=info.sold,
        subsets=SubsetsList([]),
    )
    assert SetDetailedResponse.from_details(details).set_image_url == expected
