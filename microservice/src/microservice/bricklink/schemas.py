from __future__ import annotations

from decimal import Decimal
from typing import Self
from urllib.parse import urlparse

from pydantic import BaseModel

from microservice.bricklink.client import SetDetails, SetInfo
from microservice.bricklink.models import Entry, PriceGuide, catalog_url, image_url


def _image_path(url: str) -> str:
    return urlparse(url).path.removeprefix("/")


class PriceResponse(BaseModel):
    currency_code: str
    avg: Decimal
    min: Decimal
    max: Decimal
    quantity: int

    @classmethod
    def from_guide(cls, guide: PriceGuide) -> Self | None:
        if guide.total_quantity == 0:
            return None
        return cls(
            currency_code=guide.currency_code,
            avg=guide.avg_price,
            min=guide.min_price,
            max=guide.max_price,
            quantity=guide.total_quantity,
        )


class MinifigResponse(BaseModel):
    no: str
    name: str
    quantity: int
    url: str
    minifig_image_path: str

    @classmethod
    def from_entry(cls, entry: Entry) -> Self:
        return cls(
            no=entry.item.no,
            name=entry.item.name,
            quantity=entry.quantity,
            url=catalog_url(entry.item.type, entry.item.no),
            minifig_image_path=_image_path(image_url(entry.item.type, entry.item.no)),
        )


class PricesResponse(BaseModel):
    stock: PriceResponse | None
    sold: PriceResponse | None


class SetResponse(BaseModel):
    no: str
    name: str
    url: str
    year_released: int
    box_image_path: str
    price: PriceResponse | None

    @classmethod
    def from_info(cls, info: SetInfo) -> Self:
        return cls(
            no=info.set.no,
            name=info.set.name,
            url=catalog_url("SET", info.set.no),
            box_image_path=_image_path(info.box.image_url or image_url("ORIGINAL_BOX", info.set.no)),
            year_released=info.set.year_released,
            price=PriceResponse.from_guide(info.sold),
        )


class SetDetailedResponse(BaseModel):
    no: str
    name: str
    url: str
    parts: int
    year_released: int
    box_image_path: str
    set_image_path: str
    price: PricesResponse
    minifigs: list[MinifigResponse]

    @classmethod
    def from_details(cls, details: SetDetails) -> Self:
        return cls(
            no=details.set.no,
            name=details.set.name,
            url=catalog_url("SET", details.set.no),
            parts=sum(e.quantity for e in details.subsets.parts),
            year_released=details.set.year_released,
            box_image_path=_image_path(details.box.image_url or image_url("ORIGINAL_BOX", details.set.no)),
            set_image_path=_image_path(details.set.image_url or image_url("SET", details.set.no)),
            price=PricesResponse(
                stock=PriceResponse.from_guide(details.stock),
                sold=PriceResponse.from_guide(details.sold),
            ),
            minifigs=[MinifigResponse.from_entry(e) for e in details.subsets.minifgures],
        )
