from __future__ import annotations

from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, RootModel


class BricklinkModel(BaseModel):
    model_config = ConfigDict(extra="ignore")


class Meta(BricklinkModel):
    code: int
    message: str
    description: str


class Envelope(BricklinkModel):
    meta: Meta
    data: dict[str, Any] | list[Any]


class Item(BricklinkModel):
    no: str
    name: str
    type: str
    year_released: int
    image_url: str | None = None
    thumbnail_url: str | None = None
    description: str | None = None


class EntryItem(BricklinkModel):
    no: str
    name: str
    type: str


class Entry(BricklinkModel):
    item: EntryItem
    quantity: int
    extra_quantity: int
    is_alternate: bool
    is_counterpart: bool


class Subsets(BricklinkModel):
    entries: list[Entry]


class SubsetsList(RootModel[list[Subsets]]):
    @property
    def entries(self) -> list[Entry]:
        return [e for s in self.root for e in s.entries]

    @property
    def minifgures(self) -> list[Entry]:
        return [e for e in self.entries if e.item.type == "MINIFIG"]

    @property
    def parts(self) -> list[Entry]:
        return [e for e in self.entries if e.item.type == "PART"]


class ItemRef(BricklinkModel):
    no: str
    type: str


class PriceGuide(BricklinkModel):
    item: ItemRef
    new_or_used: str
    currency_code: str
    min_price: Decimal
    max_price: Decimal
    avg_price: Decimal
    qty_avg_price: Decimal
    unit_quantity: int
    total_quantity: int


def image_url(item_type: str, no: str) -> str:
    mapping = {
        "SET": "SL",
        "MINIFIG": "ML",
        "PART": "PL",
        "ORIGINAL_BOX": "OL",
        "INSTRUCTION": "IL",
    }
    return f"https://img.bricklink.com/{mapping[item_type]}/{no}.jpg"


def catalog_url(item_type: str, no: str) -> str:
    mapping = {
        "SET": "S",
        "MINIFIG": "M",
        "PART": "P",
        "ORIGINAL_BOX": "B",
        "INSTRUCTION": "I",
    }
    return f"https://www.bricklink.com/v2/catalog/catalogitem.page?{mapping[item_type]}={no}"
