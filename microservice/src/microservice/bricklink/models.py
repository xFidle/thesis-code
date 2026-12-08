from __future__ import annotations

from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict


class BricklinkModel(BaseModel):
    model_config = ConfigDict(extra="ignore")


class Meta(BricklinkModel):
    code: int
    message: str
    description: str


class Envelope(BricklinkModel):
    meta: Meta
    data: dict[str, Any]


class Item(BricklinkModel):
    no: str
    name: str
    type: str
    category_id: int
    alternate_no: str | None = None
    image_url: str | None = None
    thumbnail_url: str | None = None
    year_released: int | None = None
    description: str | None = None
    language_code: str | None = None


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
