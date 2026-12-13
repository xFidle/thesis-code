from __future__ import annotations

from collections.abc import Awaitable
from decimal import Decimal
from http import HTTPStatus
from typing import Annotated, Any, Self

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from microservice.auth import CurrentInstallationDep
from microservice.bricklink.client import BricklinkClient, BricklinkError, SetDetails, SetInfo
from microservice.bricklink.models import Entry, PriceGuide, catalog_url, image_url
from microservice.limiter import rate_limit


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
    minifig_image_url: str

    @classmethod
    def from_entry(cls, entry: Entry) -> Self:
        return cls(
            no=entry.item.no,
            name=entry.item.name,
            quantity=entry.quantity,
            url=catalog_url(entry.item.type, entry.item.no),
            minifig_image_url=image_url(entry.item.type, entry.item.no),
        )


class PricesResponse(BaseModel):
    stock: PriceResponse | None
    sold: PriceResponse | None


class SetBase(BaseModel):
    no: str
    name: str
    url: str
    box_image_url: str
    year_released: int

    @classmethod
    def _from_info(cls, info: SetInfo, **extra: Any) -> Self:
        return cls(
            no=info.set.no,
            name=info.set.name,
            url=catalog_url("SET", info.set.no),
            box_image_url=info.instruction.image_url or image_url("INSTRUCTION", info.set.no),
            year_released=info.set.year_released,
            **extra,
        )


class SetResponse(SetBase):
    price: PriceResponse | None

    @classmethod
    def from_info(cls, info: SetInfo) -> Self:
        return cls._from_info(info, price=PriceResponse.from_guide(info.sold))


class SetDetailedResponse(SetBase):
    parts: int
    set_image_url: str
    price: PricesResponse
    minifigs: list[MinifigResponse]

    @classmethod
    def from_details(cls, details: SetDetails) -> Self:
        return cls._from_info(
            details,
            parts=sum(e.quantity for e in details.subsets.parts),
            set_image_url=details.set.image_url or image_url("SET", details.set.no),
            price=PricesResponse(
                stock=PriceResponse.from_guide(details.stock),
                sold=PriceResponse.from_guide(details.sold),
            ),
            minifigs=[MinifigResponse.from_entry(e) for e in details.subsets.minifgures],
        )


def get_bricklink_client(request: Request) -> BricklinkClient:
    client: BricklinkClient | None = request.app.state.bricklink
    if client is None:
        raise HTTPException(HTTPStatus.SERVICE_UNAVAILABLE, "BrickLink integration is disabled")
    return client


type BricklinkClientDep = Annotated[BricklinkClient, Depends(get_bricklink_client)]


async def _fetch[T](call: Awaitable[T]) -> T:
    try:
        return await call
    except BricklinkError as e:
        if e.code == HTTPStatus.NOT_FOUND:
            raise HTTPException(HTTPStatus.NOT_FOUND, "Set not found") from e
        raise HTTPException(HTTPStatus.BAD_GATEWAY, "BrickLink request failed") from e
    except httpx.HTTPError as e:
        raise HTTPException(HTTPStatus.BAD_GATEWAY, "BrickLink is unreachable") from e


router = APIRouter(prefix="/bricklink", tags=["bricklink"])


@router.get("/set")
@rate_limit("10/minute")
async def lego_set(request: Request, no: str, _: CurrentInstallationDep, client: BricklinkClientDep) -> SetResponse:
    return SetResponse.from_info(await _fetch(client.get_info(no)))


@router.get("/set/detailed")
@rate_limit("10/minute")
async def lego_set_detailed(
    request: Request, no: str, _: CurrentInstallationDep, client: BricklinkClientDep
) -> SetDetailedResponse:
    return SetDetailedResponse.from_details(await _fetch(client.get_details(no)))
