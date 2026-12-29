from __future__ import annotations

from collections.abc import Awaitable
from http import HTTPStatus
from typing import Annotated

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, Response

from microservice.auth import current_installation
from microservice.bricklink.client import BricklinkClient, BricklinkError
from microservice.bricklink.schemas import SetDetailedResponse, SetResponse
from microservice.limiter import rate_limit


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


router = APIRouter(prefix="/bricklink", tags=["bricklink"], dependencies=[Depends(current_installation)])


@router.get("/set/{no}")
@rate_limit("20/minute")
async def lego_set(request: Request, no: str, client: BricklinkClientDep) -> SetResponse:
    return SetResponse.from_info(await _fetch(client.get_info(no)))


@router.get("/set/{no}/detailed")
@rate_limit("20/minute")
async def lego_set_detailed(request: Request, no: str, client: BricklinkClientDep) -> SetDetailedResponse:
    return SetDetailedResponse.from_details(await _fetch(client.get_details(no)))


@router.get("/set/{no}/exists")
@rate_limit("20/minute")
async def lego_set_exists(request: Request, no: str, client: BricklinkClientDep) -> None:
    try:
        _ = await client.get_item("SET", no)
    except BricklinkError as e:
        raise HTTPException(HTTPStatus.NOT_FOUND, e.message)


@router.get("/image")
@rate_limit("20/minute")
async def lego_set_image(request: Request, path: str, client: BricklinkClientDep) -> Response:
    image = await _fetch(client.get_image(path))
    return Response(content=image.png, media_type="image/png")
