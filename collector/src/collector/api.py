import asyncio
from collections import defaultdict
from typing import Annotated

import aiosqlite
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from collector import db
from collector.contract import Fetcher, Photo, Source

router = APIRouter()


def get_connection(request: Request) -> aiosqlite.Connection:
    return request.app.state.db


def get_fetcher(request: Request, vendor: Source) -> Fetcher:
    return request.app.state.fetchers[vendor]


type Connection = Annotated[aiosqlite.Connection, Depends(get_connection)]
type VendorFetcher = Annotated[Fetcher, Depends(get_fetcher)]


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/sets/{set_id}/", response_model=list[Photo])
async def get_photos(set_id: str, conn: Connection) -> list[Photo]:
    return await db.photos_for_set(conn, set_id)


_locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)


@router.get("/sets/{set_id}/{vendor}/more", response_model=list[Photo])
async def fetch_more(
    set_id: str,
    vendor: Source,
    conn: Connection,
    fetcher: VendorFetcher,
    n: Annotated[int, Query(gt=0, le=100)] = 20,
) -> list[Photo]:
    lock = _locks[set_id]
    if lock.locked():
        raise HTTPException(status.HTTP_409_CONFLICT, "Fetch already in progress")
    async with lock:
        already_fetched = await db.photos_for_set(conn, set_id)
        new = await fetcher.fetch(set_id, already_fetched, n)
        await db.insert_photos(conn, new)
        return new
