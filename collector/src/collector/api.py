from __future__ import annotations

import asyncio
from collections import defaultdict
from dataclasses import dataclass
from typing import Annotated, ClassVar

import aiosqlite
from fastapi import APIRouter, Depends, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict, TomlConfigSettingsSource

from collector import db
from collector.contract import Decision, Fetcher, Photo, Source

router = APIRouter()
templates = Jinja2Templates(directory="web")


class SetsConfig(BaseSettings):
    sets: list[str]
    model_config = SettingsConfigDict(toml_file="sets.toml")

    @classmethod
    def load_from_toml(cls) -> SetsConfig:
        return SetsConfig()  # pyright: ignore[reportCallIssue]

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (TomlConfigSettingsSource(settings_cls),)


def get_fetcher(request: Request, vendor: Source) -> Fetcher | None:
    return request.app.state.fetchers.get(vendor)


def get_connection(request: Request) -> aiosqlite.Connection:
    return request.app.state.db


def get_sets(request: Request) -> list[str]:
    return request.app.state.sets


type Sets = Annotated[list[str], Depends(get_sets)]
type Connection = Annotated[aiosqlite.Connection, Depends(get_connection)]
type VendorFetcher = Annotated[Fetcher, Depends(get_fetcher)]


@router.get("/")
async def root(sets: Sets) -> RedirectResponse:
    return RedirectResponse(f"/sets/{sets[0]}")


@router.get("/favicon.ico", include_in_schema=False)
async def favicon() -> FileResponse:
    return FileResponse("web/favicon.ico")


@router.get("/sets")
async def goto_set(set_id: str) -> RedirectResponse:
    return RedirectResponse(f"/sets/{set_id}")


@dataclass(frozen=True)
class TemplateArguments:
    template: ClassVar[str]

    def render(self, request: Request) -> HTMLResponse:
        return templates.TemplateResponse(request, self.template, vars(self))


@dataclass(frozen=True)
class IndexTemplateArguments(TemplateArguments):
    template: ClassVar[str] = "index.html"

    set_id: str
    page: int
    prev: str | None
    next: str | None
    total: int
    photos: list[Photo]
    vendors: list[Source]
    accepted: int


@dataclass(frozen=True)
class PhotosTemplateArguments(TemplateArguments):
    template: ClassVar[str] = "templates/grid.html"

    photos: list[Photo]
    focused: bool = False
    status: str | None = None
    accepted: int | None = None


@router.get("/sets/{set_id}", response_class=HTMLResponse)
async def set_page(request: Request, set_id: str, conn: Connection, sets: Sets) -> HTMLResponse:
    page = sets.index(set_id)
    photos = await db.photos_for_set(conn, set_id)
    return IndexTemplateArguments(
        set_id=set_id,
        prev=sets[page - 1] if page > 0 else None,
        next=sets[page + 1] if page < len(sets) - 1 else None,
        page=page + 1,
        total=len(sets),
        photos=photos,
        vendors=list(Source),
        accepted=sum(p.decision == Decision.ACCEPTED for p in photos),
    ).render(request)


_locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)


@router.post("/sets/{set_id}/{vendor}/more", response_class=HTMLResponse)
async def fetch_more(
    request: Request, set_id: str, vendor: Source, conn: Connection, fetcher: VendorFetcher, n: int = 20
) -> HTMLResponse:
    lock = _locks[set_id]
    if lock.locked():
        return PhotosTemplateArguments(photos=[], status="fetch already in progress").render(request)
    async with lock:
        already_fetched = await db.photos_for_set(conn, set_id)
        new = await fetcher.fetch(set_id, already_fetched, n)
        await db.insert_photos(conn, new)
        return PhotosTemplateArguments(photos=new, status=f"+{len(new)}").render(request)


async def _decide(request: Request, conn: Connection, photo_id: str, decision: Decision | None) -> HTMLResponse:
    photo = await db.set_decision(conn, photo_id, decision)
    return PhotosTemplateArguments(
        photos=[photo],
        focused=True,
        accepted=await db.count_decisions(conn, photo.set_id, Decision.ACCEPTED),
    ).render(request)


@router.put("/photos/{photo_id}/decision/{decision}", response_class=HTMLResponse)
async def decide(request: Request, photo_id: str, decision: Decision, conn: Connection) -> HTMLResponse:
    return await _decide(request, conn, photo_id, decision)


@router.delete("/photos/{photo_id}/decision", response_class=HTMLResponse)
async def undecide(request: Request, photo_id: str, conn: Connection) -> HTMLResponse:
    return await _decide(request, conn, photo_id, None)
