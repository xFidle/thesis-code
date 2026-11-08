from __future__ import annotations

import asyncio
import hashlib
import io
import tomllib
import uuid
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path, PurePosixPath
from typing import Annotated, ClassVar

from fastapi import APIRouter, Depends, Form, HTTPException, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, NonNegativeInt, PositiveInt

from collector import db
from collector.clip import ClipModel
from collector.contract import Decision, ExhaustedError, Fetch, Fetcher, FetchTransaction, Photo, Source, dedup
from collector.rebrickable import RebrickableClient
from collector.request import NetworkClient, download_image

router = APIRouter()
templates = Jinja2Templates(directory="web")


class SetsConfig(BaseModel):
    sets: dict[str, PositiveInt]

    @classmethod
    def load_from_toml(cls, cfg_file: Path) -> SetsConfig:
        with open(cfg_file, "rb") as file_handle:
            toml = tomllib.load(file_handle)
            return SetsConfig.model_validate(toml)


def get_network_client(request: Request) -> dict[str, NetworkClient]:
    return request.app.state.network_client


def get_fetchers(request: Request) -> dict[str, Fetcher]:
    return request.app.state.fetchers


def get_fetcher(request: Request, fetcher_name: str) -> Fetcher:
    fetcher = get_fetchers(request).get(fetcher_name)
    assert fetcher is not None, "Frontend should never sent request for unknown fetcher."
    return fetcher


def get_connection(request: Request) -> db.Connection:
    return request.app.state.db


def get_sets(request: Request) -> dict[str, int]:
    return request.app.state.sets


def get_rebrickable(request: Request) -> RebrickableClient:
    return request.app.state.rebrickable_client


def get_clip(request: Request) -> ClipModel:
    return request.app.state.clip


type Sets = Annotated[dict[str, int], Depends(get_sets)]
type Connection = Annotated[db.Connection, Depends(get_connection)]
type Fetchers = Annotated[dict[str, Fetcher], Depends(get_fetchers)]
type VendorFetcher = Annotated[Fetcher, Depends(get_fetcher)]
type Rebrickable = Annotated[RebrickableClient, Depends(get_rebrickable)]
type Network = Annotated[NetworkClient, Depends(get_network_client)]
type Clip = Annotated[ClipModel, Depends(get_clip)]


@router.get("/")
async def root(sets: Sets) -> RedirectResponse:
    sets_list = sorted(sets.keys(), key=lambda x: (len(x), x))
    return RedirectResponse(f"/sets/{sets_list[0]}")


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
    submodels: int
    page: int
    prev: str | None
    next: str | None
    total: int
    photos: list[Photo]
    discarded: list[Photo]
    vendors: list[Source]
    fetchers: dict[Source, list[Fetcher]]
    calls: dict[str, int]
    exhausted: set[str]
    accepted: int


@dataclass(frozen=True)
class GridTemplateArgument(TemplateArguments):
    template: ClassVar[str] = "templates/grid.html"

    set_id: str
    fetcher: Fetcher
    calls: int
    exhausted: bool
    photos: list[Photo]
    discarded: list[Photo]
    status: str | None = None


@dataclass(frozen=True)
class DecidedTemplateArguments(TemplateArguments):
    template: ClassVar[str] = "templates/decided.html"

    photo: Photo
    accepted: int


@router.get("/sets/{set_id}", response_class=HTMLResponse)
async def set_page(request: Request, set_id: str, conn: Connection, sets: Sets, fetchers: Fetchers) -> HTMLResponse:
    sets_list = sorted(sets.keys(), key=lambda x: (len(x), x))
    page = sets_list.index(set_id)
    photos = await db.photos_for_set(conn, set_id)
    calls = await db.fetch_counts(conn, set_id)

    grouped: defaultdict[Source, list[Fetcher]] = defaultdict(list)
    for fetcher in fetchers.values():
        grouped[fetcher.SOURCE].append(fetcher)

    return IndexTemplateArguments(
        set_id=set_id,
        submodels=sets[set_id],
        prev=sets_list[page - 1] if page > 0 else None,
        next=sets_list[page + 1] if page < len(sets) - 1 else None,
        page=page + 1,
        total=len(sets),
        photos=[p for p in photos if not p.discarded],
        discarded=[p for p in photos if p.discarded],
        vendors=list(Source),
        fetchers=dict(grouped),
        calls={name: calls[name] for name in fetchers},
        exhausted={name for name, fetcher in fetchers.items() if fetcher.is_exhausted(calls[name])},
        accepted=sum(p.decision == Decision.ACCEPTED for p in photos),
    ).render(request)


_locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)


@router.post("/sets/{set_id}/{fetcher_name}/more", response_class=HTMLResponse)
async def fetch_more(
    request: Request, set_id: str, conn: Connection, fetcher: VendorFetcher, clip: Clip
) -> HTMLResponse:
    async with _locks[set_id]:
        calls = (await db.fetch_counts(conn, set_id))[fetcher.name]
        fetch_id = str(uuid.uuid4())
        try:
            candidates = await fetcher.fetch(set_id, fetch_id, calls)
        except ExhaustedError:
            return GridTemplateArgument(
                set_id=set_id,
                fetcher=fetcher,
                calls=calls,
                exhausted=True,
                photos=[],
                discarded=[],
                status=f"{fetcher.name} exhausted",
            ).render(request)

        already_fetched = await db.photos_for_set(conn, set_id)
        added, discarded = await asyncio.to_thread(dedup, candidates, already_fetched, clip)

        fetch = Fetch(id=fetch_id, set_id=set_id, fetcher=fetcher.name, added=len(added), discarded=len(discarded))
        transaction = FetchTransaction(fetch=fetch, photos=added + discarded)
        await db.record_fetch(conn, transaction)

        return GridTemplateArgument(
            set_id=set_id,
            fetcher=fetcher,
            calls=calls + 1,
            exhausted=fetcher.is_exhausted(calls + 1),
            photos=added,
            discarded=discarded,
            status=f"+{len(added)}/{len(discarded) + len(added)}",
        ).render(request)


@router.put("/photos/{photo_id}/decision", response_class=HTMLResponse)
async def decide(
    request: Request,
    photo_id: str,
    conn: Connection,
    decision: Annotated[Decision | None, Form()] = None,
    submodel: Annotated[NonNegativeInt | None, Form()] = None,
) -> HTMLResponse:
    if (decision == Decision.ACCEPTED) != (submodel is not None):
        raise HTTPException(HTTPStatus.BAD_REQUEST, "Accepted photo must have a submodel, others must not")
    photo = await db.set_decision(conn, photo_id, decision, submodel)
    accepted = await db.count_decisions(conn, photo.set_id, Decision.ACCEPTED)
    return DecidedTemplateArguments(photo=photo, accepted=accepted).render(request)


@router.get("/reference/{set_id}")
async def reference(set_id: str, rebrickable: Rebrickable) -> RedirectResponse:
    url = await rebrickable.find_ref_image(set_id)
    return RedirectResponse(str(url))


@router.get("/download")
async def download_accepted_photos_for_set(conn: Connection, nc: Network, sets: Sets) -> Response:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
        for id in sets:
            photos = [
                p
                for p in await db.photos_for_set(conn, id)
                if p.decision == Decision.ACCEPTED and p.submodel is not None
            ]
            grouped: defaultdict[int, list[Photo]] = defaultdict(list)
            for p in photos:
                assert p.submodel is not None
                grouped[p.submodel].append(p)

            for submodel, set_photos in grouped.items():
                images = await asyncio.gather(*(download_image(nc, p.photo_url) for p in set_photos))
                for i, (photo, image) in enumerate(zip(set_photos, images, strict=True)):
                    suffix = PurePosixPath(photo.photo_url.path or "").suffix or ".jpg"
                    dirname = f"{id}" if sets[id] == 1 else f"{id}_{submodel}"
                    source = hashlib.sha256(str(photo.source_url).encode("utf-8")).hexdigest()[:20]
                    filename = f"{i:04d}"
                    archive.writestr(f"{dirname}/{source}/{filename}{suffix}", image)

    return Response(
        buffer.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="dataset.zip"'},
    )


@router.get("/yolo")
async def yolo(conn: Connection, nc: Network, sets: Sets) -> Response:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
        photos = [p for id in sets for p in await db.photos_for_set(conn, id) if p.decision == Decision.YOLO]
        images = await asyncio.gather(*(download_image(nc, p.photo_url) for p in photos))
        for i, (photo, image) in enumerate(zip(photos, images, strict=True)):
            suffix = PurePosixPath(photo.photo_url.path or "").suffix or ".jpg"
            filename = f"{i:04d}"
            archive.writestr(f"{filename}{suffix}", image)

    return Response(
        buffer.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="yolo.zip"'},
    )
