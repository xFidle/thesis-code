from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from types import TracebackType
from typing import Any, Literal, Self, cast

import httpx
from authlib.integrations.httpx_client import OAuth1Auth
from pydantic import ValidationError

from microservice.bricklink.models import Envelope, Item, PriceGuide, SubsetsList
from microservice.cache import PydanticCache
from microservice.settings import BricklinkSettings

logger = logging.getLogger(__name__)


class BricklinkError(Exception):
    def __init__(self, code: int, message: str, description: str = "") -> None:
        super().__init__(f"BrickLink error {code} {message}: {description}")
        self.code = code
        self.message = message
        self.description = description


def _key[**P](prefix: str) -> Callable[P, str]:
    def key(*args: P.args, **kwargs: P.kwargs) -> str:
        named = (f"{k}={v}" for k, v in sorted(kwargs.items()) if v is not None)
        return ":".join([prefix, *map(str, args), *named])

    return key


def _with_https(url: str | None) -> str | None:
    if url is None or url.startswith(("http://", "https://")):
        return url
    return f"https://{url.removeprefix('//')}"


@dataclass(frozen=True)
class BricklinkCache:
    inner: PydanticCache
    item_ttl: timedelta
    price_guide_ttl: timedelta


type GuideType = Literal["sold", "stock"]


@dataclass(frozen=True)
class SetInfo:
    set: Item
    instruction: Item
    sold: PriceGuide


@dataclass(frozen=True)
class SetDetails(SetInfo):
    stock: PriceGuide
    subsets: SubsetsList


@dataclass
class BricklinkClient:
    client: httpx.AsyncClient
    cache: BricklinkCache | None = None

    @classmethod
    def from_settings(cls, s: BricklinkSettings, cache: PydanticCache | None) -> Self:
        auth = OAuth1Auth(
            client_id=s.consumer_key.get_secret_value(),
            client_secret=s.consumer_secret.get_secret_value(),
            token=s.token_value.get_secret_value(),
            token_secret=s.token_secret.get_secret_value(),
        )
        client = httpx.AsyncClient(base_url=s.api_url, auth=cast(httpx.Auth, auth), timeout=5)
        return cls(client, BricklinkCache(cache, s.item_ttl, s.price_guide_ttl) if cache is not None else None)

    def __post_init__(self) -> None:
        if self.cache is not None:
            cache = self.cache.inner
            self._get_item = cache.wrap(
                self._get_item,
                _key("bricklink:item"),
                Item,
                self.cache.item_ttl,
            )
            self._get_subsets = cache.wrap(
                self._get_subsets,
                _key("bricklink:subsets"),
                SubsetsList,
                self.cache.item_ttl,
            )
            self._get_price_guide = cache.wrap(
                self._get_price_guide,
                _key("bricklink:price"),
                PriceGuide,
                self.cache.price_guide_ttl,
            )

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        await self.client.aclose()

    async def check(self) -> bool:
        try:
            _ = await self._get_item("SET", "7110-1")
            return True
        except httpx.HTTPError:
            return False

    async def get_info(self, no: str) -> SetInfo:
        set, instruction, sold = await asyncio.gather(
            self._get_item("SET", no), self._get_item("INSTRUCTION", no), self._get_price_guide(no, "sold")
        )
        return SetInfo(set=set, instruction=instruction, sold=sold)

    async def get_details(self, no: str) -> SetDetails:
        info, stock, subsets = await asyncio.gather(
            self.get_info(no), self._get_price_guide(no, "stock"), self._get_subsets("SET", no)
        )
        return SetDetails(set=info.set, instruction=info.instruction, sold=info.sold, stock=stock, subsets=subsets)

    async def _get_item(self, item_type: str, no: str) -> Item:
        response = await self._fetch(f"/items/{item_type}/{no}", {})
        item = Item.model_validate(response)
        return item.model_copy(
            update={"image_url": _with_https(item.image_url), "thumbnail_url": _with_https(item.thumbnail_url)}
        )

    async def _get_subsets(self, item_type: str, no: str) -> SubsetsList:
        response = await self._fetch(f"/items/{item_type}/{no}/subsets", {})
        return SubsetsList.model_validate(response)

    async def _get_price_guide(self, no: str, guide_type: GuideType) -> PriceGuide:
        response = await self._fetch(
            f"/items/SET/{no}/price",
            {"guide_type": guide_type, "new_or_used": "U", "currency_code": "USD"},
        )
        return PriceGuide.model_validate(response)

    async def _fetch(self, path: str, params: dict[str, Any]) -> object:
        response = await self.client.get(path, params=params)
        logger.info("Bricklink response %s: %s", response.status_code, response.text)
        try:
            envelope = Envelope.model_validate_json(response.content)
        except ValidationError:
            if response.is_success:
                raise
            raise BricklinkError(response.status_code, response.reason_phrase) from None

        meta = envelope.meta
        code = response.status_code if httpx.codes.is_success(meta.code) else meta.code
        if not httpx.codes.is_success(code):
            raise BricklinkError(code, meta.message, meta.description)
        return envelope.data
