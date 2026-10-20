from __future__ import annotations

import asyncio
import itertools
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import override

import httpx
from PIL import UnidentifiedImageError
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict, TomlConfigSettingsSource

from collector.contract import Fetcher, Photo, Source
from collector.ebay.schema import EbayAPIAuthResponse, EbaySearchResponse
from collector.phash import PHash, is_near_duplicate
from collector.request import NetworkClient, download_image, with_retries


@dataclass(frozen=True)
class AuthToken:
    token: SecretStr
    expires_at: datetime

    @property
    def is_expired(self) -> bool:
        return datetime.now(tz=UTC) >= self.expires_at


class EbayCredentials(BaseSettings):
    client_id: SecretStr
    secret_id: SecretStr

    model_config = SettingsConfigDict(env_prefix="EBAY_", env_file=".env", extra="ignore")

    @classmethod
    def load_from_env(cls) -> EbayCredentials:
        return EbayCredentials()  # pyright: ignore[reportCallIssue]


class EbaySearchConfig(BaseSettings):
    query: str
    marketplace: str
    category_ids: list[str]
    filters: list[str]
    limit: int = Field(gt=0, le=200)
    model_config = SettingsConfigDict(toml_file="config.toml", toml_table_header=("fetcher", "ebay"))

    @classmethod
    def load_from_toml(cls) -> EbaySearchConfig:
        return EbaySearchConfig()  # pyright: ignore[reportCallIssue]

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

    def search_query(self, set_id: str) -> str:
        return self.query.format(set_id=set_id)

    @property
    def categories_query(self) -> str:
        return ",".join(self.category_ids)

    @property
    def filters_query(self) -> str:
        return f"conditions:{{{','.join(self.filters)}}}"


@with_retries
async def obtain_token(nc: NetworkClient, creds: EbayCredentials) -> AuthToken:
    response = await nc.client.post(
        "https://api.ebay.com/identity/v1/oauth2/token",
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
        },
        auth=httpx.BasicAuth(
            username=creds.client_id.get_secret_value(),
            password=creds.secret_id.get_secret_value(),
        ),
        data={
            "grant_type": "client_credentials",
            "scope": "https://api.ebay.com/oauth/api_scope",
        },
    )
    response.raise_for_status()
    payload = EbayAPIAuthResponse.model_validate_json(response.content)
    return AuthToken(
        token=SecretStr(payload.access_token),
        expires_at=datetime.now(tz=UTC) + timedelta(seconds=payload.expires_in),
    )


@with_retries
async def search(
    nc: NetworkClient,
    token: SecretStr,
    cfg: EbaySearchConfig,
    set_id: str,
    *,
    offset: int | None = None,
    limit: int | None = None,
) -> EbaySearchResponse:
    real_offset, real_limit = offset or 0, limit or cfg.limit
    response = await nc.client.get(
        "https://api.ebay.com/buy/browse/v1/item_summary/search",
        headers={
            "Authorization": f"Bearer {token.get_secret_value()}",
            "X-EBAY-C-MARKETPLACE-ID": cfg.marketplace,
        },
        params={
            "q": cfg.search_query(set_id),
            "limit": real_limit,
            "offset": real_offset,
            "category_ids": cfg.categories_query,
            "filter": cfg.filters_query,
        },
    )
    response.raise_for_status()
    payload = EbaySearchResponse.model_validate_json(response.content)
    return payload


@dataclass
class EbayFetcher(Fetcher):
    nc: NetworkClient
    creds: EbayCredentials
    cfg: EbaySearchConfig
    _token: AuthToken | None

    @classmethod
    async def create(cls, nc: NetworkClient, creds: EbayCredentials, cfg: EbaySearchConfig) -> EbayFetcher:
        token = await obtain_token(nc, creds)
        return cls(nc=nc, creds=creds, cfg=cfg, _token=token)

    @override
    async def fetch(self, set_id: str, already_fetched: list[Photo], n: int) -> list[Photo]:
        urls = {p.photo_url for p in already_fetched}
        hashes = {p.phash for p in already_fetched}

        offset, limit = 0, self.cfg.limit
        auth_token = await self.token()

        found: list[Photo] = []
        while len(found) < n:
            response = await search(self.nc, auth_token.token, self.cfg, set_id, offset=offset, limit=limit)
            for summary in response.item_summaries:
                candidates = [i for i in (summary.image, *summary.additional_images) if i.full not in urls]
                for chunk in itertools.batched(candidates, 16):
                    try:
                        images = await asyncio.gather(*(download_image(self.nc, c.thumbnail) for c in chunk))
                        phashes = [PHash.from_image(c) for c in images]
                    except httpx.HTTPError, UnidentifiedImageError:
                        continue

                    for candidate, phash in zip(chunk, phashes, strict=True):
                        urls.add(candidate.full)
                        if any(is_near_duplicate(phash, k) for k in hashes):
                            continue
                        photo = Photo(
                            set_id=set_id,
                            source=Source.EBAY,
                            thumbnail_url=candidate.thumbnail,
                            photo_url=candidate.full,
                            phash=phash,
                        )
                        found.append(photo)
                        hashes.add(photo.phash)

                if len(found) >= n:
                    break

            if response.next is None:
                break
            offset += limit

        return found

    async def token(self) -> AuthToken:
        if self._token is None or self._token.is_expired:
            self._token = await obtain_token(self.nc, self.creds)
        return self._token
