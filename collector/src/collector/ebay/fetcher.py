from __future__ import annotations

import asyncio
import itertools
import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import ClassVar, override

import httpx
from pydantic import SecretStr

from collector.contract import CandidatePhoto, Fetcher, Source
from collector.ebay.config import AuthToken, EbayCredentials, EbayMarketplace, EbaySearchConfig
from collector.ebay.schema import EbayAPIAuthResponse, EbaySearchResponse
from collector.request import NetworkClient, download_image, with_retries

logger = logging.getLogger(__name__)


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
    marketplace: str,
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
            "X-EBAY-C-MARKETPLACE-ID": marketplace,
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
    SOURCE: ClassVar[Source] = Source.EBAY

    nc: NetworkClient
    creds: EbayCredentials
    marketplace: EbayMarketplace
    cfg: EbaySearchConfig
    _token: AuthToken | None

    @classmethod
    async def create(
        cls, nc: NetworkClient, creds: EbayCredentials, marketplace: EbayMarketplace, cfg: EbaySearchConfig
    ) -> EbayFetcher:
        token = await obtain_token(nc, creds)
        return cls(nc=nc, creds=creds, marketplace=marketplace, cfg=cfg, _token=token)

    @override
    async def fetch(self, set_id: str) -> list[CandidatePhoto]:
        offset, limit = 0, self.cfg.limit
        auth_token = await self.token()

        candidates: list[CandidatePhoto] = []
        while True:
            response = await search(
                self.nc,
                token=auth_token.token,
                cfg=self.cfg,
                marketplace=self.name,
                set_id=set_id,
                offset=offset,
                limit=limit,
            )
            for summary in response.item_summaries:
                ebay_images = [summary.image, *summary.additional_images]
                for chunk in itertools.batched(ebay_images, 16):
                    download_responses = await asyncio.gather(
                        *(download_image(self.nc, c.full) for c in chunk), return_exceptions=True
                    )
                    for ebay_image, image_bytes in zip(chunk, download_responses, strict=True):
                        if isinstance(image_bytes, BaseException):
                            logger.exception(f"Failed to download image from {ebay_image.full}")
                            continue
                        candidate = CandidatePhoto(
                            set_id=set_id,
                            data=image_bytes,
                            source=self.SOURCE,
                            source_url=summary.item_web_url,
                            photo_url=ebay_image.full,
                        )
                        candidates.append(candidate)

            if response.next is None:
                break
            offset += limit

        return candidates

    @property
    @override
    def name(self) -> str:
        return self.marketplace.from_source(self.SOURCE)

    async def token(self) -> AuthToken:
        if self._token is None or self._token.is_expired:
            self._token = await obtain_token(self.nc, self.creds)
            logger.info("Obtained new token by calling eBay API.")
        return self._token
