from __future__ import annotations

import asyncio
import io
import itertools
import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import ClassVar, override

import httpx
from PIL import Image
from pydantic import SecretStr

from collector.contract import CandidatePhoto, ExhaustedError, Fetcher, Source
from collector.ebay.config import (
    AuthToken,
    EbayCredentials,
    EbayMarketplaceConfig,
    EbaySearchConfig,
)
from collector.ebay.schema import EbayAPIAuthResponse, EbaySearchResponse
from collector.request import NetworkClient, download_image, with_retries

logger = logging.getLogger(__name__)

TOKEN_URL = "https://api.ebay.com/identity/v1/oauth2/token"
SEARCH_URL = "https://api.ebay.com/buy/browse/v1/item_summary/search"


@with_retries
async def obtain_token(network_client: NetworkClient, creds: EbayCredentials) -> AuthToken:
    response = await network_client.client.post(
        TOKEN_URL,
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


def _search_params(search: EbaySearchConfig, market: EbayMarketplaceConfig, set_id: str) -> dict[str, str]:
    params = {
        "q": search.query.format(set_id=set_id),
        "category_ids": search.category_id,
        "filter": f"conditions:{{{','.join(search.conditions)}}}",
    }
    if market.aspects:
        aspects = (f"{name}:{{{value.format(set_id=set_id)}}}" for name, value in market.aspects.items())
        params["aspect_filter"] = ",".join([f"categoryId:{search.category_id}", *aspects])
    return params


@with_retries
async def _search(
    network_client: NetworkClient,
    token: SecretStr,
    marketplace: str,
    params: dict[str, str],
    *,
    offset: int,
    limit: int,
) -> EbaySearchResponse:
    response = await network_client.client.get(
        SEARCH_URL,
        headers={
            "Authorization": f"Bearer {token.get_secret_value()}",
            "X-EBAY-C-MARKETPLACE-ID": marketplace,
        },
        params={**params, "offset": offset, "limit": limit},
    )
    response.raise_for_status()
    payload = EbaySearchResponse.model_validate_json(response.content)
    return payload


@dataclass
class EbayFetcher(Fetcher):
    """
    Fetches listing photos from the eBay Browse API. Requires eBay credentials.
    eBay limits each account to 5000 API calls per day.
    """

    SOURCE: ClassVar[Source] = Source.EBAY

    network_client: NetworkClient
    creds: EbayCredentials
    search_cfg: EbaySearchConfig
    marketplace_cfg: EbayMarketplaceConfig
    _token: AuthToken | None

    @classmethod
    async def create(
        cls,
        network_client: NetworkClient,
        creds: EbayCredentials,
        search_cfg: EbaySearchConfig,
        marketplace_cfg: EbayMarketplaceConfig,
    ) -> EbayFetcher:
        token = await obtain_token(network_client, creds)
        return cls(
            network_client=network_client,
            creds=creds,
            search_cfg=search_cfg,
            marketplace_cfg=marketplace_cfg,
            _calls_per_set=search_cfg.calls_per_set,
            _token=token,
        )

    @override
    async def fetch(self, set_id: str, fetch_id: str, call: int) -> list[CandidatePhoto]:
        """
        Retrieves candidate photos from eBay marketplace. Fetches everything in function,
        queries API and iterates through result as long as all pages have not been checked.
        """
        if self.is_exhausted(call):
            raise ExhaustedError

        offset, limit = 0, self.search_cfg.page_size
        params = _search_params(self.search_cfg, self.marketplace_cfg, set_id)
        auth_token = await self.token()

        candidates: list[CandidatePhoto] = []
        while True:
            response = await _search(
                self.network_client,
                token=auth_token.token,
                marketplace=self.name,
                params=params,
                offset=offset,
                limit=limit,
            )
            for summary in response.item_summaries:
                ebay_images = [summary.image, *summary.additional_images]
                for chunk in itertools.batched(ebay_images, 16):
                    download_responses = await asyncio.gather(
                        *(download_image(self.network_client, c.full) for c in chunk), return_exceptions=True
                    )
                    for ebay_image, image_bytes in zip(chunk, download_responses, strict=True):
                        if isinstance(image_bytes, BaseException):
                            logger.exception(f"Failed to download image from {ebay_image.full}")
                            continue
                        candidate = CandidatePhoto(
                            set_id=set_id,
                            fetch_id=fetch_id,
                            image=Image.open(io.BytesIO(image_bytes)),
                            fetcher=self.name,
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
        return self.marketplace_cfg.name.from_source(self.SOURCE)

    async def token(self) -> AuthToken:
        """Queries eBay API to fetch token when it is not initialy set or expired."""
        if self._token is None or self._token.is_expired:
            self._token = await obtain_token(self.network_client, self.creds)
            logger.info("Obtained new token by calling eBay API.")
        return self._token
