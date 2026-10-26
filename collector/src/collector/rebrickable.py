from __future__ import annotations

import http
import os
from dataclasses import dataclass

import httpx
from pydantic import BaseModel, ConfigDict, HttpUrl, SecretStr

from collector.request import NetworkClient, with_retries

_SUFFIX_COUNT = 3


class RebrickableSetResponse(BaseModel):
    """Schema defining what application needs to be returned from Rebrickable API."""

    set_img_url: HttpUrl
    model_config = ConfigDict(extra="allow")


class RebrickableCredentials(BaseModel):
    """
    Credentials storing Rebrickable API_KEY needed to perform requests.
    Loaded from environment variables
    """

    api_key: SecretStr

    @classmethod
    def load_from_env(cls) -> RebrickableCredentials:
        api_key = SecretStr(os.environ["REBRICKABLE_API_KEY"])
        return RebrickableCredentials(api_key=api_key)


def _candidates_ids(set_id: str, count: int) -> list[str]:
    return [f"{set_id}-{suffix + 1}" for suffix in range(count)]


@with_retries
async def fetch_reference_image(
    nc: NetworkClient, creds: RebrickableCredentials, set_id: str, count: int = _SUFFIX_COUNT
) -> RebrickableSetResponse:
    """Queries Rebrickable API to retrieve reference photo of given set."""
    candidates = _candidates_ids(set_id, count)
    for i, candidate in enumerate(candidates):
        response = await nc.client.get(
            f"https://rebrickable.com/api/v3/lego/sets/{candidate}/",
            headers={"Authorization": f"key {creds.api_key.get_secret_value()}"},
        )

        if response.status_code == http.HTTPStatus.NOT_FOUND:
            if i == len(candidates) - 1:
                response.raise_for_status()
            continue

        response.raise_for_status()
        payload = RebrickableSetResponse.model_validate_json(response.content)
        return payload

    raise httpx.HTTPError(f"Failed to fetch reference image for {set_id} from Rebrickable")


@dataclass(frozen=True)
class RebrickableClient:
    """Shared Rebrickable client responsible for communication with its API."""

    nc: NetworkClient
    creds: RebrickableCredentials

    async def find_ref_image(self, set_id: str) -> HttpUrl:
        ref = await fetch_reference_image(self.nc, self.creds, set_id)
        return ref.set_img_url
