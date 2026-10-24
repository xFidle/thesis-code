from __future__ import annotations

import http
import os
from dataclasses import dataclass

import httpx
from pydantic import BaseModel, ConfigDict, HttpUrl, SecretStr

from collector.request import NetworkClient, with_retries


class RebrickableSetResponse(BaseModel):
    set_img_url: HttpUrl
    model_config = ConfigDict(extra="allow")


class RebrickableCredentials(BaseModel):
    api_key: SecretStr

    @classmethod
    def load_from_env(cls) -> RebrickableCredentials:
        api_key = SecretStr(os.environ["REBRICKABLE_API_KEY"])
        return RebrickableCredentials(api_key=api_key)


@with_retries
async def fetch_reference_image(
    nc: NetworkClient, creds: RebrickableCredentials, set_id: str
) -> RebrickableSetResponse:
    for suffix in range(4):
        candidate_id = set_id if suffix == 0 else f"{set_id}-{suffix}"
        response = await nc.client.get(
            f"https://rebrickable.com/api/v3/lego/sets/{candidate_id}/",
            headers={"Authorization": f"key {creds.api_key.get_secret_value()}"},
        )

        if response.status_code == http.HTTPStatus.NOT_FOUND:
            if suffix == 3:
                response.raise_for_status()
            continue

        response.raise_for_status()
        payload = RebrickableSetResponse.model_validate_json(response.content)
        return payload

    raise httpx.HTTPError(f"Failed to fetch reference image for {set_id} from Rebrickable")


@dataclass(frozen=True)
class RebrickableClient:
    nc: NetworkClient
    creds: RebrickableCredentials

    async def find_ref_image(self, set_id: str) -> HttpUrl:
        ref = await fetch_reference_image(self.nc, self.creds, set_id)
        return ref.set_img_url
