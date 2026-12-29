from __future__ import annotations

from typing import Self

from pydantic import BaseModel

from microservice.auth.service import TokenBundle


class RefreshRequest(BaseModel):
    refresh_token: str


class TokenResponse(BaseModel):
    installation_id: str
    access_token: str
    refresh_token: str

    @classmethod
    def from_bundle(cls, bundle: TokenBundle) -> Self:
        return cls(
            installation_id=str(bundle.installation_id),
            access_token=bundle.access_token.get_secret_value(),
            refresh_token=bundle.raw_refresh,
        )
