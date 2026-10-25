from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, Field, SecretStr

from collector.contract import Source


class EbayMarketplace(StrEnum):
    US = "US"
    GB = "GB"
    DE = "DE"

    def from_source(self, source: Source) -> str:
        return f"{source.value}_{self}".upper()


@dataclass(frozen=True)
class AuthToken:
    token: SecretStr
    expires_at: datetime

    @property
    def is_expired(self) -> bool:
        return datetime.now(tz=UTC) >= self.expires_at


class EbayCredentials(BaseModel):
    client_id: SecretStr
    secret_id: SecretStr

    @classmethod
    def load_from_env(cls) -> EbayCredentials:
        client_id = SecretStr(os.environ["EBAY_CLIENT_ID"])
        secret_id = SecretStr(os.environ["EBAY_SECRET_ID"])
        return EbayCredentials(client_id=client_id, secret_id=secret_id)


class EbaySearchConfig(BaseModel):
    query: str
    category_id: str
    conditions: list[str]
    page_size: int = Field(gt=0, le=200)
    calls_per_set: int = Field(default=1, gt=0)


class EbayMarketplaceConfig(BaseModel):
    name: EbayMarketplace
    aspects: dict[str, str] = Field(default_factory=dict)


class EbayConfig(BaseModel):
    search: EbaySearchConfig
    marketplaces: list[EbayMarketplaceConfig]

    def per_marketplace(self) -> list[tuple[EbaySearchConfig, EbayMarketplaceConfig]]:
        return [(self.search, m) for m in self.marketplaces]
