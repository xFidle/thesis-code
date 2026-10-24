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
    category_ids: list[str]
    filters: list[str]
    limit: int = Field(gt=0, le=200)

    def search_query(self, set_id: str) -> str:
        return self.query.format(set_id=set_id)

    @property
    def categories_query(self) -> str:
        return ",".join(self.category_ids)

    @property
    def filters_query(self) -> str:
        return f"conditions:{{{','.join(self.filters)}}}"


class EbayConfig(BaseModel):
    search: EbaySearchConfig
