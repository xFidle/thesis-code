from __future__ import annotations

from datetime import timedelta
from enum import StrEnum
from typing import Self

from pydantic import BaseModel, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class DatabaseSettings(BaseModel):
    url: str = ""


class StorageScheme(StrEnum):
    HTTP = "http"


class StorageSettings(BaseModel):
    enabled: bool = True
    url: str = "http://"
    public_path: str = "/files"

    @model_validator(mode="after")
    def validate_url_scheme(self) -> Self:
        if not self.enabled:
            return self

        if self.url_scheme not in StorageScheme:
            raise ValueError(
                f"Storage URL must use one of the following schemes: {', '.join(StorageScheme)}; got {self.url_scheme!r}"
            )
        return self

    @property
    def url_scheme(self) -> StorageScheme:
        scheme, _, _ = self.url.partition("://")
        return StorageScheme(scheme)


class ModelSettings(BaseModel):
    uri: str = ""


class AuthSettings(BaseModel):
    jwt_secret: SecretStr = Field(default=SecretStr(""), min_length=32, validate_default=True)
    access_ttl: timedelta = timedelta(minutes=30)
    refresh_ttl: timedelta = timedelta(days=30)
    algorithm: str = "HS256"


class CacheScheme(StrEnum):
    MEMORY = "memory"
    REDIS = "redis"


class CacheSettings(BaseModel):
    enabled: bool = True
    url: str = "memory://"

    @model_validator(mode="after")
    def validate_url_scheme(self) -> Self:
        if not self.enabled:
            return self
        if self.url_scheme not in CacheScheme:
            raise ValueError(
                f"Cache URL must use one of the following schemes: {', '.join(CacheScheme)}; got {self.url_scheme!r}"
            )
        return self

    @property
    def url_scheme(self) -> CacheScheme:
        scheme, _, _ = self.url.partition("://")
        return CacheScheme(scheme)


class BricklinkSettings(BaseModel):
    enabled: bool = True
    api_url: str = "https://api.bricklink.com/api/store/v1"
    image_url: str = "https://img.bricklink.com"
    rembg_model: str = "u2net"
    consumer_key: SecretStr = SecretStr("")
    consumer_secret: SecretStr = SecretStr("")
    token_value: SecretStr = SecretStr("")
    token_secret: SecretStr = SecretStr("")
    item_ttl: timedelta = timedelta(days=7)
    image_ttl: timedelta = timedelta(days=7)
    price_guide_ttl: timedelta = timedelta(hours=24)

    @model_validator(mode="after")
    def check_credentials(self) -> Self:
        credentials = {
            "consumer_key": self.consumer_key,
            "consumer_secret": self.consumer_secret,
            "token_value": self.token_value,
            "token_secret": self.token_secret,
        }
        missing = [name for name, value in credentials.items() if not value.get_secret_value()]
        if self.enabled and missing:
            raise ValueError(f"The following bricklink settings are missing: {', '.join(missing)}")
        return self


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_nested_delimiter="__", extra="ignore")

    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    storage: StorageSettings = Field(default_factory=StorageSettings)
    model: ModelSettings = Field(default_factory=ModelSettings)
    auth: AuthSettings = Field(default_factory=AuthSettings)
    cache: CacheSettings = Field(default_factory=CacheSettings)
    bricklink: BricklinkSettings = Field(default_factory=BricklinkSettings)
