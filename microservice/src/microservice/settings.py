from __future__ import annotations

from datetime import timedelta

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    postgres_url: str = ""
    redis_url: str = ""
    storage_url: str = ""
    onnx_model_uri: str = ""

    jwt_secret: SecretStr = Field(default=SecretStr(""), min_length=32)
    access_ttl: timedelta = timedelta(minutes=15)
    refresh_ttl: timedelta = timedelta(days=30)
    algorithm: str = "HS256"
