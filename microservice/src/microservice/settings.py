from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    postgres_url: str = ""
    redis_url: str = ""
    storage_url: str = ""
    onnx_model_uri: str = ""
