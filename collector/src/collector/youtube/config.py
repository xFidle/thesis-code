from pathlib import Path
from tempfile import mkdtemp
from typing import Any

from pydantic import BaseModel, Field, field_validator


class YoutubeSearchConfig(BaseModel):
    query: str
    calls_per_set: int

    @property
    def yt_dlp_opts(self) -> dict[str, Any]:
        return {"quiet": True, "extract_flat": True}

    def search_query(self, set_id: str) -> str:
        return f"ytsearch20:{self.query.format(set_id=set_id)}"


class YoutubeDownloadConfig(BaseModel):
    format: str
    resolution: tuple[int, int]
    quiet: bool
    noplaylist: bool
    cookiefile: str
    sleep_interval: float = Field(ge=0)
    max_sleep_interval: float = Field(ge=0)
    sleep_requests: float = Field(ge=0)
    output_dir: Path | None = None

    @field_validator("output_dir", mode="before")
    @classmethod
    def create_temp_dir(cls, value: Path | None) -> Path:
        return value or Path(mkdtemp())

    @property
    def yt_dlp_opts(self) -> dict[str, Any]:
        _, h = self.resolution
        return {
            "format": f"bv[height<={h}][ext={self.format}]/b[height<={h}]",
            "outtmpl": f"{self.output_dir}/%(id)s.%(ext)s",
            "quiet": self.quiet,
            "noplaylist": self.noplaylist,
            "cookiefile": self.cookiefile,
            "sleep_interval": self.sleep_interval,
            "max_sleep_interval": self.max_sleep_interval,
            "sleep_interval_requests": self.sleep_requests,
        }


class YoutubeSamplingConfig(BaseModel):
    interval_seconds: float = Field(gt=0)
    trim_ratio: float = Field(ge=0, lt=0.5)
    blur_relative: float = Field(ge=0, le=1)
    blur_floor: float = Field(ge=0)


class YoutubeConfig(BaseModel):
    search: YoutubeSearchConfig
    download: YoutubeDownloadConfig
    sampling: YoutubeSamplingConfig
