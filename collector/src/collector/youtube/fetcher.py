import asyncio
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, override

import cv2
import yt_dlp
from pydantic import HttpUrl

from collector.contract import CandidatePhoto, ExhaustedError, Fetcher, Source
from collector.phash import PHash
from collector.youtube.config import YoutubeDownloadConfig, YoutubeSamplingConfig, YoutubeSearchConfig
from collector.youtube.sampling import sample_frames
from collector.youtube.schema import YoutubeSearchResult


@dataclass
class YoutubeFetcher(Fetcher):
    """
    Fetches youtube videos and extract frames that present assembled sets.
    Requires user cookies configured and some intervals between consecutive calls to prevent IP blacklisting.
    """

    SOURCE: ClassVar[Source] = Source.YOUTUBE

    search_cfg: YoutubeSearchConfig
    download_cfg: YoutubeDownloadConfig
    sampling_cfg: YoutubeSamplingConfig
    frames_dir: Path

    _search_results: dict[str, list[YoutubeSearchResult]]

    @classmethod
    def create(
        cls,
        search_cfg: YoutubeSearchConfig,
        download_cfg: YoutubeDownloadConfig,
        sampling_cfg: YoutubeSamplingConfig,
        frames_dir: Path,
    ) -> YoutubeFetcher:
        return cls(
            search_cfg=search_cfg,
            download_cfg=download_cfg,
            sampling_cfg=sampling_cfg,
            frames_dir=frames_dir,
            _search_results=defaultdict(),
            _calls_per_set=search_cfg.calls_per_set,
        )

    @override
    async def fetch(self, set_id: str, fetch_id: str, call: int) -> list[CandidatePhoto]:
        """
        Retrieves photos from youtube review videos. Fetches in three consecutive steps.
        1. Finds appropriate videos on youtube that matches provided search query.
        2. Downloads them in format, resolution and other metadata defined in config.
        3. Samples frames from video, rejects frames that are blurry.
        """
        self._get_search_results(set_id)
        if self.is_exhausted(call) or call > len(self._search_results[set_id]) - 1:
            raise ExhaustedError

        video = self._search_results[set_id][call]
        frames = await asyncio.to_thread(self._download_and_sample, set_id, video)
        candidates = [
            CandidatePhoto(
                set_id=set_id,
                fetch_id=fetch_id,
                phash=PHash.from_image(f.read_bytes()),
                fetcher=self.name,
                source_url=HttpUrl(video.url),
                photo_url=HttpUrl(f"http://localhost:8000/{f.as_posix()}"),
            )
            for f in frames
        ]

        return candidates

    def _download_and_sample(self, set_id: str, video: YoutubeSearchResult) -> list[Path]:
        with yt_dlp.YoutubeDL(self.download_cfg.yt_dlp_opts) as ydl:  # pyright: ignore[reportArgumentType]
            info = ydl.extract_info(video.url, download=True)
            video_file = Path(ydl.prepare_filename(info))

        set_frames_dir = self.frames_dir / set_id
        set_frames_dir.mkdir(exist_ok=True, parents=True)

        frames: list[Path] = []
        try:
            for index, frame in sample_frames(video_file, self.sampling_cfg):
                frame_file = set_frames_dir / f"{index:04d}.jpg"
                cv2.imwrite(str(frame_file), frame)
                frames.append(frame_file)
        finally:
            video_file.unlink(missing_ok=True)

        return frames

    def _get_search_results(self, set_id: str) -> None:
        if self._search_results.get(set_id) is not None:
            return
        with yt_dlp.YoutubeDL(self.search_cfg.yt_dlp_opts) as ydl:  # pyright: ignore[reportArgumentType]
            info = ydl.extract_info(self.search_cfg.search_query(set_id), download=False)
            data = json.dumps(ydl.sanitize_info(info))
        self._search_results[set_id] = [
            YoutubeSearchResult.model_validate(entry) for entry in json.loads(data)["entries"]
        ]

    @property
    @override
    def name(self) -> str:
        return self.SOURCE
