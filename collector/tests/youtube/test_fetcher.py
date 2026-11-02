from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
from cv2.typing import MatLike
from pydantic import HttpUrl
from pytest_mock import MockerFixture

from collector.contract import ExhaustedError
from collector.youtube.config import YoutubeDownloadConfig, YoutubeSamplingConfig, YoutubeSearchConfig
from collector.youtube.fetcher import YoutubeFetcher
from tests._helpers import image

SET_ID = "75192"
FETCH_ID = "f1"
VIDEO_IDS = ("a", "b", "c")


# =======
# helpers
# =======
def video_url(id: str) -> str:
    return f"https://www.youtube.com/watch?v={id}"


def frame(seed: int = 67) -> MatLike:
    decoded = cv2.imdecode(np.frombuffer(image(seed=seed), np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    return decoded


# ========
# fixtures
# ========
@pytest.fixture
def ydl(mocker: MockerFixture, tmp_path: Path) -> MagicMock:
    """Replaces `yt_dlp.YoutubeDL`: searches return `VIDEO_IDS`, downloads create an empty video file."""

    def extract_info(url: str, download: bool) -> dict[str, object]:
        if not download:
            return {"entries": [{"id": id, "url": video_url(id)} for id in VIDEO_IDS]}
        (tmp_path / "video.mp4").touch()
        return {"id": url}

    ydl = MagicMock()
    ydl.extract_info.side_effect = extract_info
    ydl.sanitize_info.side_effect = lambda info: info  # pyright: ignore[reportUnknownLambdaType]
    ydl.prepare_filename.return_value = str(tmp_path / "video.mp4")
    ydl_cls = mocker.patch("collector.youtube.fetcher.yt_dlp.YoutubeDL")
    ydl_cls.return_value.__enter__.return_value = ydl
    return ydl


@pytest.fixture(autouse=True)
def sampled(mocker: MockerFixture) -> MagicMock:
    def sample_frames(*_: Any) -> Iterator[tuple[int, MatLike]]:
        yield from [(10, frame(seed=1)), (40, frame(seed=2))]

    return mocker.patch("collector.youtube.fetcher.sample_frames", side_effect=sample_frames)


@pytest.fixture
def fetcher(tmp_path: Path) -> YoutubeFetcher:
    return YoutubeFetcher.create(
        search_cfg=YoutubeSearchConfig(query="LEGO {set_id}", calls_per_set=10),
        download_cfg=YoutubeDownloadConfig(
            format="mp4",
            resolution=(720, 720),
            quiet=True,
            noplaylist=True,
            cookiefile="firefox",
            sleep_interval=0,
            max_sleep_interval=0,
            sleep_requests=0,
            output_dir=tmp_path,
        ),
        sampling_cfg=YoutubeSamplingConfig(interval_seconds=3.0, trim_ratio=0.1, blur_relative=0.5, blur_floor=0.0),
        frames_dir=tmp_path / "frames",
    )


# ==========================
# `YoutubeFetcher.fetch`
# ==========================
@pytest.mark.parametrize("call", range(len(VIDEO_IDS)), ids=VIDEO_IDS)
async def test_fetch_uses_nth_video_for_nth_call(
    call: int, fetcher: YoutubeFetcher, ydl: MagicMock, tmp_path: Path
) -> None:
    candidates = await fetcher.fetch(SET_ID, FETCH_ID, call)

    url = video_url(VIDEO_IDS[call])
    ydl.extract_info.assert_called_with(url, download=True)
    assert [c.source_url for c in candidates] == [HttpUrl(url)] * 2
    assert {(c.set_id, c.fetch_id, c.fetcher) for c in candidates} == {(SET_ID, FETCH_ID, "YOUTUBE")}
    assert not (tmp_path / "video.mp4").exists()


async def test_fetch_saves_sampled_frames(fetcher: YoutubeFetcher, ydl: MagicMock) -> None:
    candidates = await fetcher.fetch(SET_ID, FETCH_ID, 0)
    assert len(candidates) == 2
    assert all(f.is_file() for f in (fetcher.frames_dir / SET_ID).iterdir())
    assert len({c.phash for c in candidates}) == 2


async def test_fetch_searches_once_per_set(fetcher: YoutubeFetcher, ydl: MagicMock) -> None:
    await fetcher.fetch(SET_ID, FETCH_ID, 0)
    await fetcher.fetch(SET_ID, FETCH_ID, 1)
    searches = [c for c in ydl.extract_info.call_args_list if not c.kwargs["download"]]
    assert len(searches) == 1


@pytest.mark.parametrize(
    ("calls_per_set", "call"),
    [
        (2, 2),
        (10, len(VIDEO_IDS)),
    ],
    ids=["calls_limit", "no_more_videos"],
)
async def test_fetch_raises_when_exhausted(
    calls_per_set: int, call: int, fetcher: YoutubeFetcher, ydl: MagicMock
) -> None:
    fetcher._calls_per_set = calls_per_set
    with pytest.raises(ExhaustedError):
        await fetcher.fetch(SET_ID, FETCH_ID, call)
