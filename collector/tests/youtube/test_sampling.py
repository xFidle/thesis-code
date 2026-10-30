from pathlib import Path

import cv2
import numpy as np
import pytest

from collector.youtube.config import YoutubeSamplingConfig
from collector.youtube.sampling import sample_frames

FPS = 10


# =======
# helpers
# =======
def sampling_cfg(
    interval_seconds: float = 3.0, trim_ratio: float = 0.1, blur_relative: float = 0.5, blur_floor: float = 0.0
) -> YoutubeSamplingConfig:
    return YoutubeSamplingConfig(
        interval_seconds=interval_seconds,
        trim_ratio=trim_ratio,
        blur_relative=blur_relative,
        blur_floor=blur_floor,
    )


def video(path: Path, seconds: int = 30, blurred: range = range(0)) -> Path:
    """Writes a video of a sharp random pattern, heavily blurred during `blurred` seconds."""
    rng = np.random.default_rng(67)
    sharp = cv2.resize(rng.integers(0, 256, (12, 16, 3), dtype=np.uint8), (160, 120), interpolation=cv2.INTER_NEAREST)
    blurry = cv2.GaussianBlur(sharp, (0, 0), 6)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), FPS, (160, 120))
    for i in range(seconds * FPS):
        writer.write(blurry if i // FPS in blurred else sharp)
    writer.release()
    return path


# ================
# `sample_frames`
# ================
@pytest.mark.parametrize(
    ("cfg", "expected"),
    [
        (sampling_cfg(), [3, 6, 9, 12, 15, 18, 21, 24]),
        (sampling_cfg(trim_ratio=0.0), [0, 3, 6, 9, 12, 15, 18, 21, 24, 27]),
        (sampling_cfg(interval_seconds=6.0), [3, 9, 15, 21]),
    ],
    ids=["default", "no_trim", "longer_interval"],
)
def test_sample_frames_trims_and_samples_in_intervals(
    cfg: YoutubeSamplingConfig, expected: list[int], tmp_path: Path
) -> None:
    frames = sample_frames(video(tmp_path / "v.mp4"), cfg)
    assert [index // FPS for index, _ in frames] == expected


def test_sample_frames_drops_blurry_frames(tmp_path: Path) -> None:
    frames = sample_frames(video(tmp_path / "v.mp4", blurred=range(10, 20)), sampling_cfg())
    assert [index // FPS for index, _ in frames] == [3, 6, 9, 21, 24]


def test_sample_frames_applies_absolute_floor(tmp_path: Path) -> None:
    frames = sample_frames(video(tmp_path / "v.mp4"), sampling_cfg(blur_floor=float("inf")))
    assert list(frames) == []


def test_sample_frames_skips_unreadable_video(tmp_path: Path) -> None:
    assert list(sample_frames(tmp_path / "missing.mp4", sampling_cfg())) == []
