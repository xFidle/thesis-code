import statistics
from collections.abc import Iterator
from pathlib import Path

import cv2
from cv2.typing import MatLike

from collector.youtube.config import YoutubeSamplingConfig


def sharpness(frame: MatLike) -> float:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def sample_frames(video: Path, cfg: YoutubeSamplingConfig) -> Iterator[tuple[int, MatLike]]:
    capture = cv2.VideoCapture(str(video))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or total <= 0:
            return

        start, end = int(total * cfg.trim_ratio), int(total * (1 - cfg.trim_ratio))
        step = max(1, round(fps * cfg.interval_seconds))

        scores: dict[int, float] = {}
        for index in range(start, end, step):
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok:
                break
            scores[index] = sharpness(frame)
        if not scores:
            return

        threshold = max(cfg.blur_relative * statistics.median(scores.values()), cfg.blur_floor)
        for index, score in scores.items():
            if score < threshold:
                continue
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if ok:
                yield index, frame
    finally:
        capture.release()
