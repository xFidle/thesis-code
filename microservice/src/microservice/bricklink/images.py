from functools import cache

import cv2
import numpy as np
from rembg import new_session, remove  # pyright: ignore[reportMissingTypeStubs, reportUnknownVariableType]
from rembg.sessions.base import BaseSession  # pyright: ignore[reportMissingTypeStubs]


class ImageError(RuntimeError):
    pass


@cache
def _rembg_session() -> BaseSession:
    return new_session("u2net")


def remove_background_rembg(data: bytes) -> bytes:
    try:
        result = remove(data, session=_rembg_session())
    except Exception as e:
        raise ImageError("Provided image could not be processed") from e
    if not isinstance(result, bytes):
        raise ImageError("Image could not be converted back to .png format")
    return result


def remove_background(data: bytes, threshold: int = 235) -> bytes:
    bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ImageError("Provided image could not be decoded")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    light = (gray >= threshold).astype(np.uint8)
    _, labels = cv2.connectedComponents(light, connectivity=4)
    border = np.unique(np.concatenate((labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1])))
    background = np.isin(labels, border[border != 0]).astype(np.uint8)
    dilation = cv2.dilate(background, np.ones((3, 3))).astype(np.uint8)
    alpha = cv2.GaussianBlur((1 - dilation) * 255, (3, 3), 0).astype(np.uint8)
    ok, encoded = cv2.imencode(".png", np.dstack([bgr, alpha]))
    if not ok:
        raise ImageError("Image could not be converted back to .png format")
    return encoded.tobytes()
