import sys

import cv2
import numpy as np
import pytest

from collector.phash import PHash, is_near_duplicate


def image(seed: int = 67, size: int = 100, format: str = "PNG") -> bytes:
    w, h = size, size
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)
    arr = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    _, encoded = cv2.imencode(f".{format.lower()}", arr)
    return encoded.tobytes()


@pytest.mark.parametrize(
    "value",
    [0, 1, -1, -2, sys.maxsize, -sys.maxsize],
    ids=["zero", "one", "minus one", "minus two", "max positive", "max negative"],
)
def test_phash_validator_converts_to_int64(value: int) -> None:
    phash = PHash(value)
    condition = (
        phash.root >= 0 and phash.root <= (1 << 63) - 1
        if value >= 0
        else phash.root > (1 << 63) - 1 and phash.root <= (1 << 64) - 1
    )
    assert condition


@pytest.mark.parametrize(
    "value",
    [0, 1, -1, -2, sys.maxsize, -sys.maxsize],
    ids=["zero", "one", "minus one", "minus two", "max positive", "max negative"],
)
def test_phash_to_roundtrip(value: int) -> None:
    phash = PHash(value)
    got = phash._to_int64()
    assert value == got


@pytest.mark.parametrize(
    ("h1", "h2", "threshold", "expected"),
    [
        (PHash(0b1), PHash(0b1), 0, True),
        (PHash(0b0), PHash(0b1), 0, False),
        (PHash(0b0000), PHash(0x1111), 4, True),
    ],
    ids=["same phashes", "one bit off", "long number"],
)
def test_is_near_duplicate(h1: PHash, h2: PHash, threshold: int, expected: bool) -> None:
    assert is_near_duplicate(h1, h2, threshold=threshold) == expected


@pytest.mark.parametrize(
    ("i1", "i2", "expected"),
    [
        (image(size=32), image(size=32), True),
        (image(size=32), image(size=512), True),
        (image(seed=67), image(seed=420), False),
        (image(format="PNG"), image(format="JPG"), True),
    ],
    ids=["same images", "resized images", "different images", "different formats"],
)
def test_is_near_duplicate_on_images(i1: bytes, i2: bytes, expected: bool) -> None:
    p1, p2 = PHash.from_image(i1), PHash.from_image(i2)
    assert is_near_duplicate(p1, p2) == expected
