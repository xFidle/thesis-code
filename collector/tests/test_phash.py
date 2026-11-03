import sys

import pytest

from collector.phash import PHash, is_near_duplicate
from tests._helpers import image


# =============
# `_from_int64`
# =============
@pytest.mark.parametrize(
    "value",
    [0, 1, -1, -2, sys.maxsize, -sys.maxsize],
    ids=["zero", "one", "minus_one", "minus_two", "max_positive", "max_negative"],
)
def test_phash_validator_converts_to_int64(value: int) -> None:
    phash = PHash(value)
    condition = (
        phash.root >= 0 and phash.root <= (1 << 63) - 1
        if value >= 0
        else phash.root > (1 << 63) - 1 and phash.root <= (1 << 64) - 1
    )
    assert condition


# ===========
# `_to_int64`
# ===========
@pytest.mark.parametrize(
    "value",
    [0, 1, -1, -2, sys.maxsize, -sys.maxsize],
    ids=["zero", "one", "minus_one", "minus_two", "max_positive", "max_negative"],
)
def test_phash_to_roundtrip(value: int) -> None:
    phash = PHash(value)
    got = phash._to_int64()
    assert value == got


# ===================
# `is_near_duplicate`
# ===================
@pytest.mark.parametrize(
    ("h1", "h2", "threshold", "expected"),
    [
        (PHash(0b1), PHash(0b1), 0, True),
        (PHash(0b0), PHash(0b1), 0, False),
        (PHash(0b0000), PHash(0x1111), 4, True),
    ],
    ids=["same_phashes", "one_bit_off", "long_number"],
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
    ids=["same_images", "resized_images", "different_images", "different_formats"],
)
def test_is_near_duplicate_on_images(i1: bytes, i2: bytes, expected: bool) -> None:
    p1, p2 = PHash.from_bytes(i1), PHash.from_bytes(i2)
    assert is_near_duplicate(p1, p2) == expected
