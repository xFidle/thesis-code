from __future__ import annotations

from typing import Protocol

import pytest
from mathutils import Vector

from renderer.standardization.models import BoundingBox, LEGOPart

type Corner = tuple[float, float, float]


class BoxFactory(Protocol):
    def __call__(self, min_corner: Corner, max_corner: Corner) -> BoundingBox: ...


class PartFactory(Protocol):
    def __call__(self, name: str, min_corner: Corner, max_corner: Corner) -> LEGOPart: ...


class BrickFactory(Protocol):
    def __call__(self, name: str, x: float = 0, y: float = 0, z: float = 0, size: float = 1) -> LEGOPart: ...


@pytest.fixture
def box() -> BoxFactory:

    def _make(min_corner: Corner, max_corner: Corner) -> BoundingBox:
        min_v = Vector(min_corner)
        max_v = Vector(max_corner)
        return BoundingBox(min_vertex=min_v, max_vertex=max_v, center=(min_v + max_v) / 2)

    return _make


@pytest.fixture
def part(box: BoxFactory) -> PartFactory:

    def _make(name: str, min_corner: Corner, max_corner: Corner) -> LEGOPart:
        return LEGOPart(name=name, bbox=box(min_corner, max_corner))

    return _make


@pytest.fixture
def brick(part: PartFactory) -> BrickFactory:

    def _make(name: str, x: float = 0, y: float = 0, z: float = 0, size: float = 1) -> LEGOPart:
        return part(name, (x, y, z), (x + size, y + size, z + size))

    return _make
