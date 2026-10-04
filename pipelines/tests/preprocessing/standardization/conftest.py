from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol, TypeAlias

import pytest

from common.streams import silence

with silence():
    import bpy  # noqa: F401
    from mathutils import Vector

from preprocessing.standardization.models import BoundingBox, Intersectable, LEGOPart

Corner: TypeAlias = tuple[float, float, float]


@dataclass(frozen=True)
class StubMesh(Intersectable[BoundingBox]):
    data: BoundingBox
    name: str
    detached: frozenset[str] = frozenset()

    def __and__(self, other: Intersectable[BoundingBox]) -> BoundingBox | None:
        assert isinstance(other, StubMesh), f"{other!r} is not a stub mesh"
        if self.name in other.detached or other.name in self.detached:
            return None
        return self.data & other.data


class BoxFactory(Protocol):
    def __call__(self, min_corner: Corner, max_corner: Corner) -> BoundingBox: ...


class PartFactory(Protocol):
    def __call__(self, name: str, min_corner: Corner, max_corner: Corner, detached: Iterable[str] = ()) -> LEGOPart: ...


class BrickFactory(Protocol):
    def __call__(
        self, name: str, x: float = 0, y: float = 0, z: float = 0, size: float = 1, detached: Iterable[str] = ()
    ) -> LEGOPart: ...


@pytest.fixture
def box() -> BoxFactory:

    def _make(min_corner: Corner, max_corner: Corner) -> BoundingBox:
        min_v = Vector(min_corner)
        max_v = Vector(max_corner)
        return BoundingBox(min_vertex=min_v, max_vertex=max_v, center=(min_v + max_v) / 2)

    return _make


@pytest.fixture
def part(box: BoxFactory) -> PartFactory:

    def _make(name: str, min_corner: Corner, max_corner: Corner, detached: Iterable[str] = ()) -> LEGOPart:
        bbox = box(min_corner, max_corner)
        return LEGOPart(name=name, bbox=bbox, mesh=StubMesh(bbox, name, frozenset(detached)))

    return _make


@pytest.fixture
def brick(part: PartFactory) -> BrickFactory:

    def _make(
        name: str, x: float = 0, y: float = 0, z: float = 0, size: float = 1, detached: Iterable[str] = ()
    ) -> LEGOPart:
        return part(name, (x, y, z), (x + size, y + size, z + size), detached)

    return _make
