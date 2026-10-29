from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from preprocessing.models import BoundingBox, Intersectable, LEGOPart
from tests._types import Corner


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

    def within(self, other: Intersectable[BoundingBox], margin: float) -> bool:
        assert isinstance(other, StubMesh), f"{other!r} is not a stub mesh"
        if self.name in other.detached or other.name in self.detached:
            return False
        return (self.data.expanded(margin / 2) & other.data.expanded(margin / 2)) is not None


def box(min_corner: Corner, max_corner: Corner) -> BoundingBox:
    return BoundingBox(
        min_vertex=np.array(min_corner, dtype=np.float64), max_vertex=np.array(max_corner, dtype=np.float64)
    )


def part(
    name: str, min_corner: Corner, max_corner: Corner, detached: Iterable[str] = (), up: Corner = (0, 0, 1)
) -> LEGOPart:
    bbox = box(min_corner, max_corner)
    (x0, y0, z0), (x1, y1, z1) = min_corner, max_corner
    corners = np.array([(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)])
    direction = np.array(up)
    return LEGOPart(
        name=name,
        vertices=corners,
        up=direction / np.linalg.norm(direction),
        bbox=bbox,
        mesh=StubMesh(bbox, name, frozenset(detached)),
    )


def brick(
    name: str, x: float = 0, y: float = 0, z: float = 0, size: float = 1, detached: Iterable[str] = ()
) -> LEGOPart:
    return part(name, (x, y, z), (x + size, y + size, z + size), detached)
