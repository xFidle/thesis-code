from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Generic, TypeAlias, TypeVar, cast

import numpy as np
import numpy.typing as npt

T = TypeVar("T")
Vec3: TypeAlias = npt.NDArray[np.float64]


class Intersectable(ABC, Generic[T]):
    """
    Geometry that can be tested for contact against another of its kind, so the domain can ask whether
    two parts touch without knowing what answers it - a bounding box, a BVH tree over the real mesh.
    Falsy means no contact; what a hit carries is up to the implementation.
    """

    data: T

    @abstractmethod
    def __and__(self, other: Intersectable[T]) -> Any | None: ...

    @abstractmethod
    def within(self, other: Intersectable[T], margin: float) -> bool:
        """Whether the two touch or come no further apart than the margin."""


@dataclass(frozen=True, eq=False)
class BoundingBox:
    """Axis-aligned bounding box in world space."""

    min_vertex: Vec3
    max_vertex: Vec3

    @classmethod
    def from_corners(cls, corners: npt.ArrayLike, world_matrix: npt.ArrayLike) -> BoundingBox:
        """Fold an object's local corners through its 4x4 world matrix into the box that spans them."""
        local = np.asarray(corners, dtype=np.float64).reshape(-1, 3)
        homogeneous = np.hstack([local, np.ones((len(local), 1))])
        world = (homogeneous @ np.asarray(world_matrix, dtype=np.float64).T)[:, :3]
        return cls(min_vertex=world.min(axis=0), max_vertex=world.max(axis=0))

    @staticmethod
    def from_many_boxes(boxes: list[BoundingBox]) -> BoundingBox:
        """The smallest box spanning every box given."""
        min_v = np.min([b.min_vertex for b in boxes], axis=0)
        max_v = np.max([b.max_vertex for b in boxes], axis=0)
        return BoundingBox(min_vertex=min_v, max_vertex=max_v)

    @property
    def center(self) -> Vec3:
        return (self.min_vertex + self.max_vertex) / 2

    @property
    def dimensions(self) -> Vec3:
        return self.max_vertex - self.min_vertex

    @property
    def longest_dim(self) -> float:
        return float(self.dimensions.max())

    def expanded(self, margin: float) -> BoundingBox:
        return BoundingBox(min_vertex=self.min_vertex - margin, max_vertex=self.max_vertex + margin)

    def __eq__(self, other: object) -> bool:
        other = cast(BoundingBox, other)
        return np.array_equal(self.min_vertex, other.min_vertex) and np.array_equal(self.max_vertex, other.max_vertex)

    def __and__(self, other: BoundingBox) -> BoundingBox | None:
        min_v = np.maximum(self.min_vertex, other.min_vertex)
        max_v = np.minimum(self.max_vertex, other.max_vertex)
        if (min_v > max_v).any():
            return None
        return BoundingBox(min_vertex=min_v, max_vertex=max_v)


@dataclass(frozen=True)
class LEGOPart:
    """A single mesh object in the scene together with its world-space bounding box."""

    name: str
    bbox: BoundingBox
    mesh: Intersectable[Any]


class LEGOModel:
    def __init__(self, parts: list[LEGOPart]) -> None:
        self.parts = parts
        self.bbox = BoundingBox.from_many_boxes([p.bbox for p in parts])

    @property
    def anchor_location(self) -> Vec3:
        """Center of the model's footprint at the bottom of its lowest part."""
        center_x, center_y, _ = self.bbox.center
        return np.array([center_x, center_y, self.bbox.min_vertex[2]])

    @property
    def center_translation(self) -> Vec3:
        return -self.anchor_location

    @property
    def blender_parts(self) -> list[str]:
        return [p.name for p in self.parts]

    @property
    def typical_part_size(self) -> float:
        """Median longest dimension of a part - a scale the model's units can be measured against."""
        return float(np.median([p.bbox.longest_dim for p in self.parts]))

    def cluster(self, margin_ratio: float = 0.0) -> set[LEGOModel]:
        """
        Group parts into connected components of touching parts, one submodel per component.
        Parts closer than `margin_ratio` of the typical part size count as touching, so bricks
        that only nearly meet - imprecise placement, a hairline gap - still stay together.
        """
        n = len(self.parts)
        margin = margin_ratio * self.typical_part_size
        boxes = [p.bbox.expanded(margin / 2) for p in self.parts]

        adjacency: list[list[int]] = [[] for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                if (boxes[i] & boxes[j]) is None:
                    continue

                if self.parts[i].mesh.within(self.parts[j].mesh, margin):
                    adjacency[i].append(j)
                    adjacency[j].append(i)

        visited: list[bool] = [False] * n
        components: list[list[LEGOPart]] = []
        for start in range(n):
            if visited[start]:
                continue
            visited[start] = True
            stack = [start]
            component: list[LEGOPart] = []
            while stack:
                index = stack.pop()
                component.append(self.parts[index])
                for neighbor in adjacency[index]:
                    if not visited[neighbor]:
                        visited[neighbor] = True
                        stack.append(neighbor)
            components.append(component)

        for comp in components:
            print(len(comp))
        return {LEGOModel(parts) for parts in components}

    def divide(self, margin_ratio: float = 0.0, keep_ratio: float = 1.0) -> tuple[set[LEGOModel], set[LEGOModel]]:
        """
        Split the clusters into the submodels worth keeping and the rest. The largest submodel is always kept,
        along with every other one holding at least `keep_ratio` of its parts - comparable halves of one set
        (60/40, 60/60) are both the model, not a main build and its leftovers.
        """
        submodels = self.cluster(margin_ratio)
        largest = max(len(m.parts) for m in submodels)
        to_keep = {m for m in submodels if len(m.parts) >= keep_ratio * largest}
        return to_keep, submodels - to_keep
