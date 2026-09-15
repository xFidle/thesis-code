from __future__ import annotations

from abc import ABC, abstractmethod
from ast import TypeVar
from dataclasses import dataclass
from typing import Any, cast

from common.logger import silence

with silence():
    from mathutils import Matrix, Vector

T = TypeVar("T")


class Intersectable[T](ABC):
    """
    Geometry that can be tested for contact against another of its kind, so the domain can ask whether
    two parts touch without knowing what answers it - a bounding box, a BVH tree over the real mesh.
    Falsy means no contact; what a hit carries is up to the implementation.
    """

    data: T

    @abstractmethod
    def __and__(self, other: Intersectable[T]) -> Any | None: ...


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned bounding box in world space."""

    min_vertex: Vector
    max_vertex: Vector
    center: Vector

    @classmethod
    def from_corners(cls, object_corners: list[Vector], world_matrix: Matrix) -> BoundingBox:
        """Fold an object's local corners through its world matrix into the box that spans them."""
        world_corners = cast(list[Vector], [world_matrix @ c for c in object_corners])
        min_v = Vector(
            (
                min(v.x for v in world_corners),
                min(v.y for v in world_corners),
                min(v.z for v in world_corners),
            )
        )
        max_v = Vector(
            (
                max(v.x for v in world_corners),
                max(v.y for v in world_corners),
                max(v.z for v in world_corners),
            )
        )
        return cls(min_vertex=min_v, max_vertex=max_v, center=(min_v + max_v) / 2)

    @staticmethod
    def from_many_boxes(boxes: list[BoundingBox]) -> BoundingBox:
        """The smallest box spanning every box given."""
        min_v = Vector(
            (
                min(b.min_vertex.x for b in boxes),
                min(b.min_vertex.y for b in boxes),
                min(b.min_vertex.z for b in boxes),
            )
        )
        max_v = Vector(
            (
                max(b.max_vertex.x for b in boxes),
                max(b.max_vertex.y for b in boxes),
                max(b.max_vertex.z for b in boxes),
            )
        )
        return BoundingBox(min_vertex=min_v, max_vertex=max_v, center=(min_v + max_v) / 2)

    @property
    def longest_dim(self) -> float:
        d = self.max_vertex - self.min_vertex
        return max(d.x, d.y, d.z)

    def __and__(self, other: BoundingBox) -> BoundingBox | None:
        min_x = max(self.min_vertex.x, other.min_vertex.x)
        max_x = min(self.max_vertex.x, other.max_vertex.x)
        min_y = max(self.min_vertex.y, other.min_vertex.y)
        max_y = min(self.max_vertex.y, other.max_vertex.y)
        min_z = max(self.min_vertex.z, other.min_vertex.z)
        max_z = min(self.max_vertex.z, other.max_vertex.z)

        if min_x > max_x or min_y > max_y or min_z > max_z:
            return None

        min_v = Vector((min_x, min_y, min_z))
        max_v = Vector((max_x, max_y, max_z))
        return BoundingBox(min_vertex=min_v, max_vertex=max_v, center=(min_v + max_v) / 2)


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
    def anchor_location(self) -> Vector:
        return Vector((self.bbox.center.x, self.bbox.center.y, self.bbox.min_vertex.z))

    @property
    def center_translation(self) -> Vector:
        x, y, z = self.anchor_location
        return Vector((-x, -y, -z))

    @property
    def blender_parts(self) -> list[str]:
        return [p.name for p in self.parts]

    def cluster(self) -> set[LEGOModel]:
        """Group parts into connected components of overlapping bounding boxes, one submodel per component."""
        n = len(self.parts)

        adjacency: list[list[int]] = [[] for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                if (self.parts[i].bbox & self.parts[j].bbox) is None:
                    continue

                if (self.parts[i].mesh & self.parts[j].mesh) is not None:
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

        return {LEGOModel(parts) for parts in components}

    def divide(self) -> tuple[LEGOModel, set[LEGOModel]]:
        """Split the clusters into the submodel worth keeping - the one with the most parts - and the rest."""
        submodels = self.cluster()
        to_keep = max(submodels, key=lambda x: len(x.parts))
        to_remove = submodels - {to_keep}
        return to_keep, to_remove
