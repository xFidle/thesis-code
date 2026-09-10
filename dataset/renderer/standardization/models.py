from __future__ import annotations

from dataclasses import dataclass
from typing import cast

from mathutils import Matrix, Vector

# This should be independent from blender envirionemt


@dataclass(frozen=True)
class BoundingBox:
    min_vertex: Vector
    max_vertex: Vector
    center: Vector

    @classmethod
    def from_corners(cls, object_corners: list[Vector], world_matrix: Matrix) -> BoundingBox:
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


@dataclass(frozen=True)
class LEGOPart:
    name: str
    bbox: BoundingBox


@dataclass(frozen=True)
class LEGOModel:
    parts: list[LEGOPart]

    @property
    def center(self) -> Vector:
        return Vector([0, 0, 0])

    def translation_vector(self) -> Vector:
        return Vector([0, 0, 0])

    def cluster(self) -> list[LEGOModel]:
        return []


# in one blender session
# load -> cluster -> center -> transform? -> save_to_file -> destroy

# związać pivotem w centrum i przesunąć o pivota o jeden wektor? tak byłoby najprościej
# blender (loader) -> domain (models) -> blender (main)
# w taki sposób łatwiej testowalne bez mockowania blendera w jakikolwiek sposób i guess
