from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from scipy.spatial import ConvexHull

if TYPE_CHECKING:
    import blenderproc as bproc


@dataclass(frozen=True)
class ModelOutline:
    outline: ConvexHull

    @classmethod
    def from_meshes(cls, meshes: list[bproc.types.MeshObject]) -> ModelOutline:
        points = []
        for mesh in meshes:
            # Blender stores coordinates as continuous array
            # [x1, y1, z1, x2, y2, z2, ...], so they need to be rearranged
            vertices = mesh.get_mesh().vertices
            coords = np.empty(len(vertices) * 3)  # pyright: ignore[reportArgumentType]
            vertices.foreach_get("co", coords)  # pyright: ignore[reportAttributeAccessIssue]
            matrix = mesh.get_local2world_mat()
            points.append(coords.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3])
        points = np.concatenate(points)
        return cls(outline=ConvexHull(points))

    @property
    def center(self) -> npt.NDArray[np.float64]:
        return self.outline.points.mean(axis=0)

    @property
    def radius(self) -> np.float64:
        return np.linalg.norm(self.outline.points - self.center, axis=1).max()
