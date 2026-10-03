from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import bpy
import numpy as np
import numpy.typing as npt
from scipy.spatial import ConvexHull

import blenderproc as bproc


@contextmanager
def model(file: Path) -> Iterator[ModelOutline]:
    objs = bproc.loader.load_blend(str(file))
    try:
        yield ModelOutline.from_meshes([o for o in objs if isinstance(o, bproc.types.MeshObject)])
    finally:
        bproc.object.delete_multiple(objs, remove_all_offspring=True)
        # Free mesh/material data left behind by the deleted model
        bpy.data.orphans_purge(do_recursive=True)  # pyright: ignore[reportCallIssue]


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
