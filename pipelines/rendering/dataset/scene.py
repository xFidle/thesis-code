# pyright: basic
from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import bpy
import numpy as np
import numpy.typing as npt

import blenderproc as bproc
from rendering.dataset.model import ModelOutline


@contextmanager
def model(file: Path) -> Generator[ModelOutline]:
    objs = bproc.loader.load_blend(str(file))
    try:
        meshes = [o for o in objs if isinstance(o, bproc.types.MeshObject)]
        yield ModelOutline.from_points(_world_points(meshes))
    finally:
        bproc.object.delete_multiple(objs, remove_all_offspring=True)
        # Free mesh/material data left behind by the deleted model
        bpy.data.orphans_purge(do_recursive=True)  # pyright: ignore[reportCallIssue]


def _world_points(meshes: list[bproc.types.MeshObject]) -> npt.NDArray[np.float64]:
    points = []
    for mesh in meshes:
        # Blender stores coordinates as continuous array
        # [x1, y1, z1, x2, y2, z2, ...], so they need to be rearranged
        vertices = mesh.get_mesh().vertices
        coords = np.empty(len(vertices) * 3)  # pyright: ignore[reportArgumentType]
        vertices.foreach_get("co", coords)  # pyright: ignore[reportAttributeAccessIssue]
        matrix = mesh.get_local2world_mat()
        points.append(coords.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3])
    return np.concatenate(points)
