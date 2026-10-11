# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownVariableType=false

from __future__ import annotations

import logging
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import numpy.typing as npt

from common.logger import capture_stream_logging_context_manager
from common.streams import silence

with silence():
    import bpy

    import blenderproc as bproc  # pyright: ignore[reportMissingTypeStubs]

from rendering.dataset.model import ModelOutline
from rendering.dataset.scene.elements import install_dust

logger = logging.getLogger(__name__)


@capture_stream_logging_context_manager(dest_logger=logger, scope="BLENDERPROC")
@contextmanager
def blender_model(file: Path) -> Generator[ModelOutline]:
    def _world_points(meshes: list[bproc.types.MeshObject]) -> npt.NDArray[np.float64]:
        points: list[npt.NDArray[np.float64]] = []
        for mesh in meshes:
            # Blender stores coordinates as continuous array
            # [x1, y1, z1, x2, y2, z2, ...], so they need to be rearranged
            vertices = mesh.get_mesh().vertices
            coords = np.empty(len(vertices) * 3)  # pyright: ignore
            vertices.foreach_get("co", coords)  # pyright: ignore
            matrix = np.asarray(mesh.get_local2world_mat(), dtype=np.float64)  # pyright: ignore
            points.append(coords.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3])
        return np.concatenate(points)

    objs = bproc.loader.load_blend(str(file))
    try:
        meshes = [o for o in objs if isinstance(o, bproc.types.MeshObject)]
        install_dust({m.blender_obj for mesh in meshes for m in mesh.get_materials() if m is not None})
        yield ModelOutline.from_points(model_id=file.stem, points=_world_points(meshes))
    finally:
        bproc.object.delete_multiple(objs, remove_all_offspring=True)
        bpy.data.orphans_purge()
