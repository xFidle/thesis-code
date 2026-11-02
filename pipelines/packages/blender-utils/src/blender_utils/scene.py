# type: ignore
import copy
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import cast

from common.streams import silence

with silence():
    import bpy
    from bpy.types import Collection, Object
    from mathutils import Matrix, Vector
    from mathutils.bvhtree import BVHTree

import bmesh
import numpy as np
import numpy.typing as npt

from blender_utils.exceptions import BlenderError
from common.exceptions import reraise_as


@reraise_as(BlenderError)
def create_parentship(parent_world: Iterable[float], children: list[str], name: str = "Parent") -> Object:
    objs = cast(Mapping[str, Object], bpy.data.objects)
    x, y, z = map(float, parent_world)
    parent = cast(Object, bpy.data.objects.new(name=name, object_data=None))
    parent.location = (x, y, z)
    bpy.context.scene.collection.objects.link(parent)

    inverse = Matrix.Translation(Vector((-x, -y, -z)))
    for child in children:
        objs[child].parent = parent
        objs[child].matrix_parent_inverse = inverse

    return parent


@reraise_as(BlenderError)
def set_rotation(name: str, rotation: Sequence[Sequence[float]]) -> None:
    objs = cast(Mapping[str, Object], bpy.data.objects)
    objs[name].rotation_euler = Matrix(rotation).to_euler()


@reraise_as(BlenderError)
def unlink_parent(name: str) -> None:
    objs = cast(Mapping[str, Object], bpy.data.objects)
    child = objs[name]
    world = copy.copy(child.matrix_world)
    child.parent = None
    child.matrix_world = world


@reraise_as(BlenderError)
def flatten_to_scene_collection() -> None:
    scene = bpy.context.scene.collection
    for obj in cast(Sequence[Object], bpy.data.objects):
        for collection in cast(Sequence[Collection], list(obj.users_collection)):
            if collection != scene:
                collection.objects.unlink(obj)
        if obj.name not in cast(Mapping[str, Object], scene.objects):
            scene.objects.link(obj)

    for collection in list(cast(Sequence[Collection], bpy.data.collections)):
        bpy.data.collections.remove(collection)


@reraise_as(BlenderError)
def set_eye_position(eye: Vector, target: Vector) -> None:
    area = next(a for a in bpy.context.screen.areas if a.type == "VIEW_3D")
    rv3d = area.spaces.active.region_3d
    rv3d.view_location = target
    rv3d.view_rotation = (target - eye).to_track_quat("-Z", "Y")
    rv3d.view_distance = (eye - target).length
    rv3d.view_perspective = "PERSP"


@reraise_as(BlenderError)
def remove_object(name: str) -> None:
    objs = cast(Mapping[str, Object], bpy.data.objects)
    to_delete = objs[name]
    bpy.data.objects.remove(to_delete, do_unlink=True)


@reraise_as(BlenderError)
def create_bvh_tree(name: str) -> tuple[BVHTree, npt.NDArray[np.float64]]:
    objs = cast(Mapping[str, Object], bpy.data.objects)
    obj = objs[name]

    local = np.empty(len(obj.data.vertices) * 3)
    obj.data.vertices.foreach_get("co", local)
    matrix = np.array(obj.matrix_world)
    vertices = local.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]

    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bm.transform(obj.matrix_world)
        return BVHTree.FromBMesh(bm), vertices
    finally:
        bm.free()


@reraise_as(BlenderError)
def create_inifinite_floor(name: str = "floor") -> None:
    try:
        mesh = bpy.data.meshes.new(f"{name}-mesh")
        bm = bmesh.new()
        bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=10_000)
        bm.to_mesh(mesh)
        plane = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(plane)
    finally:
        bm.free()


@reraise_as(BlenderError)
def save_scene_as_file(file: Path) -> None:
    bpy.ops.wm.save_as_mainfile(filepath=str(file), check_existing=False)


@reraise_as(BlenderError)
def register_blender_addon(addon: str) -> None:
    bpy.ops.preferences.addon_enable(module=addon)


@reraise_as(BlenderError)
def rescale_shader_values(factor: float, label: str = "Scale") -> None:
    for material in bpy.data.materials:
        if not (material.use_nodes and material.node_tree):
            continue
        for node in material.node_tree.nodes:
            if isinstance(node, bpy.types.ShaderNodeValue) and node.label == label:
                node.outputs[0].default_value *= factor
