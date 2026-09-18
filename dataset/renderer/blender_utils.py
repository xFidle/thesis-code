# type: ignore
import copy
import functools
import logging
import sys
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import cast

from common.logger import silence

with silence():
    import bmesh
    import bpy
    from bpy.types import Collection, Object
    from mathutils import Matrix, Vector
    from mathutils.bvhtree import BVHTree


from common.logger import capture_messages_from_stream, scoped_logger
from renderer import SYS_PATH_WITHOUT_BLENDER
from renderer.exceptions import catch_blender_exception


class BlenderUtils:
    @staticmethod
    @catch_blender_exception
    def create_parentship(parent_world: Vector, children: list[str], name: str = "Parent") -> Object:
        objs = cast(Mapping[str, Object], bpy.data.objects)
        x, y, z = parent_world.to_tuple()
        parent = cast(Object, bpy.data.objects.new(name=name, object_data=None))
        parent.location = (x, y, z)
        bpy.context.scene.collection.objects.link(parent)

        inverse = Matrix.Translation(Vector((-x, -y, -z)))
        for child in children:
            objs[child].parent = parent
            objs[child].matrix_parent_inverse = inverse

        return parent

    @staticmethod
    @catch_blender_exception
    def unlink_parent(name: str) -> None:
        objs = cast(Mapping[str, Object], bpy.data.objects)
        child = objs[name]
        world = copy.copy(child.matrix_world)
        child.parent = None
        child.matrix_world = world

    @staticmethod
    @catch_blender_exception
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

    @staticmethod
    @catch_blender_exception
    def set_eye_position(eye: Vector, target: Vector) -> None:
        area = next(a for a in bpy.context.screen.areas if a.type == "VIEW_3D")
        rv3d = area.spaces.active.region_3d
        rv3d.view_location = target
        rv3d.view_rotation = (target - eye).to_track_quat("-Z", "Y")
        rv3d.view_distance = (eye - target).length
        rv3d.view_perspective = "PERSP"

    @staticmethod
    @catch_blender_exception
    def remove_object(name: str) -> None:
        objs = cast(Mapping[str, Object], bpy.data.objects)
        to_delete = objs[name]
        bpy.data.objects.remove(to_delete, do_unlink=True)

    @staticmethod
    @catch_blender_exception
    def create_bvh_tree(name: str) -> BVHTree:
        bm = bmesh.new()
        try:
            objs = cast(Mapping[str, Object], bpy.data.objects)
            obj = objs[name]
            bm.from_mesh(obj.data)
            bm.transform(obj.matrix_world)
            return BVHTree.FromBMesh(bm)
        finally:
            bm.free()

    @staticmethod
    @catch_blender_exception
    def save_scene_as_file(file: Path) -> None:
        bpy.ops.wm.save_as_mainfile(filepath=str(file), check_existing=True)

    @staticmethod
    @catch_blender_exception
    def register_blender_addon(addon: str) -> None:
        bpy.ops.preferences.addon_enable(module=addon)


@contextmanager
def path_without_bpy() -> Generator[None]:
    original = sys.path
    sys.path[:] = SYS_PATH_WITHOUT_BLENDER
    try:
        yield
    finally:
        sys.path = original


def capture_blender_extension_logging[**P, R](
    dest_logger: logging.Logger, regex: str, level: str = "DEBUG"
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    def factory(func: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(func)
        def inner(*args: P.args, **kwargs: P.kwargs) -> R:
            with (
                scoped_logger(dest_logger, "BLENDER"),
                capture_messages_from_stream(regex, dest_logger, level),
            ):
                return func(*args, **kwargs)

        return inner

    return factory
