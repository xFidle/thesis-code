import sys
from collections.abc import Generator
from contextlib import contextmanager

from common.streams import silence
from preprocessing import SYS_PATH_WITHOUT_BLENDER


def running_blender_version() -> str:
    with silence():
        import bpy

    major, minor, patch = bpy.app.version
    return f"{major}.{minor}.{patch}"


@contextmanager
def path_without_bpy() -> Generator[None]:
    original = sys.path
    sys.path[:] = SYS_PATH_WITHOUT_BLENDER
    try:
        yield
    finally:
        sys.path = original
