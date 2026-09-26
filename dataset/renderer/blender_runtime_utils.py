import functools
import logging
import re
import subprocess
import sys
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path

from common.logger import scoped_logger
from common.streams import capture_messages_from_stream, silence
from renderer import SYS_PATH_WITHOUT_BLENDER
from renderer.exceptions import BlenderError


def blender_version(blender_executable: Path) -> str:
    """Version another Blender install reports, e.g. '4.5.14'."""
    regexp = re.compile(r"Blender\s+(\d+\.\d+(?:\.\d+)?)")
    try:
        result = subprocess.run([str(blender_executable), "--version"], capture_output=True, text=True, check=False)
    except (FileNotFoundError, PermissionError) as e:
        raise BlenderError(f"Blender executable {blender_executable} could not be run: {e}") from e

    if result.returncode != 0:
        raise BlenderError(f"Blender executable {blender_executable} exited {result.returncode}")

    rmatch = regexp.search(result.stdout)
    if not rmatch:
        raise BlenderError(f"Version for blender executable {blender_executable} couldn't be resolved")
    return rmatch.group(1)


def running_blender_version() -> str:
    """Version of the Blender this process embeds through 'bpy'."""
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
