from __future__ import annotations

import logging
import subprocess
from pathlib import Path

from renderer.exceptions import BlenderError

logger = logging.getLogger(__name__)

# Runs inside the older Blender, which already opened the source as a positional argument.
# The destination arrives through argv so no path ever has to be quoted into the source.
_RESAVE = (
    "import sys, bpy; "
    "bpy.ops.wm.save_as_mainfile(filepath=sys.argv[sys.argv.index('--') + 1], compress=True, check_existing=False)"
)


def resave_with(blender_executable: Path, source: Path, destination: Path) -> None:
    """Open 'source' in the given Blender instance and write it back out as 'destination'."""
    blender = str(blender_executable)
    background = ("--background", str(source))
    startup = "--factory-startup"
    exit_code = ("--python-exit-code", "1")
    expr = ("--python-expr", _RESAVE)
    dest = ("--", str(destination))

    try:
        result = subprocess.run(
            [blender, *background, startup, *exit_code, *expr, *dest], check=False, capture_output=True, text=True
        )
    except (FileNotFoundError, PermissionError) as e:
        raise BlenderError(f"{source.name}: {blender_executable.name} could not be run: {e}") from e

    logger.debug(result.stdout)

    # Blender's own output is not captured, so it has already reached the terminal by now.
    if result.returncode != 0:
        raise BlenderError(f"{source.name}: {blender_executable.name} exited {result.returncode}")

    if not destination.exists():
        raise BlenderError(f"{source.name}: {blender_executable.name} reported success but wrote nothing")
