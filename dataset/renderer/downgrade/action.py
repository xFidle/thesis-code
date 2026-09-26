from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from common.runner import UNFLAGGED
from renderer.downgrade.resave import resave_with
from renderer.exceptions import BlenderError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DowngradeFlags:
    overwrite: bool = True


def downgrade(flags: DowngradeFlags, blender: Path, version: str, input_file: Path, output_dir: Path) -> bool:
    """Resave one .blend with an older Blender, keeping the layout standardization writes."""
    set_id = input_file.stem
    dir = output_dir / version
    dir.mkdir(exist_ok=True, parents=True)
    file = dir / f"{set_id}.blend"

    if file.resolve() == input_file.resolve():
        raise BlenderError(f"Downgrade for {set_id!r} would overwrite its own source {input_file}")

    if not flags.overwrite and file.is_file():
        logger.info(f"Skipping downgrade for {set_id!r} because resaved file {file} already exists")
        return UNFLAGGED

    resave_with(blender, input_file, file)
    logger.info(f"Resaved {set_id!r} from Blender {input_file.parent.name} to {file} using Blender {version}")
    return UNFLAGGED
