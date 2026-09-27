from __future__ import annotations

import logging
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from common.logger import scoped_logger
from common.streams import silence
from renderer.blender_runtime_utils import running_blender_version
from renderer.standardization.config import SharedConfig, StandardizeConfig

with silence():
    from mathutils import Vector

from common.runner import UNFLAGGED
from renderer import blender_scene_utils
from renderer.standardization.loader import FileExtension, get_loader_by_file_extension
from renderer.standardization.models import LEGOModel

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StandardizationPlan:
    """Precomputed standardization of one model: which submodel to keep, which to drop, and how to scale and move it."""

    to_keep: LEGOModel
    to_remove: list[LEGOModel]
    scaling_factor: float
    target_location: Vector

    @classmethod
    def build(cls, cfg: StandardizeConfig, model: LEGOModel) -> StandardizationPlan:
        to_keep, to_remove = model.divide()
        return cls(
            to_keep=to_keep,
            to_remove=sorted(to_remove, key=lambda m: len(m.parts), reverse=True),
            scaling_factor=cfg.scaling_factor(to_keep.bbox),
            target_location=Vector(cfg.target_location),
        )

    @property
    def kept_parts(self) -> int:
        return len(self.to_keep.parts)

    @property
    def total_parts(self) -> int:
        return self.kept_parts + sum(len(m.parts) for m in self.to_remove)

    @property
    def runner_up_parts(self) -> int:
        return max((len(m.parts) for m in self.to_remove), default=0)

    @property
    def is_ambiguous(self) -> bool:
        return self.runner_up_parts * 2 >= self.kept_parts

    @property
    def drops_majority(self) -> bool:
        return self.kept_parts * 2 < self.total_parts

    @property
    def is_suspicious(self) -> bool:
        return self.is_ambiguous or self.drops_majority

    def report(self, set_id: str, level: int = logging.DEBUG) -> None:
        logger.log(
            level,
            f"{set_id!r} splits into {len(self.to_remove) + 1} submodels, "
            f"keeping {self.kept_parts}/{self.total_parts} ({self.kept_parts / self.total_parts:.0%})",
        )

        dims = self.to_keep.bbox.max_vertex - self.to_keep.bbox.min_vertex
        logger.log(
            level,
            f"{set_id!r}: bbox={dims.x:.1f}x{dims.y:.1f}x{dims.z:.1f} anchor={self.to_keep.anchor_location.to_tuple(2)}, "
            f"moving to {self.target_location.to_tuple(2)} and scaling by {self.scaling_factor:.4f}",
        )

        for i, submodel in enumerate(self.to_remove):
            logger.debug(f"Submodel {i} of {set_id!r}: removing {len(submodel.parts)} loose parts")

        if self.is_ambiguous:
            logger.warning(
                f"Ambiguous split for {set_id!r}: runner-up submodel has {self.runner_up_parts} parts vs kept {self.kept_parts}"
            )
        if self.drops_majority:
            logger.warning(
                f"Dropping majority of {set_id!r}: {self.total_parts - self.kept_parts} of {self.total_parts}"
            )


@contextmanager
def _planned(cfg: SharedConfig, input_file: Path) -> Generator[StandardizationPlan]:
    loader = get_loader_by_file_extension(FileExtension(input_file.suffix))
    with loader(cfg).load(input_file) as model:
        plan = StandardizationPlan.build(cfg.standardize_config, model)
        yield plan


def _resolve_output_file(output_dir: Path, blender_version: str, set_id: str) -> Path:
    dir = output_dir / blender_version
    dir.mkdir(exist_ok=True, parents=True)
    file = dir / f"{set_id}.blend"
    return file


@dataclass(frozen=True)
class StandardizeFlags:
    skip_suspicious: bool = True
    overwrite: bool = True


def standardize(cfg: SharedConfig, flags: StandardizeFlags, input_file: Path, output_dir: Path) -> bool:
    """Apply the plan to the scene and save it"""

    set_id = input_file.stem
    version = running_blender_version()
    file = _resolve_output_file(output_dir, version, set_id)

    if not flags.overwrite and (file.exists() and file.is_file()):
        logger.info(f"Skipping standardization for {set_id!r} because converted file {file} already exists")
        return UNFLAGGED

    with _planned(cfg, input_file) as plan:
        if plan.is_suspicious and flags.skip_suspicious:
            logger.warning(f"Skipping standardization for {set_id!r} because 'skip_suspicious' is set")
            return plan.is_suspicious

        plan.report(input_file.stem, logging.DEBUG)
        for submodel in plan.to_remove:
            for part in submodel.blender_parts:
                blender_scene_utils.remove_object(part)

        # After translation/scale LEGOModel no longer holds valid coordinates!
        parent = blender_scene_utils.create_parentship(
            plan.to_keep.anchor_location, plan.to_keep.blender_parts, name=set_id
        )
        parent.location = plan.target_location.to_tuple()
        parent.scale = (cast(Vector, parent.scale) * plan.scaling_factor).to_tuple()
        blender_scene_utils.create_inifinite_floor()

        with silence():
            blender_scene_utils.save_scene_as_file(file)
        logger.info(f"Saved standardized {set_id!r} to {file} using Blender {version}")

    return UNFLAGGED


def dry_run(cfg: SharedConfig, input_file: Path) -> bool:
    """Report the same plan without touching the scene. Returns whether the split looked suspicious."""
    with scoped_logger(logger, "DRY-RUN"), _planned(cfg, input_file) as plan:
        plan.report(input_file.stem, logging.INFO)
        return UNFLAGGED
