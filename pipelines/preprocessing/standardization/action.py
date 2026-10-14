from __future__ import annotations

import logging
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from common.logger import scoped_logger
from common.runner import UNFLAGGED
from common.streams import silence
from preprocessing import blender_scene_utils
from preprocessing.blender_runtime_utils import running_blender_version
from preprocessing.exceptions import BlenderError
from preprocessing.standardization.config import SharedConfig, StandardizeConfig
from preprocessing.standardization.loader import FileExtension, get_loader_by_file_extension
from preprocessing.standardization.models import LEGOModel, Vec3

logger = logging.getLogger(__name__)


SEPARATOR = "_"


@dataclass(frozen=True)
class StandardizationPlan:
    """
    Precomputed standardization of one set: which builds to keep, each saved on its own, which loose parts to drop,
    and how to scale and move every build.
    """

    set_id: str
    builds: list[LEGOModel]
    to_remove: list[LEGOModel]
    cfg: StandardizeConfig

    @classmethod
    def build(cls, cfg: StandardizeConfig, set_id: str, model: LEGOModel) -> StandardizationPlan:
        kept, to_remove = model.divide(cfg.touch_margin, cfg.keep_ratio)
        builds = sorted(kept, key=lambda m: (-len(m.parts), min(m.blender_parts)))
        return cls(
            set_id=set_id,
            builds=builds,
            to_remove=sorted(to_remove, key=lambda m: len(m.parts), reverse=True),
            cfg=cfg,
        )

    @property
    def target_location(self) -> Vec3:
        return np.array(self.cfg.target_location, dtype=np.float64)

    def model_id(self, index: int) -> str:
        return self.set_id if len(self.builds) == 1 else f"{self.set_id}{SEPARATOR}{index}"

    @property
    def kept_parts(self) -> int:
        return sum(len(m.parts) for m in self.builds)

    @property
    def total_parts(self) -> int:
        return self.kept_parts + sum(len(m.parts) for m in self.to_remove)

    @property
    def drops_majority(self) -> bool:
        return self.kept_parts * 2 < self.total_parts

    @property
    def is_suspicious(self) -> bool:
        return self.drops_majority

    def report(self, level: int = logging.DEBUG) -> None:
        logger.log(
            level,
            f"{self.set_id!r} splits into {len(self.builds) + len(self.to_remove)} submodels, "
            f"keeping {len(self.builds)} with {self.kept_parts}/{self.total_parts} parts "
            f"({self.kept_parts / self.total_parts:.0%})",
        )

        target = tuple(np.round(self.target_location, 2).tolist())
        for i, build in enumerate(self.builds):
            dims = "x".join(f"{d:.1f}" for d in build.bbox.dimensions)
            anchor = tuple(np.round(build.anchor_location, 2).tolist())
            logger.log(
                level,
                f"{self.model_id(i)!r}: {len(build.parts)} parts, bbox={dims} anchor={anchor}, "
                f"moving to {target} and scaling by {self.cfg.scaling_factor(build.bbox):.4f}",
            )

        for i, submodel in enumerate(self.to_remove):
            logger.debug(f"Submodel {i} of {self.set_id!r}: removing {len(submodel.parts)} loose parts")

        if self.drops_majority:
            logger.warning(
                f"Dropping majority of {self.set_id!r}: {self.total_parts - self.kept_parts} of {self.total_parts}"
            )


@contextmanager
def _loaded(cfg: SharedConfig, input_file: Path) -> Generator[LEGOModel]:
    loader = get_loader_by_file_extension(FileExtension(input_file.suffix))
    with loader(cfg).load(input_file) as model:
        yield model


@contextmanager
def _planned(cfg: SharedConfig, input_file: Path) -> Generator[StandardizationPlan]:
    with _loaded(cfg, input_file) as model:
        yield StandardizationPlan.build(cfg.standardize_config, input_file.stem, model)


def _output_dir(output_dir: Path, blender_version: str) -> Path:
    dir = output_dir / blender_version
    dir.mkdir(exist_ok=True, parents=True)
    return dir


def _existing_outputs(dir: Path, set_id: str) -> list[Path]:
    """Every file standardization wrote for the set before - the whole set or its separate builds."""
    return [f for f in [dir / f"{set_id}.blend", *dir.glob(f"{set_id}{SEPARATOR}*.blend")] if f.is_file()]


def _save_build(plan: StandardizationPlan, index: int, model: LEGOModel, dir: Path, version: str) -> None:
    """Strip the scene down to one build, center and scale it, and save it under its own model id."""
    build_names = set(plan.builds[index].blender_parts)
    for part in model.blender_parts:
        if part not in build_names:
            blender_scene_utils.remove_object(part)
    build = LEGOModel([p for p in model.parts if p.name in build_names])
    if len(build.parts) != len(build_names):
        raise BlenderError(f"Re-import of {plan.set_id!r} lost parts of build {index}, part names are not stable")

    # After translation/scale LEGOModel no longer holds valid coordinates!
    model_id = plan.model_id(index)
    parent = blender_scene_utils.create_parentship(build.anchor_location, build.blender_parts, name=model_id)
    parent.location = tuple(plan.target_location.tolist())
    parent.scale = tuple((np.array(parent.scale) * plan.cfg.scaling_factor(build.bbox)).tolist())

    file = dir / f"{model_id}.blend"
    with silence():
        blender_scene_utils.save_scene_as_file(file)
    logger.info(f"Saved standardized {model_id!r} to {file} using Blender {version}")


@dataclass(frozen=True)
class StandardizeFlags:
    skip_suspicious: bool = True
    overwrite: bool = True


def standardize(cfg: SharedConfig, flags: StandardizeFlags, input_file: Path, output_dir: Path) -> bool:
    """Apply the plan to the scene and save every kept build to its own file"""

    set_id = input_file.stem
    version = running_blender_version()
    dir = _output_dir(output_dir, version)

    existing = _existing_outputs(dir, set_id)
    if not flags.overwrite and existing:
        logger.info(f"Skipping standardization for {set_id!r} because converted files {existing} already exist")
        return UNFLAGGED

    with _loaded(cfg, input_file) as model:
        plan = StandardizationPlan.build(cfg.standardize_config, set_id, model)
        if plan.is_suspicious and flags.skip_suspicious:
            logger.warning(f"Skipping standardization for {set_id!r} because 'skip_suspicious' is set")
            return plan.is_suspicious

        plan.report(logging.DEBUG)
        # Outputs of an earlier run may be split differently, so none of them may survive next to the new ones
        for file in existing:
            file.unlink()
        _save_build(plan, 0, model, dir, version)

    # Saving a build strips the scene, so every further build starts again from a fresh import
    for index in range(1, len(plan.builds)):
        with _loaded(cfg, input_file) as model:
            _save_build(plan, index, model, dir, version)

    return UNFLAGGED


def dry_run(cfg: SharedConfig, input_file: Path) -> bool:
    """Report the same plan without touching the scene. Returns whether the split looked suspicious."""
    with scoped_logger(logger, "DRY-RUN"), _planned(cfg, input_file) as plan:
        plan.report(logging.INFO)
        return UNFLAGGED
