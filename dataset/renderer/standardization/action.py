from __future__ import annotations

import logging
import tomllib
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

from mathutils import Vector

from common.logger import scoped_logger
from renderer.blender_utils import BlenderUtils
from renderer.standardization.loader import FileExtension, get_loader_by_file_extension
from renderer.standardization.models import BoundingBox, LEGOModel

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StandardizeConfig:
    target_size: float = 5
    target_location: Vector = field(default_factory=lambda: Vector((0, 0, 0)))

    @property
    def eye_location(self) -> Vector:
        ts = self.target_size * 2
        return Vector((ts, ts, ts))

    def scaling_factor(self, bbox: BoundingBox) -> float:
        box_size = bbox.longest_dim
        return self.target_size / box_size

    @classmethod
    def from_toml(cls, path: Path) -> StandardizeConfig:
        with open(path, "rb") as file_handle:
            data = tomllib.load(file_handle)
            target_size = data["standardization"]["target_size"]
            target_location = Vector(data["standardization"]["target_location"])
            return cls(target_size, target_location)


@dataclass(frozen=True)
class StandardizationPlan:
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
            target_location=cfg.target_location,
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
        # Two comparable submodels mean 'divide' had no clear winner and may have kept the wrong one
        return self.runner_up_parts * 2 >= self.kept_parts

    @property
    def drops_majority(self) -> bool:
        return self.kept_parts * 2 < self.total_parts

    @property
    def is_suspicious(self) -> bool:
        return self.is_ambiguous or self.drops_majority

    def report(self, level: int = logging.DEBUG) -> None:
        logger.log(
            level,
            f"{self.total_parts} parts split into {len(self.to_remove) + 1} submodels, "
            f"keeping {self.kept_parts} ({self.kept_parts / self.total_parts:.0%})",
        )

        dims = self.to_keep.bbox.max_vertex - self.to_keep.bbox.min_vertex
        logger.log(
            level,
            f"Kept: bbox={dims.x:.1f}x{dims.y:.1f}x{dims.z:.1f} anchor={self.to_keep.anchor_location.to_tuple(2)}, "
            f"moving to {self.target_location.to_tuple(2)} and scaling by {self.scaling_factor:.4f}",
        )

        for submodel in self.to_remove:
            d = submodel.bbox.max_vertex - submodel.bbox.min_vertex
            logger.log(
                level,
                f"Removing {len(submodel.parts)} parts, bbox={d.x:.1f}x{d.y:.1f}x{d.z:.1f}, "
                f"first={submodel.blender_parts[:3]}",
            )

        if self.is_ambiguous:
            logger.warning(
                f"Ambiguous split: runner-up submodel has {self.runner_up_parts} parts vs kept {self.kept_parts}"
            )
        if self.drops_majority:
            logger.warning(f"Dropping majority of model: {self.total_parts - self.kept_parts} of {self.total_parts}")


@contextmanager
def _planned(cfg: StandardizeConfig, input_file: Path, level: int) -> Generator[StandardizationPlan]:
    loader = get_loader_by_file_extension(FileExtension(input_file.suffix))
    logger.debug(f"Processing {input_file.stem!r} with {loader.__name__}")

    with loader().load(input_file) as model:
        plan = StandardizationPlan.build(cfg, model)
        plan.report(level)
        yield plan


def standardize(cfg: StandardizeConfig, input_file: Path, output_dir: Path) -> bool:
    """Apply the plan to the scene and save it. Returns whether the split looked suspicious."""
    with _planned(cfg, input_file, logging.DEBUG) as plan:
        for submodel in plan.to_remove:
            for part in submodel.blender_parts:
                BlenderUtils.remove_object(part)

        # After translation/scale LEGOModel no longer holds valid coordinates!
        parent = BlenderUtils.create_parentship(plan.to_keep.anchor_location, plan.to_keep.blender_parts)
        parent.location = plan.target_location.to_tuple()
        parent.scale = (cast(Vector, parent.scale) * plan.scaling_factor).to_tuple()

        BlenderUtils.set_eye_position(cfg.eye_location, plan.target_location)

        output_file = output_dir / f"{input_file.stem}.blend"
        BlenderUtils.save_scene_as_file(output_file)
        logger.debug(f"Saved standardized {input_file.stem!r} to {output_file}")

        return plan.is_suspicious


def dry_run(cfg: StandardizeConfig, input_file: Path) -> bool:
    """Report the same plan without touching the scene. Returns whether the split looked suspicious."""
    with scoped_logger(logger, "DRY-RUN"), _planned(cfg, input_file, logging.INFO) as plan:
        return plan.is_suspicious
