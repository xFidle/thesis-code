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
from preprocessing.standardization.models import BoundingBox, LEGOModel, RestingPose, Vec3

logger = logging.getLogger(__name__)


SEPARATOR = "_"


@dataclass(frozen=True)
class StandardizationPlan:
    """
    Precomputed standardization of one set: which builds to keep, each saved on its own, which loose parts to drop,
    and how to scale and move every build.
    """

    @dataclass(frozen=True)
    class ModelToKeep:
        model: LEGOModel
        pose: RestingPose
        up_agreement: float

        @property
        def posed_bbox(self) -> BoundingBox:
            return self.model.posed_bbox(self.pose.rotation)

        def scaling_factor(self, cfg: StandardizeConfig) -> float:
            return cfg.scaling_factor(self.posed_bbox)

    set_id: str
    to_keep: list[ModelToKeep]
    to_remove: list[LEGOModel]
    cfg: StandardizeConfig

    @classmethod
    def build(cls, cfg: StandardizeConfig, set_id: str, mpd: LEGOModel) -> StandardizationPlan:
        """Build standarization plan by dividing into submodels and calculating necessary properties."""
        to_keep, to_remove = mpd.divide(cfg.touch_margin, cfg.keep_ratio)
        keep_orientation = set_id in cfg.keep_orientation
        to_keep_: list[StandardizationPlan.ModelToKeep] = []
        for submodel in sorted(to_keep, key=lambda m: len(m.parts), reverse=True):
            up, agreement = submodel.up
            up = up if agreement >= cfg.min_up_agreement else np.array([0.0, 0.0, 1.0])
            pose = RestingPose(np.eye(3), 1.0, up[2]) if keep_orientation else submodel.resting_pose(up)
            to_keep_.append(StandardizationPlan.ModelToKeep(submodel, pose, agreement))
        return cls(
            set_id=set_id,
            to_keep=to_keep_,
            to_remove=sorted(to_remove, key=lambda m: len(m.parts), reverse=True),
            cfg=cfg,
        )

    def submodel_id(self, idx: int) -> str:
        return self.set_id if len(self.to_keep) == 1 else f"{self.set_id}{SEPARATOR}{idx}"

    @property
    def target_location(self) -> Vec3:
        """Location derived from config to which standardized models will be eventually moved."""
        return np.array(self.cfg.target_location)

    @property
    def kept_parts(self) -> int:
        """Count of parts that create kept models."""
        return sum(len(m.model.parts) for m in self.to_keep)

    @property
    def total_parts(self) -> int:
        """Total count defining how many parts are in total, in each submodel, removed and kept."""
        return self.kept_parts + sum(len(m.parts) for m in self.to_remove)

    @property
    def drops_majority(self) -> bool:
        """Checks if division rules drop more than 50% of all parts."""
        return self.kept_parts * 2 < self.total_parts

    @property
    def is_suspicious(self) -> bool:
        """Checks if submodel `is_suspicious` -  drops majority of parts."""
        return self.drops_majority

    def report(self, level: int = logging.DEBUG) -> None:
        """Report describing what was established in plan."""
        logger.log(
            level,
            f"{self.set_id!r} splits into {len(self.to_keep) + len(self.to_remove)} submodels, "
            f"keeping {len(self.to_keep)} with {self.kept_parts}/{self.total_parts} parts "
            f"({self.kept_parts / self.total_parts:.0%})",
        )

        if self.set_id in self.cfg.keep_orientation:
            logger.log(level, f"{self.set_id!r} keeps its imported orientation, no rotation applied")

        target = tuple(np.round(self.target_location, 2).tolist())
        for i, model_to_keep in enumerate(self.to_keep):
            model_id = self.submodel_id(i)
            dims = "x".join(f"{d:.1f}" for d in model_to_keep.posed_bbox.dimensions)
            logger.log(
                level,
                f"{model_id!r}: {len(model_to_keep.model.parts)} parts, bbox={dims}, tilted {model_to_keep.pose.tilt:.1f} deg to rest "
                f"(uprightness {model_to_keep.pose.uprightness:.2f}, up agreement {model_to_keep.up_agreement:.2f}), "
                f"moving to {target} and scaling by {model_to_keep.scaling_factor(self.cfg):.4f}",
            )

            if model_to_keep.up_agreement < self.cfg.min_up_agreement:
                logger.warning(
                    f"{model_id!r}: parts barely agree on up ({model_to_keep.up_agreement:.2f}), keeping the authored up"
                )
            if model_to_keep.pose.uprightness < 0.7:
                logger.warning(
                    f"{model_id!r}: no stable pose stands it upright (uprightness {model_to_keep.pose.uprightness:.2f})"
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
    return [f for f in [dir / f"{set_id}.blend", *dir.glob(f"{set_id}{SEPARATOR}*.blend")] if f.is_file()]


def _save_build(plan: StandardizationPlan, submodel_index: int, mpd: LEGOModel, dir: Path, version: str) -> None:
    submodel, submodel_id = plan.to_keep[submodel_index], plan.submodel_id(submodel_index)

    build_names = set(submodel.model.blender_parts)
    for part in mpd.blender_parts:
        if part not in build_names:
            blender_scene_utils.remove_object(part)

    build = LEGOModel([p for p in mpd.parts if p.name in build_names])
    if len(build.parts) != len(build_names):
        raise BlenderError(
            f"Re-import of {plan.set_id!r} lost parts of build {submodel_index}, part names are not stable"
        )

    bbox, scale, rotation = submodel.posed_bbox, submodel.scaling_factor(plan.cfg), submodel.pose.rotation
    anchor = rotation.T @ np.array([*bbox.center[:2], bbox.min_vertex[2]])
    parent = blender_scene_utils.create_parentship(anchor, build.blender_parts, name=submodel_id)
    blender_scene_utils.set_rotation(submodel_id, rotation.tolist())
    parent.scale = (np.array(parent.scale) * scale).tolist()
    parent.location = plan.target_location.tolist()

    file = dir / f"{submodel_id}.blend"
    with silence():
        blender_scene_utils.save_scene_as_file(file)
    logger.info(f"Saved standardized {submodel_id!r} to {file} using Blender {version}")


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
        logger.info(
            f"Skipping standardization for {set_id!r} because converted files {', '.join([str(e) for e in existing])} already exist"
        )
        return UNFLAGGED

    with _loaded(cfg, input_file) as model:
        plan = StandardizationPlan.build(cfg.standardize_config, set_id, model)
        if plan.is_suspicious and flags.skip_suspicious:
            logger.warning(f"Skipping standardization for {set_id!r} because 'skip_suspicious' is set")
            return plan.is_suspicious

        plan.report(logging.DEBUG)
        for file in existing:
            file.unlink()
        _save_build(plan, 0, model, dir, version)

    for index in range(1, len(plan.to_keep)):
        with _loaded(cfg, input_file) as model:
            _save_build(plan, index, model, dir, version)

    return UNFLAGGED


def dry_run(cfg: SharedConfig, input_file: Path) -> bool:
    """Report the same plan without touching the scene. Returns whether the split looked suspicious."""
    with scoped_logger(logger, "DRY-RUN"), _planned(cfg, input_file) as plan:
        plan.report(logging.INFO)
        return UNFLAGGED
