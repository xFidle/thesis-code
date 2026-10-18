# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownVariableType=false
from __future__ import annotations

import functools
import logging
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from common.exceptions import reraise_as
from common.progress import StageProgress
from common.runner import UNFLAGGED
from common.timer import timed
from rendering.dataset.camera import PinholeCamera
from rendering.dataset.config import PipelineConfig
from rendering.dataset.model import ModelOutline
from rendering.dataset.output import DatasetOutput, render_frames
from rendering.dataset.scene import Library, Scene, blender_model
from rendering.exceptions import RenderError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Sample:
    """Single rendering sample of a model: its camera pose and sampled scene environment."""

    index: int
    model: ModelOutline
    pinhole_camera: PinholeCamera
    scene: Scene

    @classmethod
    def create(cls, sample: int, cfg: PipelineConfig, lib: Library, model: ModelOutline) -> Sample:
        """Deterministically sample the camera and environment for the given sample index of the model."""
        c_rng, e_rng = map(np.random.default_rng, np.random.SeedSequence([cfg.seed, int(model.id), sample]).spawn(2))
        azimuth_bin = sample % cfg.camera_sampling.azimuths
        pinhole_camera = PinholeCamera.sample(c_rng, cfg.camera_sampling, model, azimuth_bin, cfg.output.resolution)
        scene = Scene.sample(
            e_rng,
            lib,
            pinhole_camera,
            model,
            hdri_cfg=cfg.hdri_sampling,
            paint_cfg=cfg.paint_sampling,
            surface_cfg=cfg.surface_sampling,
            dust_cfg=cfg.dust_sampling,
            light_cfg=cfg.light_sampling,
        )
        return cls(sample, model, pinhole_camera, scene)

    def render(self) -> Image.Image:
        return self.scene.render()

    def manifest(self, image: Path) -> dict[str, Any]:
        return {
            "model_id": self.model.id,
            "sample": self.index,
            "image": image.name,
            "bbox": self.pinhole_camera.bbox(self.model.hull).manifest(),
            "scene": [element.manifest() for element in self.scene.elements],
        }


def _samples_bar(
    progress: StageProgress | None, label: str, total: int, completed: int
) -> AbstractContextManager[Callable[[], None]]:
    return progress.subtask(label, total, completed) if progress else nullcontext(lambda: None)


@reraise_as(RenderError)
def render(
    file: Path, cfg: PipelineConfig, lib: Library, output: DatasetOutput, resave: bool, progress: StageProgress | None
) -> bool:
    """
    Render frames of one standardized model, resuming after the frames already on disk.
    Any failure ends the whole model as RenderError, so the stage skips it and moves on to the next one.
    """
    model_id = file.stem
    model_output = output.model(model_id)
    rendered = model_output.already_rendered(resave)
    if rendered >= cfg.images:
        logger.info(f"Skipping {model_id!r} because '{rendered}/{cfg.images}' images are already rendered")
        return UNFLAGGED

    with (
        timed() as timer,
        blender_model(file) as model,
        _samples_bar(progress, model_id, cfg.images, rendered) as advance,
    ):
        create = functools.partial(Sample.create, cfg=cfg, lib=lib, model=model)
        render_frames(model_output, create, rendered, cfg.images, advance)

    logger.info(
        f"Rendered {cfg.images - rendered} images of {model_id!r} to {model_output.directory} in {timer.elapsed:.1f}s"
    )
    return UNFLAGGED
