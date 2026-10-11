# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownVariableType=false
from __future__ import annotations

import json
import logging
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from common.logger.routing import capture_stream_logging
from common.streams import silence
from common.timer import timed
from rendering.dataset.model import ModelOutline

with silence():
    import blenderproc as bproc  # pyright: ignore[reportMissingTypeStubs]

from common.exceptions import reraise_as
from common.progress import StageProgress
from common.runner import UNFLAGGED
from rendering.dataset.camera import Camera
from rendering.dataset.config import PipelineConfig
from rendering.dataset.environment import Environment, Library, blender_model
from rendering.exceptions import RenderError

logger = logging.getLogger(__name__)

_SAMPLES_FILE = "samples.jsonl"


@dataclass(frozen=True)
class RenderingFrame:
    """Single rendering sample of a model: its camera pose and sampled scene environment."""

    index: int
    model: ModelOutline
    environment: Environment

    @classmethod
    def get(cls, sample: int, cfg: PipelineConfig, lib: Library, model: ModelOutline) -> RenderingFrame:
        """Deterministically sample the camera and environment for the given sample index of the model."""
        c_rng, e_rng = map(np.random.default_rng, np.random.SeedSequence([cfg.seed, int(model.id), sample]).spawn(2))
        azimuth_bin = sample % cfg.camera_sampling.azimuths
        camera = Camera.sample(c_rng, cfg.camera_sampling, model, azimuth_bin, cfg.output.resolution)
        environment = lib.sample(e_rng, camera, hdri_cfg=cfg.hdri_sampling, paint_cfg=cfg.paint_sampling)
        return cls(index=sample, model=model, environment=environment)

    @reraise_as(RenderError)
    @capture_stream_logging(dest_logger=logger, scope="BLENDERPROC")
    def render(self) -> Image.Image:
        """Render the frame's scene from its camera pose and return the resulting image."""
        bproc.utility.reset_keyframes()
        bproc.camera.add_camera_pose(self.environment.camera.transformation_matrix)
        bproc.camera.set_intrinsics_from_blender_params(lens=self.environment.camera.params.fov_longer_side, lens_unit="FOV")
        with self.environment.apply():
            output = bproc.renderer.render()
        return Image.fromarray(output["colors"][0])

    def manifest(self, image: Path) -> dict[str, Any]:
        return {
            "model_id": self.model.id,
            "sample": self.index,
            "image": image.name,
            "bbox": self.environment.camera.bbox(self.model.hull).manifest(),
            "camera": self.environment.camera.manifest(),
            "environment": [element.manifest() for element in self.environment.elements],
        }


def _samples_bar(
    progress: StageProgress | None, label: str, total: int, completed: int
) -> AbstractContextManager[Callable[[], None]]:
    return progress.subtask(label, total, completed) if progress else nullcontext(lambda: None)


@reraise_as(RenderError)
def render(
    file: Path, cfg: PipelineConfig, lib: Library, output_dir: Path, resave: bool, progress: StageProgress | None
) -> bool:
    """
    Render frames of one standardized model, resuming after the frames already on disk.
    Any failure ends the whole model as RenderError, so the stage skips it and moves on to the next one.
    """
    model_id = file.stem
    model_dir = output_dir / model_id
    samples_file = model_dir / _SAMPLES_FILE

    rendered = 0 if resave else (samples_file.read_text().count("\n") if samples_file.exists() else 0)
    if rendered == cfg.images:
        logger.info(
            f"Skipping {model_id!r} because '{rendered}/{cfg.images}' images are already rendered in {model_dir} with the same manifest"
        )
        return UNFLAGGED

    model_dir.mkdir(exist_ok=True, parents=True)
    with (
        timed() as timer,
        blender_model(file) as model,
        open(samples_file, "w" if resave else "a") as samples,
        _samples_bar(progress, model_id, cfg.images, rendered) as advance,
    ):
        for i in range(rendered, cfg.images):
            frame = RenderingFrame.get(i, cfg, lib, model)
            image = frame.render()
            img_path = model_dir / f"{i:04d}.png"
            image.save(img_path)
            samples.write(json.dumps(frame.manifest(img_path)) + "\n")
            advance()

    logger.info(f"Rendered {cfg.images - rendered} images of {model_id!r} to {model_dir} in {timer.elapsed:.1f}s")
    return UNFLAGGED
