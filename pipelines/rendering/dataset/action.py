# type: ignore
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from common.streams import silence

with silence():
    import blenderproc as bproc  # pyright: ignore[reportMissingTypeStubs]

from common.exceptions import reraise_as
from common.runner import UNFLAGGED
from rendering.dataset.camera import Camera
from rendering.dataset.config import PipelineConfig
from rendering.dataset.environment import FrameContext, Library, lego_model
from rendering.exceptions import RenderError

logger = logging.getLogger(__name__)

SAMPLES_FILE = "samples.jsonl"


def _rendered_count(samples_file: Path) -> int:
    if not samples_file.exists():
        return 0
    return samples_file.read_text().count("\n")


@reraise_as(RenderError)
def render(file: Path, cfg: PipelineConfig, lib: Library, output_dir: Path, overwrite: bool) -> bool:
    """Render 'cfg.images' frames of one standardized model, resuming after the frames already on disk."""
    model_id = int(file.stem)
    model_dir = output_dir / str(model_id)
    samples_file = model_dir / SAMPLES_FILE

    rendered = 0 if overwrite else _rendered_count(samples_file)
    if rendered >= cfg.images:
        logger.info(f"Skipping {model_id!r} because {rendered} images are already rendered in {model_dir}")
        return UNFLAGGED

    model_dir.mkdir(exist_ok=True, parents=True)
    with lego_model(file) as outline, open(samples_file, "w" if overwrite else "a") as samples:
        for i in range(rendered, cfg.images):
            camera_rng, environment_rng = map(
                np.random.default_rng, np.random.SeedSequence([cfg.seed, model_id, i]).spawn(2)
            )

            bproc.utility.reset_keyframes()
            azimuth_bin = i % cfg.camera_position.azimuths
            camera = Camera.sample(camera_rng, cfg.camera_position, outline, bproc.camera.get_fov(), azimuth_bin)
            bproc.camera.add_camera_pose(camera.transformation_matrix)

            spec = lib.sample(environment_rng, FrameContext(camera))
            with spec.apply(), silence():
                data = bproc.renderer.render()

            image = model_dir / f"{i:04d}.png"
            Image.fromarray(data["colors"][0]).save(image)

            row: dict[str, Any] = {
                "set_id": model_id,
                "sample": i,
                "image": image.name,
                "bbox": camera.bbox(outline.hull).manifest(),
            } | spec.manifest()
            samples.write(json.dumps(row) + "\n")
            logger.debug(f"Rendered {image}")

    logger.info(f"Rendered {cfg.images - rendered} images of {model_id!r} to {model_dir}")
    return UNFLAGGED
