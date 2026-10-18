# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownVariableType=false

from __future__ import annotations

import logging
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
from PIL import Image

from common.logger import capture_stream_logging, capture_stream_logging_context_manager
from common.streams import silence

with silence():
    import blenderproc as bproc  # pyright: ignore[reportMissingTypeStubs]

from rendering.dataset.camera import PinholeCamera
from rendering.dataset.config import (
    DustSamplingConfig,
    HDRISamplingConfig,
    LightSamplingConfig,
    PaintSamplingConfig,
    SurfaceSamplingConfig,
)
from rendering.dataset.model import ModelOutline
from rendering.dataset.scene.assets import Library
from rendering.dataset.scene.elements import (
    BackdropPlacement,
    Camera,
    Dust,
    FloorPlacement,
    Lamp,
    Lighting,
    Paint,
    SceneElement,
    Surface,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Scene:
    elements: tuple[SceneElement, ...]

    @classmethod
    def sample(
        cls,
        rng: np.random.Generator,
        lib: Library,
        pinhole_camera: PinholeCamera,
        model: ModelOutline,
        *,
        hdri_cfg: HDRISamplingConfig,
        paint_cfg: PaintSamplingConfig,
        surface_cfg: SurfaceSamplingConfig,
        dust_cfg: DustSamplingConfig,
        light_cfg: LightSamplingConfig,
    ) -> Scene:
        camera = Camera(pinhole_camera, model, lib.focus_point)
        hdri = lib.hdris[rng.integers(len(lib.hdris))]
        lighting = Lighting(hdri, Lighting.HDRIParams.generate_uniformly(rng, hdri_cfg))

        floor = FloorPlacement.covering(lib.floor, pinhole_camera)
        if floor.fills_view():
            background = floor
            group = lib.material_groups[rng.integers(len(lib.material_groups))]
            material = group[rng.integers(len(group))]
            surface = Surface(material, lib.floor, Surface.SurfaceParams.generate_uniformly(rng, surface_cfg))
        else:
            background = BackdropPlacement.facing(lib.backdrop, pinhole_camera)
            surface = Paint(lib.backdrop, Paint.PaintParams.generate_uniformly(rng, paint_cfg))

        dust = Dust(Dust.generate_params_uniformly(rng, dust_cfg))
        lamps = [
            Lamp(lib.point_lights[i], Lamp.LightParams.generate_uniformly(rng, light_cfg), model, rng.random() > 0.5)
            for i, _ in enumerate(lib.point_lights)
        ]
        return cls((camera, lighting, *lamps, background, surface, dust))

    @capture_stream_logging_context_manager(dest_logger=logger, scope="BLENDERPROC")
    @contextmanager
    def apply(self) -> Generator[None]:
        applied: list[SceneElement] = []
        try:
            for element in self.elements:
                element.apply()
                applied.append(element)
            yield
        finally:
            for element in reversed(applied):
                element.revoke()

    @capture_stream_logging(dest_logger=logger, scope="BLENDERPROC")
    def render(self) -> Image.Image:
        bproc.utility.reset_keyframes()
        with self.apply():
            output = bproc.renderer.render()
        return Image.fromarray(output["colors"][0])
