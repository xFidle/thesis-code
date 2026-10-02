from __future__ import annotations

from pathlib import Path
from typing import Annotated

import numpy as np
import typer

import blenderproc as bproc
from renderer.camera import Camera
from renderer.config import PipelineConfig
from renderer.environment import BackgroundContext, Environment, Library
from renderer.model import ModelOutline

app = typer.Typer(
    name="render",
    help="Run rendering pipeline to generate dataset",
)
ModelFile = Annotated[
    Path,
    typer.Option(
        "--scene",
        "-s",
        help="Standardized blender scene holding LEGO model",
        metavar="<file>",
        exists=True,
        dir_okay=False,
        file_okay=True,
    ),
]
ConfigFile = Annotated[
    Path,
    typer.Option(
        "--config",
        "-c",
        help="File holding the .toml config for standardization",
        metavar="<file>",
        exists=True,
        dir_okay=False,
        file_okay=True,
    ),
]
OutputDir = Annotated[
    Path,
    typer.Option(
        "--output-dir",
        "-o",
        help="Output dir where dataset should be saved",
        metavar="<directory>",
        exists=True,
        dir_okay=True,
        file_okay=False,
    ),
]


@app.command()
def render(model_file: ModelFile, config_file: ConfigFile, output_dir: OutputDir) -> None:
    cfg = PipelineConfig.load(config_file)
    rng = np.random.default_rng(seed=cfg.seed)

    scene = bproc.loader.load_blend(str(model_file))
    outline = ModelOutline.from_meshes([o for o in scene if isinstance(o, bproc.types.MeshObject)])
    lib = Library.load(cfg.assets)

    for i in range(cfg.images):
        bproc.utility.reset_keyframes()
        camera = Camera.sample(rng, cfg.camera_position, outline, bproc.camera.get_fov(), i)
        bproc.camera.add_camera_pose(camera.transformation_matrix)

        environment = Environment.sample(rng, lib, camera)
        with environment.apply(BackgroundContext(camera)):
            data = bproc.renderer.render()
        bproc.writer.write_hdf5(str(output_dir), data, append_to_existing_output=True)  # pyright: ignore[reportArgumentType]


# TODO:
# apply config + hdri config + physcics + textures + dust + materials


def main() -> None:
    app()


if __name__ == "__main__":
    main()
