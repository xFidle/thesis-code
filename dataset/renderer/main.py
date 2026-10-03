from __future__ import annotations

import json
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import numpy.typing as npt
import typer
from PIL import Image

import blenderproc as bproc
from renderer.camera import Camera
from renderer.config import Device, Format, OutputConfig, PipelineConfig, RenderConfig, RenderPass
from renderer.environment import FrameContext, Library
from renderer.model import model


class Mode(StrEnum):
    SINGLE = "SINGLE"
    ALL = "ALL"


def _resolve_files(mode: Mode, source: Path) -> list[Path]:
    match Mode(mode):
        case Mode.SINGLE:
            return [source]
        case Mode.ALL:
            return sorted(source.glob("*.blend"))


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
ModelsDir = Annotated[
    Path,
    typer.Option(
        "--scenes",
        "-s",
        help="Directory holding standardized blender scenes with LEGO models",
        metavar="<directory>",
        exists=True,
        dir_okay=True,
        file_okay=False,
    ),
]
ConfigFile = Annotated[
    Path,
    typer.Option(
        "--config",
        "-c",
        help="File holding the .toml rendering config",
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
        exists=False,
        dir_okay=True,
        file_okay=False,
    ),
]
Overwrite = Annotated[
    bool,
    typer.Option(
        "--overwrite",
        "-ow",
        help="Render images for provided model even if its already rendered",
        metavar="<flag>",
    ),
]


def _setup_blenderproc(renderer_cfg: RenderConfig, output_cfg: OutputConfig) -> None:
    bproc.init()
    bproc.renderer.set_render_devices(
        use_only_cpu=renderer_cfg.device == Device.CPU, desired_gpu_device_type=renderer_cfg.device
    )
    bproc.renderer.set_denoiser(renderer_cfg.denoiser)
    bproc.renderer.set_max_amount_of_samples(renderer_cfg.samples)
    bproc.renderer.set_noise_threshold(renderer_cfg.noise_threshold)

    bproc.camera.set_resolution(*output_cfg.resolution)
    if RenderPass.DEPTH in output_cfg.passes:
        bproc.renderer.enable_depth_output(activate_antialiasing=True)
    if RenderPass.DISTANCE in output_cfg.passes:
        bproc.renderer.enable_distance_output(activate_antialiasing=False)
    if RenderPass.NORMALS in output_cfg.passes:
        bproc.renderer.enable_normals_output()


def _to_png(img: npt.NDArray[Any]) -> Image.Image:
    # todo: there is something off to be honest, this does not work as expected
    if img.dtype == np.uint8:
        return Image.fromarray(img)
    if img.ndim == 3:
        return Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    return Image.fromarray(np.clip(np.nan_to_num(img * 1000), 0, 65535).astype(np.uint16))


def _save_images(output_cfg: OutputConfig, data: dict[str, Any], dir: Path, sample: int) -> None:
    match output_cfg.format:
        case Format.HDF5:
            bproc.writer.write_hdf5(str(dir), data, append_to_existing_output=True)
        case Format.PNG:
            for p in output_cfg.passes:
                pass_dir = dir / p
                pass_dir.mkdir(exist_ok=True, parents=True)
                _to_png(data[p][0]).save(pass_dir / f"{sample:06d}.png")


def _render_images(file: Path, cfg: PipelineConfig, lib: Library, output_dir: Path) -> None:
    model_id = int(file.stem)
    model_dir = output_dir / str(model_id)
    model_dir.mkdir(exist_ok=True, parents=True)

    manifests: list[dict[str, Any]] = []
    with model(file) as outline:
        for i in range(cfg.images):
            camera_rng, environment_rng = map(
                np.random.default_rng, np.random.SeedSequence([cfg.seed, model_id, i]).spawn(2)
            )

            bproc.utility.reset_keyframes()
            azimuth_bin = i % cfg.camera_position.azimuths
            camera = Camera.sample(camera_rng, cfg.camera_position, outline, bproc.camera.get_fov(), azimuth_bin)
            bproc.camera.add_camera_pose(camera.transformation_matrix)

            spec = lib.sample(environment_rng, FrameContext(camera))
            manifests.append({"sample": i} | spec.manifest())
            with spec.apply():
                data = bproc.renderer.render()
                print(list(data.keys()))
            _save_images(cfg.output, data, model_dir, i)

    (model_dir / "manifest.json").write_text(json.dumps(manifests, indent=2))


def _run(mode: Mode, source: Path, config_file: Path, output_dir: Path, overwrite: bool) -> None:
    cfg = PipelineConfig.load(config_file)
    _setup_blenderproc(cfg.render, cfg.output)
    lib = Library(cfg.assets)
    for model_file in _resolve_files(mode, source):
        if not overwrite and (output_dir / str(int(model_file.stem)) / "manifest.json").exists():
            continue
        _render_images(model_file, cfg, lib, output_dir)


@app.command(help="Render images for single models")
def single(model_file: ModelFile, config_file: ConfigFile, output_dir: OutputDir, overwrite: Overwrite = False) -> None:
    _run(Mode.SINGLE, model_file, config_file, output_dir, overwrite)


@app.command(name="all", help="Render images for every model in provided directory")
def every(models_dir: ModelsDir, config_file: ConfigFile, output_dir: OutputDir, overwrite: Overwrite = False) -> None:
    _run(Mode.ALL, models_dir, config_file, output_dir, overwrite)


def main() -> None:
    # todo:
    # apply config + hdri config + physcics + textures + dust + materials
    app()


if __name__ == "__main__":
    main()
