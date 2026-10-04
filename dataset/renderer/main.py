from __future__ import annotations

import json
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import typer
from PIL import Image

import blenderproc as bproc
from renderer.camera import Camera
from renderer.config import Device, OutputConfig, PipelineConfig, RenderConfig
from renderer.environment import FrameContext, Library
from renderer.scene import model

MANIFEST_FILE = "manifest.json"
SAMPLES_FILE = "samples.jsonl"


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


def _write_manifest(config_file: Path, output_dir: Path) -> None:
    manifest: dict[str, Any] = {
        "created_at": datetime.now(UTC).isoformat(),
        "config": PipelineConfig.load_raw(config_file),
    }
    output_dir.mkdir(exist_ok=True, parents=True)

    manifest_file = output_dir / MANIFEST_FILE
    if manifest_file.exists() and json.loads(manifest_file.read_text())["config"] != manifest["config"]:
        print(f"warning: {output_dir} already holds images rendered with a different config")
    manifest_file.write_text(json.dumps(manifest, indent=2))


def _rendered_count(samples_file: Path) -> int:
    if not samples_file.exists():
        return 0
    return samples_file.read_text().count("\n")


def _render_images(file: Path, cfg: PipelineConfig, lib: Library, output_dir: Path, overwrite: bool) -> None:
    model_id = int(file.stem)
    model_dir = output_dir / str(model_id)
    model_dir.mkdir(exist_ok=True, parents=True)

    samples_file = model_dir / SAMPLES_FILE
    rendered = 0 if overwrite else _rendered_count(samples_file)

    with model(file) as outline, open(samples_file, "w" if overwrite else "a") as samples:
        for i in range(rendered, cfg.images):
            camera_rng, environment_rng = map(
                np.random.default_rng, np.random.SeedSequence([cfg.seed, model_id, i]).spawn(2)
            )

            bproc.utility.reset_keyframes()
            azimuth_bin = i % cfg.camera_position.azimuths
            camera = Camera.sample(camera_rng, cfg.camera_position, outline, bproc.camera.get_fov(), azimuth_bin)
            bproc.camera.add_camera_pose(camera.transformation_matrix)

            spec = lib.sample(environment_rng, FrameContext(camera))
            with spec.apply():
                data = bproc.renderer.render()

            image = model_dir / f"{i:06d}.png"
            Image.fromarray(data["colors"][0]).save(image)

            row: dict[str, Any] = {
                "set_id": model_id,
                "sample": i,
                "image": image.name,
                "bbox": camera.bbox(outline.hull).manifest(),
            } | spec.manifest()
            samples.write(json.dumps(row) + "\n")
            samples.flush()


def _run(mode: Mode, source: Path, config_file: Path, output_dir: Path, overwrite: bool) -> None:
    cfg = PipelineConfig.load(config_file)
    lib = Library(cfg.assets)
    _setup_blenderproc(cfg.render, cfg.output)
    _write_manifest(config_file, output_dir)
    for model_file in _resolve_files(mode, source):
        samples_file = output_dir / str(int(model_file.stem)) / SAMPLES_FILE
        if not overwrite and _rendered_count(samples_file) >= cfg.images:
            continue
        _render_images(model_file, cfg, lib, output_dir, overwrite)


@app.command(help="Render images for single models")
def single(model_file: ModelFile, config_file: ConfigFile, output_dir: OutputDir, overwrite: Overwrite = False) -> None:
    _run(Mode.SINGLE, model_file, config_file, output_dir, overwrite)


@app.command(name="all", help="Render images for every model in provided directory")
def every(models_dir: ModelsDir, config_file: ConfigFile, output_dir: OutputDir, overwrite: Overwrite = False) -> None:
    _run(Mode.ALL, models_dir, config_file, output_dir, overwrite)


def main() -> None:
    # apply config + hdri config + physcics + textures + dust + materials
    app()


if __name__ == "__main__":
    main()
