from __future__ import annotations

import functools
import logging
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from common.streams import silence

with silence():
    from blenderproc.python.utility.Initializer import clean_temp_dir  # pyright: ignore[reportMissingTypeStubs]

    import blenderproc as bproc  # pyright: ignore[reportMissingTypeStubs]

from common.logger import LoggerConfig, capture_stream_logging, setup_root_logger
from common.progress import StageProgress, rich_progress_bar
from common.runner import Action, run_stage
from rendering.dataset import action
from rendering.dataset.config import Device, LightingConfig, OutputConfig, PipelineConfig, RenderConfig
from rendering.dataset.output import DatasetOutput
from rendering.dataset.scene import Library
from rendering.exceptions import RenderError

logger = logging.getLogger(__name__)


class Mode(StrEnum):
    SINGLE = "SINGLE"
    ALL = "ALL"


def _resolve_files(mode: Mode, source: Path) -> list[Path]:
    match Mode(mode):
        case Mode.SINGLE:
            return [source]
        case Mode.ALL:
            return sorted(f for f in source.glob("*.blend") if f.is_file())


def _resolve_action(
    cfg: PipelineConfig, lib: Library, output: DatasetOutput, overwrite: bool, progress: StageProgress | None
) -> Action[Path]:
    return functools.partial(action.render, cfg=cfg, lib=lib, output=output, resave=overwrite, progress=progress)


@capture_stream_logging(dest_logger=logger, scope="BLENDERPROC")
def _setup_blenderproc(renderer_cfg: RenderConfig, lighting_cfg: LightingConfig, output_cfg: OutputConfig) -> None:
    bproc.init()
    bproc.renderer.set_render_devices(
        use_only_cpu=renderer_cfg.device == Device.CPU, desired_gpu_device_type=renderer_cfg.device
    )
    bproc.renderer.set_denoiser(renderer_cfg.denoiser)
    bproc.renderer.set_max_amount_of_samples(renderer_cfg.samples)
    bproc.renderer.set_noise_threshold(renderer_cfg.noise_threshold)
    bproc.renderer.set_light_bounces(
        diffuse_bounces=lighting_cfg.diffuse_bounces,
        glossy_bounces=lighting_cfg.glossy_bounces,
        max_bounces=lighting_cfg.max_bounces,
        transmission_bounces=lighting_cfg.transmission_bounces,
        transparent_max_bounces=lighting_cfg.transmission_bounces,
    )
    bproc.camera.set_resolution(*output_cfg.resolution)


@capture_stream_logging(dest_logger=logger, scope="BLENDERPROC")
def _teardown_blenderproc() -> None:
    clean_temp_dir()


def _run(mode: Mode, source: Path, config_file: Path, output_dir: Path, overwrite: bool, log_level: str) -> int:
    setup_root_logger(LoggerConfig(level=log_level))
    cfg = PipelineConfig.load(config_file)
    lib = Library(cfg.assets)
    output = DatasetOutput(output_dir)

    manifest = cfg.model_dump(mode="json")
    config_changed = output.config_changed(manifest)
    if config_changed:
        logger.warning("Output directory already hold images rendered with a different config")
        if not overwrite:
            logger.error("Refusing to proceed, because flag 'overwrite' is not enabled")
            raise typer.Exit(1)
    output.write_manifest(manifest)

    try:
        _setup_blenderproc(cfg.render, cfg.lighting, cfg.output)
        with rich_progress_bar() as progress:
            raise typer.Exit(
                run_stage(
                    _resolve_files(mode, source),
                    _resolve_action(cfg, lib, output, config_changed or overwrite, progress),
                    errors=[RenderError],
                    label="RENDERING",
                    describe=lambda file: file.stem,
                    progress=progress,
                )
            )
    finally:
        _teardown_blenderproc()


app = typer.Typer(
    name="Render",
    help="Render dataset images of standardized models, with randomized camera, background and lighting.",
)

ModelFile = Annotated[
    Path,
    typer.Argument(
        help="Standardized .blend file holding the LEGO model",
        metavar="<model_file>",
        exists=True,
        dir_okay=False,
        file_okay=True,
    ),
]
ModelsDir = Annotated[
    Path,
    typer.Argument(
        help="Directory holding standardized .blend files with LEGO models",
        metavar="<models_dir>",
        exists=True,
        dir_okay=True,
        file_okay=False,
    ),
]
Config = Annotated[
    Path,
    typer.Option(
        "--config",
        "-c",
        help="File holding the .toml config for rendering",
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
        help="Output directory where the dataset is saved, created if missing",
        dir_okay=True,
        file_okay=False,
    ),
]
Overwrite = Annotated[
    bool,
    typer.Option(
        "--overwrite",
        "-ow",
        help="Render all images of a model again, even those already rendered",
        metavar="<flag>",
    ),
]
LogLevel = Annotated[
    str,
    typer.Option(
        "--log-level",
        "-ll",
        help="Logging level",
        metavar="<log-level>",
    ),
]


@app.command(help="Render images of a single model")
def single(
    model: ModelFile,
    config: Config,
    output_dir: OutputDir,
    overwrite: Overwrite = False,
    log_level: LogLevel = "INFO",
) -> None:
    _run(Mode.SINGLE, model, config, output_dir, overwrite, log_level)


@app.command(name="all", help="Render images of every model in a directory")
def every(
    models: ModelsDir,
    config: Config,
    output_dir: OutputDir,
    overwrite: Overwrite = False,
    log_level: LogLevel = "INFO",
) -> None:
    _run(Mode.ALL, models, config, output_dir, overwrite, log_level)


def main() -> None:
    # todo: apply config + hdri config + physcics + textures + dust + materials
    app()


if __name__ == "__main__":
    main()
