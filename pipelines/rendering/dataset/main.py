from __future__ import annotations

import functools
import json
import logging
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import typer

from common.streams import silence

with silence():
    import blenderproc as bproc  # pyright: ignore[reportMissingTypeStubs]
from common.logger import LoggerConfig, setup_root_logger
from common.progress import rich_progress_bar
from common.runner import Action, run_stage
from rendering.dataset import action
from rendering.dataset.config import Device, OutputConfig, PipelineConfig, RenderConfig
from rendering.dataset.environment import Library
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


def _setup_blenderproc(renderer_cfg: RenderConfig, output_cfg: OutputConfig) -> None:
    with silence():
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

    manifest_file = output_dir / "manifest.json"
    if manifest_file.exists() and json.loads(manifest_file.read_text())["config"] != manifest["config"]:
        logger.warning(f"{output_dir} already holds images rendered with a different config")
    manifest_file.write_text(json.dumps(manifest, indent=2))


def _resolve_action(cfg: PipelineConfig, output_dir: Path, overwrite: bool) -> Action[Path]:
    lib = Library(cfg.assets)
    return functools.partial(action.render, cfg=cfg, lib=lib, output_dir=output_dir, overwrite=overwrite)


def _run(mode: Mode, source: Path, config_file: Path, output_dir: Path, overwrite: bool, log_level: str) -> None:
    setup_root_logger(LoggerConfig(level=log_level))

    cfg = PipelineConfig.load(config_file)
    _setup_blenderproc(cfg.render, cfg.output)
    _write_manifest(config_file, output_dir)

    with rich_progress_bar() as progress:
        raise typer.Exit(
            run_stage(
                _resolve_files(mode, source),
                _resolve_action(cfg, output_dir, overwrite),
                errors=[RenderError],
                label="RENDERING",
                describe=lambda file: file.stem,
                progress=progress,
            )
        )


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
