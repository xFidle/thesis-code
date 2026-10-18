"""Copy one rendered image of every sample directory into a single flat directory."""

import shutil
from pathlib import Path
from typing import Annotated

import typer


def main(
    directory: Annotated[Path, typer.Argument(help="Set directory, e.g. dataset/train/")] = Path("dataset/train"),
    out: Annotated[Path, typer.Option(help="Flat directory to copy into, created if missing")] = Path(
        "dataset/train_flat"
    ),
    frame: Annotated[int, typer.Option(help="Index of the image to take from each sample, in sorted order")] = 0,
) -> None:
    samples = sorted(d for d in directory.iterdir() if d.is_dir())
    out.mkdir(parents=True, exist_ok=True)

    copied = 0
    for sample in samples:
        images = sorted(sample.glob("*.png"))
        if frame >= len(images):
            print(f"Skipping {sample.name}: only {len(images)} images")
            continue
        image = images[frame]
        shutil.copy2(image, out / f"{sample.name}{image.suffix}")
        copied += 1

    print(f"Copied {copied}/{len(samples)} images to {out}")


if __name__ == "__main__":
    typer.run(main)
