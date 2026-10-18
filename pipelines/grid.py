"""Show a grid of rendered images: one row per sample directory, one column per frame."""

from pathlib import Path
from typing import Annotated

import typer
from PIL import Image, ImageDraw


def main(
    directory: Annotated[Path, typer.Argument(help="Set directory, e.g. train/")] = Path("train"),
    size: Annotated[int, typer.Option(help="Tile size in pixels")] = 256,
    limit: Annotated[int, typer.Option(help="Max number of samples (rows)")] = 20,
    out: Annotated[Path | None, typer.Option(help="Save grid here instead of opening it")] = None,
) -> None:
    samples = sorted(d for d in directory.iterdir() if d.is_dir())[:limit]
    rows = [sorted(d.glob("*.png")) for d in samples]
    if not any(rows):
        raise typer.BadParameter(f"No images found in {directory}")

    label_width = 80
    border = 3
    step = size + border
    cols = max(len(r) for r in rows)
    # black background shows through the gaps between tiles as borders
    grid = Image.new("RGB", (label_width + cols * step, len(rows) * step - border), "black")
    draw = ImageDraw.Draw(grid)

    for y, (sample, images) in enumerate(zip(samples, rows)):
        top = y * step
        draw.rectangle((0, top, label_width - 1, top + size - 1), fill="white")
        draw.text((8, top + size // 2), sample.name, fill="black")  # pyright: ignore[reportUnknownMemberType]
        for x, file in enumerate(images):
            with Image.open(file) as image:
                tile = image.convert("RGB").resize((size, size))
            grid.paste(tile, (label_width + border + x * step, top))

    if out:
        grid.save(out)
        print(f"Saved {out}")
    else:
        grid.show()


if __name__ == "__main__":
    typer.run(main)
