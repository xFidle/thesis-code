from pathlib import Path

import bpy

from renderer.standardization.loader import FileExtension, get_loader_by_file_extension


def standardize(path: Path) -> None:
    loader = get_loader_by_file_extension(FileExtension(path.suffix))
    with loader().load(path) as model:
        assert model is not None
        print(path)
        bpy.ops.wm.save_as_mainfile(filepath=f"{path.stem}.blend")
