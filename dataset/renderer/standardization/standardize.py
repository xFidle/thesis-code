from pathlib import Path

from renderer.standardization.loader import FileExtension, get_loader_by_file_extension


def standardize(path: Path) -> None:
    loader = get_loader_by_file_extension(FileExtension(path.suffix))
    with loader().load(path) as model:
        assert model is not None
