from preprocessing.standardization import loaders  # noqa: F401
from preprocessing.standardization.loader import BlenderLoader, get_loader_by_file_extension

__all__ = [
    "BlenderLoader",
    "get_loader_by_file_extension",
]
