# Importing a module registers its loaders; 'get_loader_by_file_extension' imports this package on first lookup
from preprocessing.standardization.loaders import ldr, lxf, zmbx  # noqa: F401
