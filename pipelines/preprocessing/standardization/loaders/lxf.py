import logging
import subprocess
import tempfile
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import ClassVar

from typing_extensions import override

from preprocessing.standardization.loader import FileExtension
from preprocessing.standardization.loaders.ldr import LDRLoader

logger = logging.getLogger(__name__)


class LXFLoader(LDRLoader, register=True):
    """Loads LEGO Digital Designer files by converting them to LDraw with the lxf2ldr CLI first."""

    EXTENSIONS: ClassVar[list[FileExtension]] = [FileExtension.LXF]

    @override
    def load_model_to_scene(self, filename: Path) -> None:
        with self.convert_to_ldr(filename) as temp_ldr:
            return super().load_model_to_scene(temp_ldr)

    @contextmanager
    def convert_to_ldr(self, filename: Path) -> Generator[Path]:
        lxf2ldr = self.cfg.tools_config.lxf2ldr
        program = f"{lxf2ldr}/cli/lxf2ldr"
        ldrxml = ("--ldrawxml", f"{lxf2ldr}/common/ldraw.xml")
        decors = ("--decors", f"{lxf2ldr}/common/decors_lxf2ldr.yaml")

        with tempfile.NamedTemporaryFile() as tf:
            subprocess.run([program, *ldrxml, *decors, filename], check=True, stdout=tf)
            logger.debug(f"Converted {filename.stem!r} to ldr format")
            yield Path(tf.name)
