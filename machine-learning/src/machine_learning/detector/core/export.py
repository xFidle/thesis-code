from __future__ import annotations

import logging
import shutil
from pathlib import Path

from ai_edge_litert.tools import flatbuffer_utils
from ultralytics.engine.model import Model

from machine_learning.detector.core.config import Quantization

logger = logging.getLogger(__name__)

# Static post-training quantization calibrates activation ranges on the val split of the dataset file.
_CALIBRATED: frozenset[Quantization] = frozenset({"w8a32", "w8a16", "w8a8"})


def export_litert(model: Model, name: str, imgsz: int, quantizations: list[Quantization], data: Path, output: Path) -> None:
    output.mkdir(exist_ok=True, parents=True)
    for q in quantizations:
        try:
            exported = model.export(
                format="litert",
                imgsz=imgsz,
                quantize=q,
                data=data if q in _CALIBRATED else None,
                batch=1,
                dynamic=False,
                nms=False,
            )
        except AssertionError as e:
            logger.warning(f"Skipping LiteRT export quantize={q}: {e}")
            continue
        target = output / f"{Path(name).stem}_{q}.tflite"
        shutil.move(exported, target)
        flatbuffer_utils.write_model(flatbuffer_utils.read_model(target), target)
