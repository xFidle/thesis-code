from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import albumentations as A  # pyright: ignore[reportMissingTypeStubs]
import cv2
import numpy as np
import numpy.typing as npt
import onnxruntime as ort  # pyright: ignore[reportMissingTypeStubs]


class InvalidImageError(ValueError):
    def __init__(self, index: int) -> None:
        super().__init__(f"Cannot decode image at index {index}")
        self.index = index


@dataclass(frozen=True)
class TransformationConfig:
    size: int = 256
    mean: tuple[float, float, float] = field(default_factory=lambda: (0.485, 0.456, 0.406))
    std: tuple[float, float, float] = field(default_factory=lambda: (0.229, 0.224, 0.225))


def evaluation_tf(cfg: TransformationConfig) -> A.Compose:
    return A.Compose(
        [
            A.LongestMaxSize(max_size=cfg.size),
            A.PadIfNeeded(cfg.size, cfg.size),
            A.Normalize(mean=cfg.mean, std=cfg.std),
        ]
    )


class EmbeddingModel:
    def __init__(self, session: ort.InferenceSession, transformation: TransformationConfig) -> None:
        self.session = session
        self.transformation = transformation
        self.input_name: str = session.get_inputs()[0].name  # pyright: ignore[reportUnknownMemberType]

    @classmethod
    def load(cls, model_uri: str, transformation_config: TransformationConfig) -> EmbeddingModel:
        session = ort.InferenceSession(model_uri, providers=["CPUExecutionProvider"])
        return cls(session, transformation_config)

    def preprocess(self, image: npt.NDArray[np.uint8]) -> npt.NDArray[np.float32]:
        transformed = evaluation_tf(self.transformation)(image=image)["image"]
        return self._to_model_input(transformed)

    def embed(self, images: Sequence[bytes]) -> npt.NDArray[np.float32]:
        batch = np.stack([self.preprocess(self._decode(data, i)) for i, data in enumerate(images)])
        outputs = self.session.run(None, {self.input_name: batch})  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
        embeddings = np.asarray(outputs[0], dtype=np.float32)  # pyright: ignore[reportUnknownArgumentType]
        return embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

    @staticmethod
    def _to_model_input(image: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        return np.ascontiguousarray(image.transpose(2, 0, 1), dtype=np.float32)

    @staticmethod
    def _decode(data: bytes, index: int) -> npt.NDArray[np.uint8]:
        bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise InvalidImageError(index)
        return np.asarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8)
