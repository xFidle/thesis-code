from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt
import pytest
from onnxruntime.capi.onnxruntime_pybind11_state import Fail  # pyright: ignore[reportMissingTypeStubs, reportUnknownVariableType]

from microservice.prediction.model import EmbeddingModel, InvalidImageError, TransformationConfig


class FakeRuntime:
    def __init__(self) -> None:
        self.batch: npt.NDArray[np.float32] | None = None
        self.error: Exception | None = None

    def get_inputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name="input")]

    def run(self, _: Any, feeds: dict[str, npt.NDArray[np.float32]]) -> list[npt.NDArray[np.float32]]:
        if self.error is not None:
            raise self.error
        self.batch = feeds["input"]
        return [np.full((len(self.batch), 4), 3.0, dtype=np.float32)]


def _png(h: int, w: int) -> bytes:
    return cv2.imencode(".png", np.zeros((h, w, 3), dtype=np.uint8))[1].tobytes()


@pytest.fixture
def runtime() -> FakeRuntime:
    return FakeRuntime()


@pytest.fixture
def model(runtime: FakeRuntime) -> EmbeddingModel:
    return EmbeddingModel(runtime, TransformationConfig(size=32))  # pyright: ignore[reportArgumentType]


def test_embed_batches_square_chw_input_and_normalises(model: EmbeddingModel, runtime: FakeRuntime) -> None:
    embeddings = model.embed([_png(10, 40), _png(64, 16)])
    assert runtime.batch is not None and runtime.batch.shape == (2, 3, 32, 32)
    np.testing.assert_allclose(np.linalg.norm(embeddings, axis=1), 1.0, rtol=1e-6)


@pytest.mark.parametrize("bad_index", [0, 1])
def test_embed_rejects_undecodable_image(model: EmbeddingModel, bad_index: int) -> None:
    images = [_png(8, 8), _png(8, 8)]
    images[bad_index] = b"not an image"
    with pytest.raises(InvalidImageError):
        model.embed(images)


def test_check_fails_when_inference_errors(model: EmbeddingModel, runtime: FakeRuntime) -> None:
    runtime.error = Fail("boom")
    assert not model.check()
