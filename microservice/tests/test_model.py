from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt
import pytest

from microservice.prediction.model import EmbeddingModel, InvalidImageError, TransformationConfig


class FakeSession:
    def __init__(self) -> None:
        self.batch: npt.NDArray[np.float32] | None = None

    def get_inputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name="input")]

    def run(self, _: Any, feeds: dict[str, npt.NDArray[np.float32]]) -> list[npt.NDArray[np.float32]]:
        self.batch = feeds["input"]
        return [np.full((len(self.batch), 4), 3.0, dtype=np.float32)]


def _png(h: int, w: int) -> bytes:
    return cv2.imencode(".png", np.zeros((h, w, 3), dtype=np.uint8))[1].tobytes()


@pytest.fixture
def session() -> FakeSession:
    return FakeSession()


@pytest.fixture
def model(session: FakeSession) -> EmbeddingModel:
    return EmbeddingModel(session, TransformationConfig(size=32))  # pyright: ignore[reportArgumentType]


def test_embed_batches_square_chw_input_and_normalises(model: EmbeddingModel, session: FakeSession) -> None:
    embeddings = model.embed([_png(10, 40), _png(64, 16)])
    assert session.batch is not None and session.batch.shape == (2, 3, 32, 32)
    np.testing.assert_allclose(np.linalg.norm(embeddings, axis=1), 1.0, rtol=1e-6)


@pytest.mark.parametrize("bad_index", [0, 1])
def test_embed_reports_index_of_undecodable_image(model: EmbeddingModel, bad_index: int) -> None:
    images = [_png(8, 8), _png(8, 8)]
    images[bad_index] = b"not an image"
    with pytest.raises(InvalidImageError) as exc:
        model.embed(images)
    assert exc.value.index == bad_index
