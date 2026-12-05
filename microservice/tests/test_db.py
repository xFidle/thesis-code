import numpy as np
import numpy.typing as npt
import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from microservice.db import ImageEmbedding, Source, nearest_set


def _unit(*xs: float) -> npt.NDArray[np.float32]:
    v = np.zeros(512, dtype=np.float32)
    v[: len(xs)] = xs
    return v / np.linalg.norm(v)


@pytest.mark.parametrize("k", [1, 2, 5])
async def test_nearest_set_ranks_labels_by_mean_similarity(session: AsyncSession, k: int) -> None:
    session.add_all(
        ImageEmbedding(label=label, source=Source.REAL, uri=uri, embedding=emb)
        for label, uri, emb in [
            ("a", "a1", _unit(1, 0.1)),
            ("a", "a2", _unit(0, 1)),
            ("b", "b1", _unit(1, 1)),
            (None, "unlabelled", _unit(1, 0)),  # exact match, must be ignored
        ]
    )
    await session.flush()
    matches = await nearest_set(session, _unit(1, 0), k=k)
    labels, _, _ = zip(*matches, strict=True)
    assert labels == ("b", "a")[:k]
