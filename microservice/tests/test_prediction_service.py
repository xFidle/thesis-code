# TODO: shape of is predictions is not really known yet
# import pytest
# from sqlalchemy import select
# from sqlalchemy.ext.asyncio import AsyncSession
#
# from microservice.database import ImageEmbedding, Source
# from microservice.prediction import PredictionService
# from tests.helpers import FakeModel, FakeStorage, unit
#
#
# @pytest.fixture
# def storage() -> FakeStorage:
#     return FakeStorage()
#
#
# @pytest.fixture
# def service(storage: FakeStorage) -> PredictionService:
#     return PredictionService(FakeModel(unit(1, 0)), storage)  # pyright: ignore[reportArgumentType]
#
#
# @pytest.fixture
# async def labelled(session: AsyncSession) -> None:
#     session.add_all(
#         ImageEmbedding(label=label, source=Source.REAL, uri=uri, embedding=emb)
#         for label, uri, emb in [
#             ("a", "a1", unit(1, 0.1)),
#             ("a", "a2", unit(0, 1)),
#             ("b", "b1", unit(1, 1)),
#             (None, "unlabelled", unit(1, 0)),  # exact match, must be ignored
#         ]
#     )
#     await session.flush()
#
#
# @pytest.mark.parametrize("k", [1, 2, 5])
# @pytest.mark.usefixtures("labelled")
# async def test_predict_ranks_labels_by_mean_similarity(session: AsyncSession, service: PredictionService, k: int) -> None:
#     predictions = await service.predict(session, unit(1, 0), k)
#     assert [p.label for p in predictions] == ["b", "a"][:k]
#
#
# @pytest.mark.usefixtures("labelled")
# async def test_predict_probabilities_sum_to_one(session: AsyncSession, service: PredictionService) -> None:
#     predictions = await service.predict(session, unit(1, 0), k=5)
#     assert sum(p.probability for p in predictions) == pytest.approx(1.0)
#
#
# async def test_embed_returns_single_embedding(service: PredictionService) -> None:
#     embedding = await service.embed(b"image")
#     assert embedding.shape == (512,)
#
#
# async def test_save_upload_stores_image_and_unlabelled_embedding(
#     session: AsyncSession, service: PredictionService, storage: FakeStorage
# ) -> None:
#     await service.save_upload(session, b"image", ".jpg", unit(1, 0))
#     await session.flush()
#
#     ((key, data),) = storage.puts
#     row = await session.scalar(select(ImageEmbedding).where(ImageEmbedding.uri == key))
#     assert data == b"image"
#     assert row is not None
#     assert (row.label, row.source) == (None, Source.UPLOADED)
