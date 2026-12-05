from __future__ import annotations

import asyncio
import os
from http import HTTPStatus
from typing import Annotated, Literal

import numpy as np
import numpy.typing as npt
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request, UploadFile
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from microservice.auth import current_installation
from microservice.db import ImageEmbedding, Source, nearest_set
from microservice.model import InvalidImageError
from microservice.storage import Storage

router = APIRouter()


class Health(BaseModel):
    status: Literal["ok"]


class Prediction(BaseModel):
    label: str
    similarity: float
    probability: float


@router.get("/health")
async def health() -> Health:
    return Health(status="ok")


@router.post("/predict", dependencies=[Depends(current_installation)])
async def predict(
    request: Request, photo: UploadFile, background: BackgroundTasks, k: Annotated[int, Query(ge=1)] = 5
) -> list[Prediction]:
    data = await photo.read()
    state = request.app.state

    try:
        (embedding,) = await asyncio.to_thread(state.model.embed, [data])
    except InvalidImageError as e:
        raise HTTPException(HTTPStatus.BAD_REQUEST, "Cannot decode image") from e

    async with state.sessions() as session:
        matches = await nearest_set(session, embedding, k)

    assert photo.filename is not None
    _, ext = os.path.splitext(photo.filename)
    background.add_task(save_upload, state.sessions, state.storage, ext, data, embedding)
    return [
        Prediction(label=label, similarity=similarity, probability=probability) for label, similarity, probability in matches
    ]


async def save_upload(
    sessions: async_sessionmaker[AsyncSession], storage: Storage, ext: str, data: bytes, embedding: npt.NDArray[np.float32]
) -> None:
    key = await storage.put(data, ext)
    async with sessions() as session:
        session.add(ImageEmbedding(label=None, source=Source.UPLOADED, uri=key, embedding=embedding))
        await session.commit()
