from __future__ import annotations

import asyncio
import os
import re
import uuid
from http import HTTPStatus
from pathlib import Path
from typing import Annotated, Self

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, UploadFile
from pydantic import BaseModel, field_validator

from microservice.auth import CurrentInstallationDep
from microservice.database import ImageEmbedding, ImageSource
from microservice.limiter import rate_limit
from microservice.prediction.index import Prediction, Quantiles
from microservice.prediction.model import InvalidImageError
from microservice.prediction.service import PredictionService


def get_prediction_service(request: Request) -> PredictionService:
    return request.app.state.prediction_service


type PredictionServiceDep = Annotated[PredictionService, Depends(get_prediction_service)]


class ImageResponse(BaseModel):
    id: uuid.UUID
    label: str | None
    source: ImageSource

    @classmethod
    def from_image_embedding(cls, img: ImageEmbedding) -> Self:
        return cls(id=img.id, label=img.label, source=img.source)


class SinglePredictionResponse(BaseModel):
    image: ImageResponse
    predictions: list[Prediction]


class PredictionResponse(BaseModel):
    quantiles: Quantiles
    results: list[SinglePredictionResponse]


router = APIRouter(prefix="/prediction", tags=["prediction"])


@router.post("/")
@rate_limit("10/minute")
async def predict(
    request: Request,
    photos: list[UploadFile],
    installation_id: CurrentInstallationDep,
    prediction_service: PredictionServiceDep,
    background: BackgroundTasks,
) -> PredictionResponse:
    if len(photos) > 5:
        raise HTTPException(HTTPStatus.BAD_REQUEST, "Prediction for only 5 images can be requested at once")
    if any(photo.filename is None or not Path(photo.filename).suffix for photo in photos):
        raise HTTPException(HTTPStatus.BAD_REQUEST, "Each requested photo must be valid filename with extension")

    images = await asyncio.gather(*(photo.read() for photo in photos))
    exts = [os.path.splitext(str(photo.filename))[1] for photo in photos]
    try:
        results = await prediction_service.predict(installation_id, images, exts)
    except InvalidImageError as e:
        raise HTTPException(HTTPStatus.BAD_REQUEST, "Cannot decode one of the provided images.") from e

    return PredictionResponse(
        quantiles=prediction_service.index.calibration.quantiles,
        results=[
            SinglePredictionResponse(
                image=ImageResponse.from_image_embedding(p.upload),
                predictions=p.predictions,
            )
            for p in results
        ],
    )


class LabelRequest(BaseModel):
    id: uuid.UUID
    label: str

    @field_validator("label")
    @classmethod
    def is_lego_set_label(cls, v: str) -> str:
        regexp = r"^(\d+)(?:_(\d+))?$"
        if not re.fullmatch(regexp, v):
            raise ValueError(f"{v} cannot be considered as proper lego_set label.")
        return v


@router.patch("/label")
@rate_limit("10/minute")
async def add_label(
    request: Request, body: LabelRequest, installation_id: CurrentInstallationDep, svc: PredictionServiceDep
) -> ImageResponse:
    img = await svc.index.set_label(body.id, body.label)
    return ImageResponse.from_image_embedding(img)
