from __future__ import annotations

import os
import re
import uuid
from http import HTTPStatus
from typing import Annotated, Self

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, UploadFile
from pydantic import BaseModel, field_validator

from microservice.auth import CurrentInstallationDep
from microservice.database import ImageEmbedding, ImageSource
from microservice.limiter import rate_limit
from microservice.prediction.index import Prediction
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
    prediction: Prediction


class PredictionResponse(BaseModel):
    image: ImageResponse
    predictions: list[SinglePredictionResponse]


router = APIRouter(prefix="/prediction", tags=["prediction"])


@router.post("/")
@rate_limit("10/minute")
async def predict(
    request: Request,
    photo: UploadFile,
    installation_id: CurrentInstallationDep,
    prediction_service: PredictionServiceDep,
    background: BackgroundTasks,
) -> PredictionResponse:
    image = await photo.read()
    assert photo.filename is not None
    _, ext = os.path.splitext(photo.filename)
    try:
        result = await prediction_service.predict(installation_id, image, ext)
    except InvalidImageError as e:
        raise HTTPException(HTTPStatus.BAD_REQUEST, "Cannot decode image") from e

    return PredictionResponse(
        image=ImageResponse.from_image_embedding(result.upload),
        predictions=[SinglePredictionResponse(prediction=p) for p in result.predictions],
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
    img = await svc.add_label(body.id, body.label)
    return ImageResponse.from_image_embedding(img)
