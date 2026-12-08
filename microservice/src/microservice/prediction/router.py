from __future__ import annotations

import os
import re
import uuid
from http import HTTPStatus
from typing import Annotated, Self

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request, UploadFile
from pydantic import BaseModel, field_validator

from microservice.auth import CurrentInstallation
from microservice.bricklink import ItemInfo
from microservice.database import ImageEmbedding, Source
from microservice.limiter import rate_limit
from microservice.prediction.model import InvalidImageError
from microservice.prediction.service import Prediction, PredictionService


def get_prediction_service(request: Request) -> PredictionService:
    return request.app.state.prediction_service


type PredictionSvc = Annotated[PredictionService, Depends(get_prediction_service)]


class ImageResponse(BaseModel):
    id: uuid.UUID
    installation_id: uuid.UUID | None
    label: str | None
    source: Source

    @classmethod
    def from_image_embedding(cls, img: ImageEmbedding) -> Self:
        return cls(id=img.id, installation_id=img.installation_id, label=img.label, source=img.source)


class SinglePredictionResponse(BaseModel):
    prediction: Prediction
    bricklink: ItemInfo | None


class PredictionResponse(BaseModel):
    image: ImageResponse
    predictions: list[SinglePredictionResponse]


router = APIRouter(prefix="/prediction", tags=["prediction"])


@router.post("/")
@rate_limit("10/minute")
async def predict(
    request: Request,
    photo: UploadFile,
    installation_id: CurrentInstallation,
    prediction_service: PredictionSvc,
    background: BackgroundTasks,
    k: Annotated[int, Query(ge=1, le=20)] = 5,
) -> PredictionResponse:
    image = await photo.read()
    try:
        embedding = await prediction_service.embed(image)
    except InvalidImageError as e:
        raise HTTPException(HTTPStatus.BAD_REQUEST, "Cannot decode image") from e

    predictions = await prediction_service.predict(embedding, k)
    infos = await prediction_service.enrich([p.label for p in predictions])

    assert photo.filename is not None
    _, ext = os.path.splitext(photo.filename)
    img = await prediction_service.save_upload(installation_id, image, ext, embedding)
    return PredictionResponse(
        image=ImageResponse.from_image_embedding(img),
        predictions=[
            SinglePredictionResponse(prediction=prediction, bricklink=info)
            for prediction, info in zip(predictions, infos, strict=True)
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
    request: Request, body: LabelRequest, installation_id: CurrentInstallation, svc: PredictionSvc
) -> ImageResponse:
    img = await svc.add_label(body.id, body.label)
    return ImageResponse.from_image_embedding(img)
