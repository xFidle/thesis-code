from __future__ import annotations

import asyncio
import os
from http import HTTPStatus
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, UploadFile

from microservice.auth import CurrentInstallationDep, current_installation
from microservice.limiter import rate_limit
from microservice.prediction.model import InvalidImageError
from microservice.prediction.schemas import ImageResponse, LabelRequest, PredictionResponse, SinglePredictionResponse
from microservice.prediction.service import PredictionService


def get_prediction_service(request: Request) -> PredictionService:
    return request.app.state.prediction_service


type PredictionServiceDep = Annotated[PredictionService, Depends(get_prediction_service)]


router = APIRouter(prefix="/prediction", tags=["prediction"], dependencies=[Depends(current_installation)])


@router.post("/")
@rate_limit("10/minute")
async def predict(
    request: Request,
    photos: list[UploadFile],
    installation_id: CurrentInstallationDep,
    prediction_service: PredictionServiceDep,
    background: BackgroundTasks,
) -> PredictionResponse:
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


@router.patch("/label")
@rate_limit("10/minute")
async def add_label(
    request: Request, body: LabelRequest, installation_id: CurrentInstallationDep, svc: PredictionServiceDep
) -> ImageResponse:
    img = await svc.index.set_label(installation_id, body.id, body.label)
    if img is None:
        raise HTTPException(HTTPStatus.NOT_FOUND, "Unlabelled image not found")
    return ImageResponse.from_image_embedding(img)
