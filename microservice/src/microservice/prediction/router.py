from __future__ import annotations

import os
from http import HTTPStatus
from typing import Annotated, Self

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request, UploadFile
from pydantic import BaseModel

from microservice.auth import CurrentInstallation, current_installation
from microservice.limiter import rate_limit
from microservice.prediction.model import InvalidImageError
from microservice.prediction.service import Prediction, PredictionService


def get_prediction_service(request: Request) -> PredictionService:
    return request.app.state.prediction_service


type PredictionSvc = Annotated[PredictionService, Depends(get_prediction_service)]


class PredictionResponse(BaseModel):
    label: str
    similarity: float
    probability: float

    @classmethod
    def from_prediction(cls, prediction: Prediction) -> Self:
        return cls(label=prediction.label, similarity=prediction.similarity, probability=prediction.probability)


router = APIRouter(prefix="/prediction", tags=["prediction"])


@router.post("/", dependencies=[Depends(current_installation)])
@rate_limit("10/minute")
async def predict(
    request: Request,
    photo: UploadFile,
    installation_id: CurrentInstallation,
    svc: PredictionSvc,
    background: BackgroundTasks,
    k: Annotated[int, Query(ge=1)] = 5,
) -> list[PredictionResponse]:
    image = await photo.read()
    try:
        embedding = await svc.embed(image)
    except InvalidImageError as e:
        raise HTTPException(HTTPStatus.BAD_REQUEST, "Cannot decode image") from e
    predictions = await svc.predict(embedding, k)
    assert photo.filename is not None
    _, ext = os.path.splitext(photo.filename)
    background.add_task(svc.save_upload, installation_id, image, ext, embedding)
    return [PredictionResponse.from_prediction(p) for p in predictions]
