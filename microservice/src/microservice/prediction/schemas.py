from __future__ import annotations

import re
import uuid
from typing import Self

from pydantic import BaseModel, field_validator

from microservice.database import ImageEmbedding, ImageSource
from microservice.prediction.index import Prediction, Quantiles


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
